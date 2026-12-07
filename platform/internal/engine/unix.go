package engine

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

// Protocol frames for the platform-to-engine socket. The wire format
// is newline-delimited JSON; tensors move over shared memory later,
// control stays here where it is easy to debug. The protocol is
// defined once, in the Rust engine crate (crates/itak-engine/src/
// protocol.rs); this file implements the same shapes and nothing
// else.
const protoVersion = 1

// maxFrameBytes caps one protocol frame body at 4 MiB, the engine
// side's default frame cap (crates/itak-engine
// --max-frame-bytes). The engine cap is operator-tunable; if it is
// raised there, frames past this compiled-in cap are refused here
// with ErrFrameTooLarge. A peer that streams past the cap without
// a newline is refused the same way instead of buffering the
// platform out of memory.
const maxFrameBytes = 4 << 20

// maxGenerationBytes caps the aggregate text one Generate may
// stream. The per-frame cap alone does not bound a generation: a
// peer emitting an endless run of small token frames would grow
// the server's assembled reply without limit. 16 MiB matches the
// chat template package's render-output budget
// (chattemplate.maxRenderOutput); a generation past it ends with a
// named ErrGenerationFailed terminal event.
const maxGenerationBytes = 16 << 20

// readFrame reads one newline-terminated frame from r, refusing
// past maxFrameBytes. bufio.Reader.ReadBytes would accumulate
// without bound; ReadSlice fragments are assembled here under the
// cap instead. It reports whether the reply arrived whole (complete
// is false only when a partial frame was consumed before the read
// failed): callers use that to decide whether the connection's
// frame alignment survived the error.
func readFrame(r *bufio.Reader) (buf []byte, complete bool, err error) {
	// Fragments are collected and joined once. Appending each
	// fragment to the growing buffer instead copies the whole
	// prefix per fragment (quadratic: a 1 MiB frame costs ~128 MiB
	// of memcpy). Each fragment is copied aside because ReadSlice's
	// slice aliases the reader's buffer and dies at the next read.
	var chunks [][]byte
	var total int
	for {
		chunk, err := r.ReadSlice('\n')
		if len(chunk) > 0 {
			frag := make([]byte, len(chunk))
			copy(frag, chunk)
			chunks = append(chunks, frag)
			total += len(chunk)
		}
		// The cap is on the frame body. On the success arm the
		// final chunk ends in '\n', and the newline is framing,
		// not body, so the counted size is total-1. Mid-stream
		// the refusal bound is total > maxFrameBytes+1, so an
		// unterminated peer still cannot buffer unboundedly.
		if err == nil {
			if counted := total - 1; counted > maxFrameBytes {
				return nil, false, fmt.Errorf("%w: more than %d bytes without a complete frame", ErrFrameTooLarge, maxFrameBytes)
			}
		} else if total > maxFrameBytes+1 {
			return nil, false, fmt.Errorf("%w: more than %d bytes without a complete frame", ErrFrameTooLarge, maxFrameBytes)
		}
		switch {
		case err == nil:
			return bytes.Join(chunks, nil), true, nil
		case errors.Is(err, bufio.ErrBufferFull):
			continue
		default:
			return nil, total > 0, err
		}
	}
}

// classifyReplyErr names a failed frame read on an established
// connection. A deadline expiry is a timeout (ErrTimeout): the
// engine may be perfectly healthy and merely slow, and calling it a
// handshake failure mislabels the fault. An oversized frame keeps
// its own name. Anything else keeps the historical ErrHandshake
// wrap.
func classifyReplyErr(err error) error {
	if errors.Is(err, ErrFrameTooLarge) {
		return err
	}
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return fmt.Errorf("%w: %w", ErrTimeout, err)
	}
	if errors.Is(err, context.DeadlineExceeded) {
		return fmt.Errorf("%w: %w", ErrTimeout, err)
	}
	return fmt.Errorf("%w: read reply: %w", ErrHandshake, err)
}

type frame struct {
	Op      string `json:"op"`
	Proto   int    `json:"proto,omitempty"`
	Client  string `json:"client,omitempty"`
	Detail  string `json:"detail,omitempty"`
	Message string `json:"message,omitempty"`
}

// genFrame is the generate request the client sends and the streamed
// frames the engine answers with: token events (op "token"), one
// terminal token frame with Done set, or a named refusal (op
// "error" with a Code the client maps onto its error vocabulary).
type genFrame struct {
	Op               string   `json:"op"`
	Model            string   `json:"model,omitempty"`
	Prompt           string   `json:"prompt,omitempty"`
	MaxTokens        int      `json:"max_tokens,omitempty"`
	Temperature      *float64 `json:"temperature,omitempty"`
	TopP             *float64 `json:"top_p,omitempty"`
	Stop             []string `json:"stop,omitempty"`
	Seed             *uint64  `json:"seed,omitempty"`
	TopK             *int     `json:"top_k,omitempty"`
	PresencePenalty  *float64 `json:"presence_penalty,omitempty"`
	FrequencyPenalty *float64 `json:"frequency_penalty,omitempty"`
	Text             string   `json:"text,omitempty"`
	TokenID          int32    `json:"token_id,omitempty"`
	Done             bool     `json:"done,omitempty"`
	FinishReason     string   `json:"finish_reason,omitempty"`
	Code             string   `json:"code,omitempty"`
	Message          string   `json:"message,omitempty"`
}

// UnixClient is the Client speaking to the Rust engine process over
// a Unix socket.
//
// What is real: dialing and the protocol handshake, the ping round
// trip behind Health, the debug self-report, and Generate, which
// streams token events from the engine. Generate runs on a fresh
// connection per call (handshake included), so a generation that
// runs for minutes never blocks Health or DebugInfo on the control
// connection; the engine runs a configured number of slots and
// queues a bounded number of jobs behind them, refusing the rest
// with ErrEngineBusy. Embed runs the protocol's embed operation on
// the control connection.
//
// The client holds TWO standing connections (G339): the control
// connection above (Embed, ChatTemplate, the initial handshake)
// and a probe connection reserved for Health and DebugInfo,
// dialed lazily on first probe use. Before the split, every
// control operation serialized on the one mutex held across its
// full round trip, so one slow Embed (a large batch is seconds of
// engine work) made the server's 2-second /healthz budget report
// a live engine down. Probes and work now wait on different
// mutexes; a poisoned probe connection retires the probes only
// (Health reports the client closed), exactly as a poisoned
// control connection retires the work operations.
type UnixClient struct {
	conn       net.Conn
	r          *bufio.Reader
	socketPath string
	mu         sync.Mutex // serializes request/response frames on the control conn
	// closed is atomic, not mutex-guarded: the probe path reads
	// it without taking the control mutex, which a slow exchange
	// holds across its whole round trip (G339).
	closed atomic.Bool

	// probe is the reserved Health/DebugInfo connection and its
	// guard. It is a full UnixClient of its own (own conn, own
	// mutex), never used for Embed or ChatTemplate.
	probeMu sync.Mutex
	probe   *UnixClient
}

// DialUnix connects to the engine socket and performs the handshake.
// The socket file is authenticated first (checkSocketTrust): a peer
// that answers on an unverified socket is refused by name before any
// byte is sent. A peer that does not answer hello_ack for our
// protocol version is rejected with ErrHandshake; a missing socket
// wraps ErrUnavailable.
func DialUnix(ctx context.Context, socketPath string) (*UnixClient, error) {
	conn, err := dialRaw(ctx, socketPath)
	if err != nil {
		return nil, err
	}
	c := &UnixClient{conn: conn, r: bufio.NewReader(conn), socketPath: socketPath}
	if err := c.handshake(ctx); err != nil {
		_ = conn.Close()
		return nil, err
	}
	return c, nil
}

// dialRaw verifies the socket file, then connects. Both the control
// dial and Generate's per-call dial go through here, so no code path
// reaches the peer without the trust check. A failed check is a
// trust refusal (ErrUntrustedSocket), never ErrUnavailable: the
// supervisor's dial loop retries either way, but the operator's log
// must say which one it was.
func dialRaw(ctx context.Context, socketPath string) (net.Conn, error) {
	if err := checkSocketTrust(socketPath, os.Getuid()); err != nil {
		return nil, err
	}
	var d net.Dialer
	conn, err := d.DialContext(ctx, "unix", socketPath)
	if err != nil {
		return nil, fmt.Errorf("%w: dial %s: %w", ErrUnavailable, socketPath, err)
	}
	return conn, nil
}

func (c *UnixClient) handshake(ctx context.Context) error {
	return c.roundTripLocked(ctx,
		frame{Op: "hello", Proto: protoVersion, Client: "torch-platform"},
		"hello_ack")
}

// exchangeLocked sends one frame on the control connection and
// returns the raw reply line. Callers hold no lock; the method takes
// it.
func (c *UnixClient) exchangeLocked(ctx context.Context, send frame) ([]byte, error) {
	return c.exchangeAnyLocked(ctx, send)
}

// exchangeAnyLocked is exchangeLocked for the other frame shapes
// (generate is not one of them: it runs on its own connection).
func (c *UnixClient) exchangeAnyLocked(ctx context.Context, send any) ([]byte, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed.Load() {
		return nil, ErrClosed
	}
	deadline, ok := ctx.Deadline()
	if !ok {
		deadline = time.Now().Add(5 * time.Second)
	}
	if err := c.conn.SetDeadline(deadline); err != nil {
		return nil, fmt.Errorf("engine: set deadline: %w", err)
	}
	defer func() { _ = c.conn.SetDeadline(time.Time{}) }()

	line, err := json.Marshal(send)
	if err != nil {
		return nil, fmt.Errorf("engine: marshal frame: %w", err)
	}
	if _, err := c.conn.Write(append(line, '\n')); err != nil {
		c.poisonLocked()
		return nil, fmt.Errorf("%w: write frame: %w", ErrHandshake, err)
	}
	raw, complete, err := readFrame(c.r)
	if err != nil {
		// A failed read can leave the connection desynchronized: a
		// timeout means the reply may still be in flight, a partial
		// frame means its remainder is, and an oversized frame means
		// its tail is. In every case the next frame read could
		// consume bytes that answer THIS request and present them as
		// the next caller's result (the panel's stale-frame finding:
		// a healthy engine reported down, and a timed-out Embed's
		// late vectors returned to the next Embed caller). Discard
		// the connection; callers after this one get ErrClosed and
		// the supervisor redials a fresh, aligned connection.
		//
		// A clean EOF belongs on the same side of the line (critic
		// cycle 1, L49): it means the engine closed the connection,
		// so the socket is dead even though no frame was consumed.
		// Leaving the client unpoisoned kept every later exchange
		// writing into the closed peer and failing as a fresh
		// handshake error forever, instead of retiring the client
		// for the supervisor to replace.
		if complete || errors.Is(err, ErrFrameTooLarge) || errors.Is(err, io.EOF) || isTimeoutErr(err) {
			c.poisonLocked()
		}
		return nil, classifyReplyErr(err)
	}
	return raw, nil
}

// poisonLocked retires the control connection after a failure that
// may have desynchronized its frame stream. The caller holds c.mu
// (the exchange lock or Close's lock). Later exchanges refuse with
// ErrClosed; Health reports the client closed. The supervisor owns
// the replacement: it drops a closed client when the incarnation
// dies and redials on the next launch.
func (c *UnixClient) poisonLocked() {
	if c.closed.Load() {
		return
	}
	c.closed.Store(true)
	_ = c.conn.Close()
}

// isTimeoutErr reports whether err is a deadline expiry, direct or
// wrapped: a net.Error timeout, or the exchange context's own
// deadline (which surfaces as context.DeadlineExceeded when the
// socket read is interrupted by it).
func isTimeoutErr(err error) bool {
	var netErr net.Error
	if errors.As(err, &netErr) && netErr.Timeout() {
		return true
	}
	return errors.Is(err, context.DeadlineExceeded)
}

// roundTripLocked sends one frame and validates the op of the reply.
// Callers hold no lock; the method takes it.
func (c *UnixClient) roundTripLocked(ctx context.Context, send frame, wantOp string) error {
	raw, err := c.exchangeLocked(ctx, send)
	if err != nil {
		return err
	}
	var reply frame
	if err := json.Unmarshal(raw, &reply); err != nil {
		return fmt.Errorf("%w: reply is not JSON: %w", ErrHandshake, err)
	}
	if reply.Op != wantOp {
		return fmt.Errorf("%w: got op %q, want %q", ErrHandshake, reply.Op, wantOp)
	}
	if send.Op == "hello" && reply.Proto != protoVersion {
		return fmt.Errorf("%w: protocol %d, want %d", ErrHandshake, reply.Proto, protoVersion)
	}
	return nil
}

// probeClient returns the reserved probe connection, dialing and
// handshaking it on first use. A poisoned probe is returned
// as-is: its exchanges refuse with ErrClosed and the supervisor
// owns replacement, exactly like the control connection.
func (c *UnixClient) probeClient(ctx context.Context) (*UnixClient, error) {
	if c.closed.Load() {
		return nil, ErrClosed
	}
	c.probeMu.Lock()
	defer c.probeMu.Unlock()
	if c.probe != nil {
		return c.probe, nil
	}
	conn, err := dialRaw(ctx, c.socketPath)
	if err != nil {
		return nil, err
	}
	pc := &UnixClient{conn: conn, r: bufio.NewReader(conn), socketPath: c.socketPath}
	if err := pc.handshake(ctx); err != nil {
		_ = conn.Close()
		return nil, err
	}
	c.probe = pc
	return pc, nil
}

// Health pings the engine over the probe connection, so a slow
// Embed on the control connection cannot starve it (G339).
func (c *UnixClient) Health(ctx context.Context) (HealthStatus, error) {
	pc, err := c.probeClient(ctx)
	if err != nil {
		if errors.Is(err, ErrClosed) {
			return HealthStatus{OK: false, Detail: "client closed"}, nil
		}
		return HealthStatus{OK: false, Detail: err.Error()}, nil
	}
	if err := pc.roundTripLocked(ctx, frame{Op: "ping"}, "pong"); err != nil {
		if errors.Is(err, ErrClosed) {
			return HealthStatus{OK: false, Detail: "client closed"}, nil
		}
		return HealthStatus{OK: false, Detail: err.Error()}, nil
	}
	return HealthStatus{OK: true, Detail: "socket handshake + ping ok"}, nil
}

// DebugInfo returns the engine's self-report: the loaded model, its
// coverage-gate result, and its serving counters, as the engine
// reported them. The platform's /debug route includes it when the
// wired client offers it. It runs on the probe connection (G339),
// beside Health.
func (c *UnixClient) DebugInfo(ctx context.Context) (map[string]any, error) {
	pc, err := c.probeClient(ctx)
	if err != nil {
		return nil, err
	}
	raw, err := pc.exchangeLocked(ctx, frame{Op: "debug"})
	if err != nil {
		return nil, err
	}
	var info map[string]any
	if err := json.Unmarshal(raw, &info); err != nil {
		return nil, fmt.Errorf("%w: debug reply is not JSON: %w", ErrHandshake, err)
	}
	if op, _ := info["op"].(string); op != "debug_info" {
		return nil, fmt.Errorf("%w: got op %q, want %q", ErrHandshake, op, "debug_info")
	}
	return info, nil
}

// Generate runs one completion on the engine and streams its token
// events. The call blocks until the engine produces its first frame:
// a refusal that arrives before any token (a bad prompt, a context
// overflow, a model mismatch) is returned as the call's error, mapped
// onto the named vocabulary, instead of surfacing as an empty stream.
// An engine failure after streaming has begun (a named error frame,
// or the connection dying with the engine process) is delivered as
// one terminal TokenEvent with Err set, so a mid-generation failure
// reaches the caller by name instead of ending as a silently closed
// stream (TODO T-9.12).
func (c *UnixClient) Generate(ctx context.Context, req GenerateRequest) (<-chan TokenEvent, error) {
	if c.closed.Load() {
		return nil, ErrClosed
	}
	conn, err := dialRaw(ctx, c.socketPath)
	if err != nil {
		return nil, err
	}
	gc := &UnixClient{conn: conn, r: bufio.NewReader(conn), socketPath: c.socketPath}
	if err := gc.handshake(ctx); err != nil {
		_ = conn.Close()
		return nil, err
	}
	wire := genFrame{
		Op:               "generate",
		Model:            req.Model,
		Prompt:           req.Prompt,
		MaxTokens:        req.MaxTokens,
		Temperature:      req.Temperature,
		TopP:             req.TopP,
		Stop:             req.Stop,
		Seed:             req.Seed,
		TopK:             req.TopK,
		PresencePenalty:  req.PresencePenalty,
		FrequencyPenalty: req.FrequencyPenalty,
	}
	line, err := json.Marshal(wire)
	if err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("engine: marshal generate frame: %w", err)
	}
	if _, err := conn.Write(append(line, '\n')); err != nil {
		_ = conn.Close()
		return nil, fmt.Errorf("%w: write generate frame: %w", ErrUnavailable, err)
	}

	out := make(chan TokenEvent, 16)
	started := make(chan error, 1)
	go gc.streamGenerate(ctx, out, started)
	select {
	case err := <-started:
		if err != nil {
			return nil, err
		}
		return out, nil
	case <-ctx.Done():
		_ = conn.Close()
		return nil, ctx.Err()
	}
}

// streamGenerate is the read loop behind Generate. It owns the
// per-generation connection, closes the event channel exactly once,
// and reports how the stream began on started (nil once the first
// token frame has been accepted, the refusal otherwise), exactly
// once.
func (c *UnixClient) streamGenerate(ctx context.Context, out chan<- TokenEvent, started chan<- error) {
	defer close(out)
	defer func() { _ = c.conn.Close() }()
	// A caller that goes away mid-generation unblocks the read.
	// The watcher also retires when the stream ends: without the
	// done arm, a caller whose context is never cancelled (a
	// one-shot CLI run) leaks one parked goroutine per generation
	// for the life of the process.
	done := make(chan struct{})
	defer close(done)
	go func() {
		select {
		case <-ctx.Done():
			_ = c.conn.Close()
		case <-done:
		}
	}()

	signaled := false
	signal := func(err error) {
		if !signaled {
			signaled = true
			started <- err
		}
	}
	// fail delivers a post-start failure as the terminal event: the
	// caller sees the named error, never a bare channel close.
	fail := func(err error) {
		select {
		case out <- TokenEvent{Err: err}:
		case <-ctx.Done():
		}
	}
	// total is the aggregate streamed text, bounded by
	// maxGenerationBytes (see the constant).
	var total int
	for {
		raw, _, err := readFrame(c.r)
		if err != nil {
			// An oversized frame keeps its own name; every other
			// read failure means the connection died under the
			// generation.
			died := fmt.Errorf("%w: generate stream closed early: %w", ErrEngineDied, err)
			if errors.Is(err, ErrFrameTooLarge) {
				died = err
			}
			switch {
			case ctx.Err() != nil:
				signal(ctx.Err())
			case signaled:
				// The connection died mid-generation: the engine
				// process is gone or the socket broke under it.
				fail(died)
			default:
				signal(died)
			}
			return
		}
		var f genFrame
		if err := json.Unmarshal(raw, &f); err != nil {
			err := fmt.Errorf("%w: generate reply is not JSON: %w", ErrHandshake, err)
			if signaled {
				fail(err)
			} else {
				signal(err)
			}
			return
		}
		switch f.Op {
		case "token":
			signal(nil)
			total += len(f.Text)
			if total > maxGenerationBytes {
				fail(fmt.Errorf("%w: generation produced more than %d bytes", ErrGenerationFailed, maxGenerationBytes))
				return
			}
			ev := TokenEvent{
				Text:         f.Text,
				TokenID:      f.TokenID,
				Done:         f.Done,
				FinishReason: f.FinishReason,
			}
			select {
			case out <- ev:
			case <-ctx.Done():
				return
			}
			if f.Done {
				return
			}
		case "error":
			// Before the first token, the refusal is Generate's
			// error return. After it, the refusal is the terminal
			// error event (TODO T-9.12).
			if signaled {
				fail(mapEngineError(f))
			} else {
				signal(mapEngineError(f))
			}
			return
		default:
			err := fmt.Errorf("%w: unexpected op %q in generate stream", ErrHandshake, f.Op)
			if signaled {
				fail(err)
			} else {
				signal(err)
			}
			return
		}
	}
}

func mapEngineError(f genFrame) error {
	msg := f.Message
	if msg == "" {
		msg = f.Code
	}
	switch f.Code {
	case "bad_request", "context_overflow", "model_not_found", "protocol_mismatch":
		return fmt.Errorf("%w: %s", ErrBadRequest, msg)
	case "not_implemented":
		return fmt.Errorf("%w: %s", ErrNotImplemented, msg)
	case "engine_died":
		return fmt.Errorf("%w: %s", ErrEngineDied, msg)
	case "engine_busy":
		return fmt.Errorf("%w: %s", ErrEngineBusy, msg)
	case "forward_failed", "detokenize_failed":
		return fmt.Errorf("%w: %s: %s", ErrGenerationFailed, f.Code, msg)
	default:
		return fmt.Errorf("engine: %s: %s", f.Code, msg)
	}
}

// embedFrame is the embed request and reply shape: the request
// carries the inputs, the reply carries one vector per input in
// order, or an error frame with a named code (TODO T-9.15).
type embedFrame struct {
	Op         string      `json:"op"`
	Model      string      `json:"model,omitempty"`
	Input      []string    `json:"input,omitempty"`
	Embeddings [][]float32 `json:"embeddings,omitempty"`
	Code       string      `json:"code,omitempty"`
	Message    string      `json:"message,omitempty"`
}

// Embed runs the protocol's embed operation on the control
// connection: the engine tokenizes each input and answers with
// mean-pooled, L2-normalized vectors from the model's own embedding
// table (normalization is the engine's contract; this client passes
// the vectors through unchecked). An engine error frame maps onto
// the named vocabulary like a generate refusal does.
func (c *UnixClient) Embed(ctx context.Context, req EmbedRequest) (EmbedResponse, error) {
	raw, err := c.exchangeAnyLocked(ctx, embedFrame{Op: "embed", Model: req.Model, Input: req.Input})
	if err != nil {
		return EmbedResponse{}, err
	}
	var reply embedFrame
	if err := json.Unmarshal(raw, &reply); err != nil {
		return EmbedResponse{}, fmt.Errorf("%w: embed reply is not JSON: %w", ErrHandshake, err)
	}
	switch reply.Op {
	case "embeddings":
		model := reply.Model
		if model == "" {
			model = req.Model
		}
		return EmbedResponse{Model: model, Vectors: reply.Embeddings}, nil
	case "error":
		return EmbedResponse{}, mapEngineError(genFrame{Code: reply.Code, Message: reply.Message})
	default:
		return EmbedResponse{}, fmt.Errorf("%w: got op %q, want %q", ErrHandshake, reply.Op, "embeddings")
	}
}

// chatTemplateFrame is the chat_template request/reply shape.
type chatTemplateFrame struct {
	Op       string `json:"op"`
	Template string `json:"template,omitempty"`
	BOSToken string `json:"bos_token,omitempty"`
	EOSToken string `json:"eos_token,omitempty"`
	Code     string `json:"code,omitempty"`
	Message  string `json:"message,omitempty"`
}

// ChatTemplate fetches the model's own chat template from the
// engine (TODO T-9.16). A model whose file carries none answers
// ErrNoChatTemplate, by name.
func (c *UnixClient) ChatTemplate(ctx context.Context) (ChatTemplate, error) {
	raw, err := c.exchangeAnyLocked(ctx, chatTemplateFrame{Op: "chat_template"})
	if err != nil {
		return ChatTemplate{}, err
	}
	var reply chatTemplateFrame
	if err := json.Unmarshal(raw, &reply); err != nil {
		return ChatTemplate{}, fmt.Errorf("%w: chat template reply is not JSON: %w", ErrHandshake, err)
	}
	switch reply.Op {
	case "chat_template":
		return ChatTemplate{Template: reply.Template, BOSToken: reply.BOSToken, EOSToken: reply.EOSToken}, nil
	case "error":
		if reply.Code == "no_chat_template" {
			return ChatTemplate{}, fmt.Errorf("%w: %s", ErrNoChatTemplate, reply.Message)
		}
		return ChatTemplate{}, mapEngineError(genFrame{Code: reply.Code, Message: reply.Message})
	default:
		return ChatTemplate{}, fmt.Errorf("%w: got op %q, want %q", ErrHandshake, reply.Op, "chat_template")
	}
}

// Close shuts both standing connections down. Later calls refuse
// with ErrClosed; generations already streaming on their own
// connections are governed by their request contexts.
func (c *UnixClient) Close() error {
	c.probeMu.Lock()
	probe := c.probe
	c.probe = nil
	c.probeMu.Unlock()
	if probe != nil {
		_ = probe.Close()
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed.Load() {
		return nil
	}
	c.closed.Store(true)
	return c.conn.Close()
}
