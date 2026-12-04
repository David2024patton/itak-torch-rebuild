// Package server is the platform's HTTP face.
//
// The shape is the correction to the old platform's serving layer:
//
//   - Binds where main tells it (127.0.0.1 by default there); this
//     package never widens the bind on its own.
//   - Every route except /healthz sits behind the auth middleware.
//   - Handlers validate requests fully before touching the engine, and
//     engine failures map to named, honest HTTP errors. No handler
//     fabricates a success: unconfigured engine = 503 engine_unavailable,
//     unimplemented engine op = 501 not_implemented.
//   - Requests flow through the scheduler's priority lanes and
//     non-streaming completions through the exact-match response
//     cache — except unseeded sampled requests (temperature > 0
//     with no seed): those bypass the cache on both sides, because
//     replaying the first caller's sample would freeze the
//     variation the caller asked the temperature for. Seeded and
//     temperature-0 requests are deterministic and do cache.
//   - Every operational limit (generation cap and deadline, body
//     size, header and idle timeouts, lane queue caps, cache size)
//     is operator config with a default, threaded from torchd's
//     flags; nothing is a compiled-in literal.
//   - /debug (behind auth) serves the diag registry plus scheduler and
//     cache stats, so the running system can explain itself.
package server

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"math"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/auth"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/cache"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/chattemplate"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/diag"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/scheduler"
)

// Defaults for the operational limits Config leaves unset. They are
// the values torchd's flags default to as well; the flags are how an
// operator changes them, never a rebuild.
const (
	defaultMaxTokensCap       = 8192
	defaultGenerationTimeout  = time.Hour
	defaultMaxBodyBytes       = 1 << 20 // 1 MiB
	defaultReadHeaderTimeout  = 10 * time.Second
	defaultIdleTimeout        = 90 * time.Second
	defaultMaxWaitersPerLane  = 128
	defaultCacheMaxEntries    = 1024
	defaultCachePurgeInterval = time.Minute
)

// Config wires the server. Zero values get safe defaults in New.
type Config struct {
	// Engine is the token engine client. Nil means none configured:
	// routes then refuse with engine_unavailable.
	Engine engine.Client
	// APIKey is required on every route except /healthz. Empty fails
	// closed (the middleware rejects everything).
	APIKey string
	// Models is the advertised model list for /v1/models.
	Models []string
	// CacheTTL is the response-cache retention; <= 0 disables caching.
	CacheTTL time.Duration
	// MaxConcurrent bounds simultaneous engine jobs; < 1 becomes 4.
	MaxConcurrent int
	// MaxTokensCap bounds one request's max_tokens; a request past
	// the cap is refused by name before the engine is touched.
	// < 1 becomes 8192.
	MaxTokensCap int
	// GenerationTimeout is the per-generation wall-clock deadline:
	// one generation may hold its engine slot at most this long.
	// <= 0 becomes 1 hour.
	GenerationTimeout time.Duration
	// MaxBodyBytes caps one request body. < 1 becomes 1 MiB.
	MaxBodyBytes int64
	// ReadHeaderTimeout bounds how long a client may take to send
	// request headers. <= 0 becomes 10 seconds.
	ReadHeaderTimeout time.Duration
	// IdleTimeout bounds how long an idle keep-alive connection is
	// held open. <= 0 becomes 90 seconds.
	IdleTimeout time.Duration
	// MaxWaitersPerLane caps each scheduler lane's wait queue; a
	// request past the cap is refused as engine_busy. < 1 becomes 128.
	MaxWaitersPerLane int
	// CacheMaxEntries caps the response cache's size. < 1 becomes 1024.
	CacheMaxEntries int
	// CachePurgeInterval is how often the cache janitor runs
	// PurgeExpired. <= 0 becomes 1 minute.
	CachePurgeInterval time.Duration
	// ChatTemplate, when set, is the chat template every chat
	// request is rendered with (TODO T-9.16), overriding the
	// engine-reported one. ChatBOSToken and ChatEOSToken supply its
	// special-token variables. When unset, the template comes from
	// the engine (the model's own GGUF template); a model with no
	// template falls back to role flattening, visibly, in /debug.
	ChatTemplate string
	// ChatBOSToken is the bos_token value for a configured template.
	ChatBOSToken string
	// ChatEOSToken is the eos_token value for a configured template.
	ChatEOSToken string
	// Logger receives handler diagnostics; nil uses slog.Default().
	Logger *slog.Logger
}

// Server is the wired HTTP handler plus its modules.
type Server struct {
	cfg   Config
	log   *slog.Logger
	eng   engine.Client
	diag  *diag.Registry
	cache *cache.Cache[[]byte]
	sched *scheduler.Scheduler
	mux   http.Handler

	// Cache janitor lifecycle: the goroutine runs while the server
	// does, and Close stops it before closing the scheduler.
	cacheStop chan struct{}
	cacheDone chan struct{}
	closeOnce sync.Once

	// tele is the OTLP metric pipeline when one is configured
	// (diag.SetupTelemetry); nil keeps the counters in /debug
	// only. Close flushes it.
	tele *diag.Telemetry

	// Chat template resolution (TODO T-9.16): resolved lazily and
	// cached once the outcome is definitive (a template, or the
	// engine's named no-template answer). Transient fetch errors
	// surface to the request that hit them and are retried on the
	// next request rather than cached. tplMu guards the cached
	// outcome only; it is never held across the fetch.
	tplMu     sync.Mutex
	tpl       *engine.ChatTemplate
	tplSource string // "", "config", "engine", "none"
	tplDone   bool

	// Parsed chat templates, keyed by the template text's hash:
	// the parse half of a render is paid once per distinct
	// template text, not once per request. parseFn is the parse
	// seam, a field so tests can count parses through it.
	parsedMu sync.Mutex
	parsed   map[string]chattemplate.Template
	parseFn  func(string) (chattemplate.Template, error)
}

// New builds the route table and modules.
func New(cfg Config) *Server {
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	if cfg.MaxConcurrent < 1 {
		cfg.MaxConcurrent = 4
	}
	if cfg.MaxTokensCap < 1 {
		cfg.MaxTokensCap = defaultMaxTokensCap
	}
	if cfg.GenerationTimeout <= 0 {
		cfg.GenerationTimeout = defaultGenerationTimeout
	}
	if cfg.MaxBodyBytes < 1 {
		cfg.MaxBodyBytes = defaultMaxBodyBytes
	}
	if cfg.ReadHeaderTimeout <= 0 {
		cfg.ReadHeaderTimeout = defaultReadHeaderTimeout
	}
	if cfg.IdleTimeout <= 0 {
		cfg.IdleTimeout = defaultIdleTimeout
	}
	if cfg.MaxWaitersPerLane < 1 {
		cfg.MaxWaitersPerLane = defaultMaxWaitersPerLane
	}
	if cfg.CacheMaxEntries < 1 {
		cfg.CacheMaxEntries = defaultCacheMaxEntries
	}
	if cfg.CachePurgeInterval <= 0 {
		cfg.CachePurgeInterval = defaultCachePurgeInterval
	}
	eng := cfg.Engine
	if eng == nil {
		eng = engine.Unavailable{}
	}
	s := &Server{
		cfg:     cfg,
		log:     cfg.Logger,
		eng:     eng,
		diag:    diag.New(),
		cache:   cache.NewWithLimit[[]byte](cfg.CacheTTL, cfg.CacheMaxEntries),
		sched:   scheduler.New(cfg.MaxConcurrent, cfg.MaxWaitersPerLane),
		parsed:  make(map[string]chattemplate.Template),
		parseFn: chattemplate.Parse,
	}
	if cfg.CacheTTL > 0 {
		s.cacheStop = make(chan struct{})
		s.cacheDone = make(chan struct{})
		go s.cacheJanitor()
	}

	// Telemetry (G239): mirror the diag counters to our own OTLP
	// collector when OTEL_EXPORTER_OTLP_ENDPOINT is set; unset,
	// SetupTelemetry installs the no-op provider and the counters
	// stay in /debug only. A setup failure is logged, never
	// fatal: telemetry must not take serving down with it.
	if tele, err := diag.SetupTelemetry(context.Background(), cfg.Logger); err != nil {
		cfg.Logger.Error("telemetry setup failed; metrics stay in /debug only", "err", err)
	} else if tele != nil {
		if err := s.diag.AttachMeterProvider(tele.Provider()); err != nil {
			cfg.Logger.Error("telemetry setup failed; metrics stay in /debug only", "err", err)
		} else {
			s.tele = tele
		}
	}

	mux := http.NewServeMux()
	mux.HandleFunc("GET /healthz", s.handleHealthz)
	mux.HandleFunc("GET /v1/models", s.handleModels)
	mux.HandleFunc("POST /v1/chat/completions", s.handleChatCompletions)
	mux.HandleFunc("POST /v1/embeddings", s.handleEmbeddings)
	mux.HandleFunc("GET /debug", s.handleDebug)

	mw := auth.New(cfg.APIKey, s.diag, "/healthz")
	s.mux = mw.Wrap(mux)
	return s
}

// Handler returns the fully wrapped route table.
func (s *Server) Handler() http.Handler { return s.mux }

// Close stops the cache janitor, then the scheduler, failing any
// queued requests. It is safe to call more than once.
func (s *Server) Close() {
	s.closeOnce.Do(func() {
		if s.cacheStop != nil {
			close(s.cacheStop)
			<-s.cacheDone
		}
		s.sched.Close()
		if s.tele != nil {
			ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
			_ = s.tele.Shutdown(ctx)
			cancel()
		}
	})
}

// cacheJanitor is the production caller of the cache's PurgeExpired:
// expired entries leave on the configured interval instead of only
// when their key happens to be read again.
func (s *Server) cacheJanitor() {
	defer close(s.cacheDone)
	t := time.NewTicker(s.cfg.CachePurgeInterval)
	defer t.Stop()
	for {
		select {
		case <-s.cacheStop:
			return
		case <-t.C:
			if n := s.cache.PurgeExpired(); n > 0 {
				s.log.Debug("response cache janitor purged expired entries", "count", n)
			}
		}
	}
}

// HTTPServer builds the http.Server with production timeouts. There is
// deliberately no WriteTimeout or ReadTimeout: generations stream for
// minutes (bounded by the per-generation deadline instead). Header
// reads and idle conns are bounded by the configured values.
func (s *Server) HTTPServer(addr string) *http.Server {
	return &http.Server{
		Addr:              addr,
		Handler:           s.mux,
		ReadHeaderTimeout: s.cfg.ReadHeaderTimeout,
		IdleTimeout:       s.cfg.IdleTimeout,
	}
}

// --- shared helpers ----------------------------------------------------

type errorBody struct {
	Error apiError `json:"error"`
}

type apiError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
	Param   string `json:"param,omitempty"`
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func (s *Server) writeError(w http.ResponseWriter, status int, code, message, param string) {
	s.diag.RecordError()
	writeJSON(w, status, errorBody{Error: apiError{Code: code, Message: message, Param: param}})
}

func (s *Server) invalidRequest(w http.ResponseWriter, message, param string) {
	s.writeError(w, http.StatusBadRequest, "invalid_request", message, param)
}

// engineErrorStatus maps a named engine error to its honest HTTP
// status and wire code. It is the single mapping both the plain
// error path and the streaming terminal-error frame use, so a
// failure carries the same name however it surfaces.
func engineErrorStatus(err error) (status int, code string) {
	switch {
	case errors.Is(err, engine.ErrUnavailable):
		return http.StatusServiceUnavailable, "engine_unavailable"
	case errors.Is(err, engine.ErrNotImplemented):
		return http.StatusNotImplemented, "not_implemented"
	case errors.Is(err, engine.ErrBadRequest):
		return http.StatusBadRequest, "invalid_request"
	case errors.Is(err, engine.ErrEngineDied):
		return http.StatusBadGateway, "engine_died"
	case errors.Is(err, engine.ErrEngineBusy):
		return http.StatusServiceUnavailable, "engine_busy"
	case errors.Is(err, engine.ErrGenerationFailed):
		return http.StatusBadGateway, "generation_failed"
	case errors.Is(err, engine.ErrTimeout):
		return http.StatusGatewayTimeout, "engine_timeout"
	case errors.Is(err, engine.ErrFrameTooLarge):
		return http.StatusBadGateway, "engine_frame_too_large"
	default:
		return http.StatusBadGateway, "engine_error"
	}
}

// engineError maps a named engine error to its honest HTTP form.
func (s *Server) engineError(w http.ResponseWriter, err error) {
	s.diag.RecordEngineError()
	status, code := engineErrorStatus(err)
	if status == http.StatusBadGateway && code == "engine_error" {
		s.log.Error("engine call failed", "err", err)
	}
	s.writeError(w, status, code, err.Error(), "")
}

func (s *Server) decodeBody(w http.ResponseWriter, r *http.Request, v any) error {
	r.Body = http.MaxBytesReader(w, r.Body, s.cfg.MaxBodyBytes)
	dec := json.NewDecoder(r.Body)
	dec.DisallowUnknownFields()
	if err := dec.Decode(v); err != nil {
		return fmt.Errorf("body is not valid JSON: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return errors.New("body must contain exactly one JSON value")
		}
		return fmt.Errorf("body is not valid JSON: %w", err)
	}
	return nil
}

func newID(prefix string) string {
	var b [8]byte
	if _, err := rand.Read(b[:]); err != nil {
		return prefix + "static"
	}
	return prefix + hex.EncodeToString(b[:])
}

// acquire takes a scheduler slot for an engine call, writing the error
// response itself when the slot cannot be had. ok=false means the
// handler must return immediately.
//
// Priority is assigned here, server-side, and every HTTP request takes
// the normal lane: the high lane is reserved for in-process operator
// work, and a client header must never be able to claim it (the old
// X-Torch-Priority header is ignored).
func (s *Server) acquire(w http.ResponseWriter, r *http.Request) (release func(), ok bool) {
	release, err := s.sched.Acquire(r.Context(), scheduler.PriorityNormal)
	if err != nil {
		if errors.Is(err, scheduler.ErrClosed) {
			s.writeError(w, http.StatusServiceUnavailable, "scheduler_closed", "server is shutting down", "")
		}
		if errors.Is(err, scheduler.ErrQueueFull) {
			// The same refusal the engine gives when its own
			// bounded queue fills: engine_busy, by name.
			s.writeError(w, http.StatusServiceUnavailable, "engine_busy", "all engine slots are busy and the wait queue is full", "")
		}
		// Otherwise the client went away mid-wait; nothing to write to.
		return nil, false
	}
	return release, true
}

// --- handlers ----------------------------------------------------------

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	s.diag.RecordRequest("GET /healthz")
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	h, _ := s.eng.Health(ctx)
	// This route is unauthenticated, so its detail is static: a
	// coarse state class only. The engine's own error strings
	// (socket paths, supervisor state) stay behind auth on /debug.
	detail := "down"
	if h.OK {
		detail = "ok"
	} else if _, unavail := s.eng.(engine.Unavailable); unavail {
		detail = "unavailable"
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"status": "ok",
		"engine": map[string]any{"ok": h.OK, "detail": detail},
	})
}

func (s *Server) handleModels(w http.ResponseWriter, _ *http.Request) {
	s.diag.RecordRequest("GET /v1/models")
	data := make([]map[string]any, 0, len(s.cfg.Models))
	for _, m := range s.cfg.Models {
		data = append(data, map[string]any{"id": m, "object": "model", "owned_by": "itak-torch"})
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "data": data})
}

// toolFunction is the wire shape of one function inside a tool
// definition or a tool call. Parameters and Arguments are
// decoded JSON objects, kept as maps: templates serialize them
// with tojson, whose sorted-key default makes the rendered form
// independent of map order.
type toolFunction struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
	Arguments   map[string]any `json:"arguments"`
}

// chatTool is the wire shape of one entry of a request's tools
// array: {"type": "function", "function": {...}}.
type chatTool struct {
	Type     string       `json:"type"`
	Function toolFunction `json:"function"`
}

// chatToolCall is the wire shape of one entry of an assistant
// message's tool_calls array.
type chatToolCall struct {
	ID       string       `json:"id"`
	Type     string       `json:"type"`
	Function toolFunction `json:"function"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
	// Tool fields (OpenAI-shaped): a tool message's name and
	// tool_call_id, and an assistant message's tool calls,
	// reasoning content, recipient, and end-of-turn flag. They
	// ride to the chat template, whose tool branches read them;
	// before they existed here, a tool message rendered with an
	// empty name and a tool call rendered as plain text.
	Name             string         `json:"name"`
	ToolCallID       string         `json:"tool_call_id"`
	ToolCalls        []chatToolCall `json:"tool_calls"`
	ReasoningContent string         `json:"reasoning_content"`
	Recipient        string         `json:"recipient"`
	EndTurn          *bool          `json:"end_turn"`
}

type chatRequest struct {
	Model       string        `json:"model"`
	Messages    []chatMessage `json:"messages"`
	Tools       []chatTool    `json:"tools"`
	Stream      bool          `json:"stream"`
	MaxTokens   int           `json:"max_tokens"`
	Temperature *float64      `json:"temperature"`
	TopP        *float64      `json:"top_p"`
	Stop        []string      `json:"stop"`
	// Sampling parity fields (TODO T-9.13), OpenAI-shaped.
	Seed             *uint64  `json:"seed"`
	TopK             *int     `json:"top_k"`
	PresencePenalty  *float64 `json:"presence_penalty"`
	FrequencyPenalty *float64 `json:"frequency_penalty"`
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	s.diag.RecordRequest("POST /v1/chat/completions")
	var req chatRequest
	if err := s.decodeBody(w, r, &req); err != nil {
		s.invalidRequest(w, err.Error(), "")
		return
	}
	if msg := validateChat(&req); msg != nil {
		s.invalidRequest(w, msg.text, msg.param)
		return
	}
	if req.MaxTokens > s.cfg.MaxTokensCap {
		s.invalidRequest(w, fmt.Sprintf("max_tokens exceeds the server cap of %d", s.cfg.MaxTokensCap), "max_tokens")
		return
	}
	// One generation gets one bounded context. The per-generation
	// deadline is what keeps a single context-sized request from
	// holding its engine slot on any operational horizon: when it
	// fires, the generation ends and is named, below and in the
	// streaming path.
	ctx, cancel := context.WithTimeout(r.Context(), s.cfg.GenerationTimeout)
	defer cancel()
	r = r.WithContext(ctx)

	// The response cache is consulted before any prompt work: a
	// cache hit is the cheapest request the platform serves and
	// must not pay a template render (or even a template fetch)
	// to be served.
	cacheable := chatCacheable(&req)
	var cacheKey string
	if cacheable && !req.Stream {
		cacheKey = chatCacheKey(&req)
		if body, hit := s.cache.Get(cacheKey); hit {
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Torch-Cache", "hit")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(body)
			return
		}
	}

	if req.Stream {
		s.streamChat(w, r, &req)
		return
	}

	// The prompt build runs inside the scheduler gate, so render
	// CPU is bounded by the same concurrency cap that protects
	// the engine (the streaming path acquires first inside
	// streamChat, the same ordering).
	release, ok := s.acquire(w, r)
	if !ok {
		return
	}
	defer release()

	prompt, err := s.buildPrompt(r.Context(), &req)
	if err != nil {
		// The model's own template could not be rendered. That is
		// a named platform failure, never a silent fallback to
		// flattening: the caller learns the prompt would be wrong.
		s.log.Error("chat template render failed", "err", err)
		s.writeError(w, http.StatusBadGateway, "chat_template_error", err.Error(), "")
		return
	}
	greq := engine.GenerateRequest{
		Model:            req.Model,
		Prompt:           prompt,
		MaxTokens:        req.MaxTokens,
		Temperature:      req.Temperature,
		TopP:             req.TopP,
		Stop:             req.Stop,
		Seed:             req.Seed,
		TopK:             req.TopK,
		PresencePenalty:  req.PresencePenalty,
		FrequencyPenalty: req.FrequencyPenalty,
	}

	s.diag.RecordEngineCall()
	ch, err := s.eng.Generate(r.Context(), greq)
	if err != nil {
		s.engineError(w, err)
		return
	}
	var sb strings.Builder
	finish := "stop"
	sawDone := false
	for ev := range ch {
		if ev.Err != nil {
			// Terminal error event (TODO T-9.12): the generation
			// failed after it started. Nothing has been written
			// yet on this path, so the failure answers with its
			// honest HTTP status instead of a truncated 200.
			s.engineError(w, ev.Err)
			return
		}
		sb.WriteString(ev.Text)
		if ev.Done {
			sawDone = true
			if ev.FinishReason != "" {
				finish = ev.FinishReason
			}
		}
	}
	if !sawDone {
		switch {
		case errors.Is(r.Context().Err(), context.DeadlineExceeded):
			// The per-generation deadline fired and ended the
			// stream: a named failure, never a short success.
			s.engineError(w, fmt.Errorf("%w: generation exceeded the configured deadline of %s",
				engine.ErrGenerationFailed, s.cfg.GenerationTimeout))
		case r.Context().Err() != nil:
			// The stream died with the client; no honest response exists.
			s.diag.RecordEngineError()
		default:
			// The client closed the channel with neither a done nor an
			// error event: a contract violation, reported as an engine
			// death rather than served as a short completion.
			s.engineError(w, fmt.Errorf("%w: generation stream ended without a terminal event", engine.ErrEngineDied))
		}
		return
	}

	resp := map[string]any{
		"id":      newID("chatcmpl-"),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   req.Model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       map[string]any{"role": "assistant", "content": sb.String()},
			"finish_reason": finish,
		}},
	}
	body, err := json.Marshal(resp)
	if err != nil {
		s.engineError(w, fmt.Errorf("marshal completion: %w", err))
		return
	}
	if cacheable {
		s.cache.Set(cacheKey, body)
		w.Header().Set("X-Torch-Cache", "miss")
	} else {
		w.Header().Set("X-Torch-Cache", "skip")
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(body)
}

func (s *Server) streamChat(w http.ResponseWriter, r *http.Request, req *chatRequest) {
	// The streaming capability check comes first, before the
	// scheduler slot and before the engine: a writer that cannot
	// stream must refuse the request before any generation is
	// started on the engine's per-call connection, where nobody
	// would ever read it.
	flusher, ok := w.(http.Flusher)
	if !ok {
		s.writeError(w, http.StatusInternalServerError, "streaming_unsupported", "response writer cannot stream", "")
		return
	}
	release, ok := s.acquire(w, r)
	if !ok {
		return
	}
	defer release()

	// The prompt build happens after the acquire, so render CPU
	// sits inside the scheduler gate on this path too. Nothing
	// has been written yet, so a render failure answers with the
	// same named error the non-streaming path uses.
	prompt, err := s.buildPrompt(r.Context(), req)
	if err != nil {
		s.log.Error("chat template render failed", "err", err)
		s.writeError(w, http.StatusBadGateway, "chat_template_error", err.Error(), "")
		return
	}
	greq := engine.GenerateRequest{
		Model:            req.Model,
		Prompt:           prompt,
		MaxTokens:        req.MaxTokens,
		Temperature:      req.Temperature,
		TopP:             req.TopP,
		Stop:             req.Stop,
		Seed:             req.Seed,
		TopK:             req.TopK,
		PresencePenalty:  req.PresencePenalty,
		FrequencyPenalty: req.FrequencyPenalty,
	}

	s.diag.RecordEngineCall()
	ch, err := s.eng.Generate(r.Context(), greq)
	if err != nil {
		s.engineError(w, err)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.WriteHeader(http.StatusOK)

	id := newID("chatcmpl-")
	created := time.Now().Unix()
	writeChunk := func(content string, finish *string) {
		chunk := map[string]any{
			"id":      id,
			"object":  "chat.completion.chunk",
			"created": created,
			"model":   greq.Model,
			"choices": []map[string]any{{
				"index":         0,
				"delta":         map[string]any{"content": content},
				"finish_reason": finish,
			}},
		}
		b, _ := json.Marshal(chunk)
		_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
		flusher.Flush()
	}
	sawDone := false
	for ev := range ch {
		if ev.Err != nil {
			// Terminal error event (TODO T-9.12): the 200 and any
			// chunks are already gone, so the named failure rides
			// the stream itself as an error frame and the stream
			// ends without [DONE]. A client reading only tokens
			// sees the failure by name, not a truncated answer.
			_, code := engineErrorStatus(ev.Err)
			s.diag.RecordEngineError()
			b, _ := json.Marshal(errorBody{Error: apiError{Code: code, Message: ev.Err.Error()}})
			_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
			return
		}
		if ev.Done {
			sawDone = true
			fr := ev.FinishReason
			if fr == "" {
				fr = "stop"
			}
			writeChunk(ev.Text, &fr)
		} else {
			writeChunk(ev.Text, nil)
		}
	}
	// The channel closed. [DONE] is written only when the engine
	// actually finished: a channel that closes with neither a done
	// nor an error event is the client contract violation the
	// non-streaming path names as an engine death, and it is named
	// here too, never dressed as a clean end.
	switch {
	case sawDone:
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		flusher.Flush()
	case errors.Is(r.Context().Err(), context.DeadlineExceeded):
		s.writeStreamError(w, flusher, engine.ErrGenerationFailed,
			fmt.Sprintf("generation exceeded the configured deadline of %s", s.cfg.GenerationTimeout))
	case r.Context().Err() != nil:
		// The client went away mid-stream; nothing honest to send.
		s.diag.RecordEngineError()
	default:
		s.writeStreamError(w, flusher, engine.ErrEngineDied,
			"generation stream ended without a terminal event")
	}
}

// writeStreamError sends one named terminal error frame on an open
// event stream and flushes it.
func (s *Server) writeStreamError(w http.ResponseWriter, flusher http.Flusher, err error, message string) {
	_, code := engineErrorStatus(err)
	s.diag.RecordEngineError()
	b, _ := json.Marshal(errorBody{Error: apiError{Code: code, Message: message}})
	_, _ = fmt.Fprintf(w, "data: %s\n\n", b)
	flusher.Flush()
}

type fieldError struct{ text, param string }

func validateChat(req *chatRequest) *fieldError {
	if req.Model == "" {
		return &fieldError{"model is required", "model"}
	}
	if len(req.Messages) == 0 {
		return &fieldError{"messages must not be empty", "messages"}
	}
	for i, m := range req.Messages {
		if m.Role == "" {
			return &fieldError{fmt.Sprintf("messages[%d].role is required", i), "messages"}
		}
		// An assistant turn that only calls tools carries no
		// content text; every other message must carry some.
		if m.Content == "" && len(m.ToolCalls) == 0 {
			return &fieldError{fmt.Sprintf("messages[%d].content is required", i), "messages"}
		}
	}
	if req.MaxTokens < 0 {
		return &fieldError{"max_tokens must be >= 0", "max_tokens"}
	}
	if req.Temperature != nil && (*req.Temperature < 0 || *req.Temperature > 2) {
		return &fieldError{"temperature must be between 0 and 2", "temperature"}
	}
	if req.TopP != nil && (*req.TopP < 0 || *req.TopP > 1) {
		return &fieldError{"top_p must be between 0 and 1", "top_p"}
	}
	if req.TopK != nil && *req.TopK < 0 {
		return &fieldError{"top_k must be >= 0", "top_k"}
	}
	if req.PresencePenalty != nil && (*req.PresencePenalty < -2 || *req.PresencePenalty > 2) {
		return &fieldError{"presence_penalty must be between -2 and 2", "presence_penalty"}
	}
	if req.FrequencyPenalty != nil && (*req.FrequencyPenalty < -2 || *req.FrequencyPenalty > 2) {
		return &fieldError{"frequency_penalty must be between -2 and 2", "frequency_penalty"}
	}
	return nil
}

// chatTemplater is the optional engine-client capability the
// template resolution probes for (the socket client and the
// supervisor both offer it).
type chatTemplater interface {
	ChatTemplate(context.Context) (engine.ChatTemplate, error)
}

// resolveTemplate returns the chat template to render with, or
// (nil, nil) when the model definitively has none (the flattening
// fallback). A transient fetch failure is neither: it returns an
// error, because flattening on a hiccup would silently build the
// wrong prompt — the two nil outcomes used to be indistinguishable
// and a fetch error took the flattening path with no signal.
//
// The outcome is cached once definitive: a configured template
// wins outright; the engine's own template is fetched once; the
// engine's named ErrNoChatTemplate settles it as none. Fetch
// errors are logged and NOT cached, so a later request retries.
// tplMu guards the cached outcome only and is never held across
// the fetch: one slow fetch must not serialize every chat request
// behind it. Concurrent requests may fetch twice; both cache the
// same outcome (first writer wins in cacheTemplateOutcome).
func (s *Server) resolveTemplate(ctx context.Context) (*engine.ChatTemplate, error) {
	s.tplMu.Lock()
	done, tpl := s.tplDone, s.tpl
	s.tplMu.Unlock()
	if done {
		return tpl, nil
	}
	if s.cfg.ChatTemplate != "" {
		return s.cacheTemplateOutcome(&engine.ChatTemplate{
			Template: s.cfg.ChatTemplate,
			BOSToken: s.cfg.ChatBOSToken,
			EOSToken: s.cfg.ChatEOSToken,
		}, "config"), nil
	}
	ct, ok := s.eng.(chatTemplater)
	if !ok {
		return s.cacheTemplateOutcome(nil, "none"), nil
	}
	fetchCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	fetched, err := ct.ChatTemplate(fetchCtx)
	switch {
	case err == nil:
		return s.cacheTemplateOutcome(&fetched, "engine"), nil
	case errors.Is(err, engine.ErrNoChatTemplate):
		return s.cacheTemplateOutcome(nil, "none"), nil
	default:
		s.log.Warn("chat template fetch failed; will retry on the next request", "err", err)
		return nil, fmt.Errorf("chat template fetch failed: %w", err)
	}
}

// cacheTemplateOutcome records a definitive template outcome
// (first writer wins, so concurrent fetches agree) and returns
// the recorded template.
func (s *Server) cacheTemplateOutcome(tpl *engine.ChatTemplate, source string) *engine.ChatTemplate {
	s.tplMu.Lock()
	defer s.tplMu.Unlock()
	if !s.tplDone {
		s.tpl, s.tplSource, s.tplDone = tpl, source, true
	}
	return s.tpl
}

// templateSource reports how the prompt is being built, for /debug:
// "config", "engine", "none (role flattening)", or "unresolved".
func (s *Server) templateSource() string {
	s.tplMu.Lock()
	defer s.tplMu.Unlock()
	if s.tplSource == "none" {
		return "none (role flattening)"
	}
	if s.tplSource == "" {
		return "unresolved"
	}
	return s.tplSource
}

// buildPrompt produces the engine prompt for one chat request: the
// model's own chat template rendered over the messages when the
// model carries one (TODO T-9.16), role flattening when it carries
// none. A render failure — and a template fetch failure — is an
// error, not a fallback.
func (s *Server) buildPrompt(ctx context.Context, req *chatRequest) (string, error) {
	tpl, err := s.resolveTemplate(ctx)
	if err != nil {
		return "", err
	}
	if tpl == nil {
		return flattenMessages(req.Messages), nil
	}
	converted := make([]chattemplate.Message, len(req.Messages))
	for i, m := range req.Messages {
		converted[i] = convertMessage(m)
	}
	tools := make([]chattemplate.Tool, len(req.Tools))
	for i, t := range req.Tools {
		tools[i] = chattemplate.Tool{
			Type: t.Type,
			Function: chattemplate.ToolFunction{
				Name:        t.Function.Name,
				Description: t.Function.Description,
				Parameters:  t.Function.Parameters,
			},
		}
	}
	parsed, err := s.parsedTemplate(tpl.Template)
	if err != nil {
		return "", err
	}
	return parsed.Render(converted, chattemplate.Params{
		BOSToken:            tpl.BOSToken,
		EOSToken:            tpl.EOSToken,
		AddGenerationPrompt: true,
		Tools:               tools,
	})
}

// parsedTemplate returns the parsed form of template text, cached
// by the text's hash: the parse half of a render is paid once per
// distinct template text, not once per request. Parse failures
// are not cached, so a fixed template is retried on the next
// request, matching resolveTemplate's outcome discipline.
func (s *Server) parsedTemplate(text string) (chattemplate.Template, error) {
	sum := sha256.Sum256([]byte(text))
	key := hex.EncodeToString(sum[:])
	s.parsedMu.Lock()
	parsed, ok := s.parsed[key]
	s.parsedMu.Unlock()
	if ok {
		return parsed, nil
	}
	parsed, err := s.parseFn(text)
	if err != nil {
		return chattemplate.Template{}, err
	}
	s.parsedMu.Lock()
	s.parsed[key] = parsed
	s.parsedMu.Unlock()
	return parsed, nil
}

// convertMessage maps one wire message to the template's message
// shape, carrying the tool fields the template reads.
func convertMessage(m chatMessage) chattemplate.Message {
	out := chattemplate.Message{
		Role:             m.Role,
		Content:          m.Content,
		Name:             m.Name,
		ToolCallID:       m.ToolCallID,
		ReasoningContent: m.ReasoningContent,
		Recipient:        m.Recipient,
		EndTurn:          m.EndTurn,
	}
	for _, tc := range m.ToolCalls {
		out.ToolCalls = append(out.ToolCalls, chattemplate.ToolCall{
			ID:   tc.ID,
			Type: tc.Type,
			Function: chattemplate.FunctionCall{
				Name:      tc.Function.Name,
				Arguments: tc.Function.Arguments,
			},
		})
	}
	return out
}

func flattenMessages(msgs []chatMessage) string {
	var sb strings.Builder
	for _, m := range msgs {
		sb.WriteString(m.Role)
		sb.WriteString(": ")
		sb.WriteString(m.Content)
		sb.WriteString("\n")
	}
	sb.WriteString("assistant:")
	return sb.String()
}

// chatCacheable reports whether a chat request may use the
// response cache at all. An unseeded temperature > 0 request asks
// the sampler for variation; caching it would replay the first
// caller's sample byte-identical to every later identical caller
// for the TTL, freezing the variation the temperature was set to
// obtain. Seeded requests are deterministic (same seed, same
// sample) and temperature 0 is greedy, so both keep the cache.
// Uncacheable requests skip the read AND the write and answer
// X-Torch-Cache: skip.
func chatCacheable(req *chatRequest) bool {
	return req.Seed != nil || req.Temperature == nil || *req.Temperature <= 0
}

func chatCacheKey(req *chatRequest) string {
	// Pointer fields marshal distinctly from absent ones, so temperature
	// 0 and no temperature do not collide. Every field of the request
	// is in the hash; that distinctness is pinned field by field in
	// cachekey_internal_test.go and over HTTP in server_cache_test.go,
	// because a key that silently stops covering a field serves one
	// caller's completion to every other caller of the model.
	b, _ := json.Marshal(req)
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}

type embedRequestBody struct {
	Model string          `json:"model"`
	Input json.RawMessage `json:"input"`
}

func (s *Server) handleEmbeddings(w http.ResponseWriter, r *http.Request) {
	s.diag.RecordRequest("POST /v1/embeddings")
	var body embedRequestBody
	if err := s.decodeBody(w, r, &body); err != nil {
		s.invalidRequest(w, err.Error(), "")
		return
	}
	if body.Model == "" {
		s.invalidRequest(w, "model is required", "model")
		return
	}
	inputs, err := parseEmbedInput(body.Input)
	if err != nil {
		s.invalidRequest(w, err.Error(), "input")
		return
	}

	release, ok := s.acquire(w, r)
	if !ok {
		return
	}
	defer release()

	s.diag.RecordEngineCall()
	resp, err := s.eng.Embed(r.Context(), engine.EmbedRequest{Model: body.Model, Input: inputs})
	if err != nil {
		s.engineError(w, err)
		return
	}
	if len(resp.Vectors) != len(inputs) {
		s.engineError(w, fmt.Errorf("%w: engine returned %d vectors for %d inputs",
			engine.ErrBadRequest, len(resp.Vectors), len(inputs)))
		return
	}
	// The vectors are served verbatim, so they are validated
	// before they can reach a client (critic cycle 1, L129):
	// every vector must share the first vector's dimension, and
	// every component must be finite. A ragged set or a NaN/Inf
	// component is a corrupt engine answer, refused by name
	// instead of serialized into a response no client can use.
	if len(resp.Vectors) > 0 {
		dim := len(resp.Vectors[0])
		for i, v := range resp.Vectors {
			if len(v) != dim {
				s.engineError(w, fmt.Errorf("%w: engine returned vector %d with dimension %d, want %d",
					engine.ErrBadRequest, i, len(v), dim))
				return
			}
			for j, c := range v {
				if math.IsNaN(float64(c)) || math.IsInf(float64(c), 0) {
					s.engineError(w, fmt.Errorf("%w: engine returned a non-finite component at vector %d, component %d",
						engine.ErrBadRequest, i, j))
					return
				}
			}
		}
	}
	data := make([]map[string]any, 0, len(resp.Vectors))
	for i, v := range resp.Vectors {
		data = append(data, map[string]any{"object": "embedding", "index": i, "embedding": v})
	}
	writeJSON(w, http.StatusOK, map[string]any{"object": "list", "model": body.Model, "data": data})
}

func parseEmbedInput(raw json.RawMessage) ([]string, error) {
	if len(raw) == 0 {
		return nil, errors.New("input is required")
	}
	var single string
	if err := json.Unmarshal(raw, &single); err == nil {
		if single == "" {
			return nil, errors.New("input must not be empty")
		}
		return []string{single}, nil
	}
	var many []string
	if err := json.Unmarshal(raw, &many); err != nil {
		return nil, errors.New("input must be a string or an array of strings")
	}
	if len(many) == 0 {
		return nil, errors.New("input must not be empty")
	}
	for _, s := range many {
		if s == "" {
			return nil, errors.New("input entries must not be empty")
		}
	}
	return many, nil
}

func (s *Server) handleDebug(w http.ResponseWriter, r *http.Request) {
	s.diag.RecordRequest("GET /debug")
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	h, herr := s.eng.Health(ctx)
	if herr != nil {
		h = engine.HealthStatus{OK: false, Detail: herr.Error()}
	}
	out := map[string]any{
		"diag":          s.diag.Snapshot(),
		"scheduler":     s.sched.Stats(),
		"cache":         s.cache.Stats(),
		"engine":        map[string]any{"ok": h.OK, "detail": h.Detail},
		"models":        s.cfg.Models,
		"chat_template": s.templateSource(),
	}
	// When the wired engine client can report on itself (the socket
	// client can), its self-report rides along: loaded model,
	// coverage result, serving counters.
	if d, ok := s.eng.(interface {
		DebugInfo(context.Context) (map[string]any, error)
	}); ok {
		if info, err := d.DebugInfo(ctx); err == nil {
			out["engine_debug"] = info
		} else {
			out["engine_debug"] = map[string]any{"error": err.Error()}
		}
	}
	writeJSON(w, http.StatusOK, out)
}
