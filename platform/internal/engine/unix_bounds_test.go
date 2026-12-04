package engine_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"net"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

// scriptedEngine serves the socket protocol on a short path with a
// per-op behavior scripted by mode:
//
//	"huge"     ping and generate answer with a frame past the
//	           protocol cap (generate sends one good token first)
//	"slowping" ping sleeps past the client's exchange deadline
//
// hello always acks correctly, so the connections establish; the
// defect under test is what happens after.
func scriptedEngine(t *testing.T, mode string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "e.sock")
	ln, err := net.Listen("unix", path)
	if err != nil {
		t.Fatalf("listen: %v", err)
	}
	// The real engine pins its socket to 0600 after binding, and
	// the platform refuses to dial anything looser; model that.
	if err := os.Chmod(path, 0o600); err != nil {
		t.Fatalf("chmod socket: %v", err)
	}
	t.Cleanup(func() { _ = ln.Close() })
	go func() {
		for {
			conn, err := ln.Accept()
			if err != nil {
				return
			}
			go serveScripted(conn, mode)
		}
	}()
	return path
}

func serveScripted(conn net.Conn, mode string) {
	defer func() { _ = conn.Close() }()
	r := bufio.NewReader(conn)
	write := func(m map[string]any) bool {
		out, _ := json.Marshal(m)
		_, err := conn.Write(append(out, '\n'))
		return err == nil
	}
	for {
		line, err := r.ReadBytes('\n')
		if err != nil {
			return
		}
		var f struct {
			Op string `json:"op"`
		}
		if json.Unmarshal(line, &f) != nil {
			return
		}
		switch f.Op {
		case "hello":
			if !write(map[string]any{"op": "hello_ack", "proto": 1}) {
				return
			}
		case "ping":
			switch mode {
			case "huge":
				if _, err := conn.Write([]byte(strings.Repeat("x", (4<<20)+1024) + "\n")); err != nil {
					return
				}
			case "slowping":
				time.Sleep(3 * time.Second)
				if !write(map[string]any{"op": "pong"}) {
					return
				}
			default:
				if !write(map[string]any{"op": "pong"}) {
					return
				}
			}
		case "debug":
			switch mode {
			case "huge":
				if _, err := conn.Write([]byte(strings.Repeat("x", (4<<20)+1024) + "\n")); err != nil {
					return
				}
			case "slowping":
				time.Sleep(3 * time.Second)
				if !write(map[string]any{"op": "debug_info", "model": "fake-1b"}) {
					return
				}
			default:
				if !write(map[string]any{"op": "debug_info", "model": "fake-1b"}) {
					return
				}
			}
		case "generate":
			if mode == "endless" {
				// 1 MiB token frames forever, never Done: each
				// frame is legal, the aggregate is not.
				for i := 0; i < 64; i++ {
					if !write(map[string]any{"op": "token", "text": strings.Repeat("z", 1<<20), "token_id": 1}) {
						return
					}
				}
				return
			}
			if !write(map[string]any{"op": "token", "text": " Paris", "token_id": 13796}) {
				return
			}
			if mode == "huge" {
				if _, err := conn.Write([]byte(strings.Repeat("y", (4<<20)+1024) + "\n")); err != nil {
					return
				}
			}
			return
		default:
			if !write(map[string]any{"op": "error", "code": "unknown_op", "message": "unknown op"}) {
				return
			}
		}
	}
}

func dialScripted(t *testing.T, mode string) *engine.UnixClient {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	c, err := engine.DialUnix(ctx, scriptedEngine(t, mode))
	if err != nil {
		t.Fatalf("DialUnix(%s): %v", mode, err)
	}
	t.Cleanup(func() { _ = c.Close() })
	return c
}

// TestOversizedReplyFrameRefusedByName is the Wave 1 client bound:
// a peer streaming past the 4 MiB frame cap is refused with
// ErrFrameTooLarge, not buffered into memory. The oversized frame's
// unread tail stays in the stream, so the exchange also retires
// the connection (the stale-frame rule): Health afterwards reports
// the client closed rather than consuming the tail as a reply.
func TestOversizedReplyFrameRefusedByName(t *testing.T) {
	c := dialScripted(t, "huge")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	_, err := c.DebugInfo(ctx)
	if !errors.Is(err, engine.ErrFrameTooLarge) {
		t.Fatalf("DebugInfo err = %v, want ErrFrameTooLarge", err)
	}
	if errors.Is(err, engine.ErrHandshake) {
		t.Fatalf("DebugInfo err = %v, must not be mislabeled a handshake failure", err)
	}
	h, herr := c.Health(ctx)
	if herr != nil || h.OK || h.Detail != "client closed" {
		t.Fatalf("Health = %+v, %v; want not-OK, client closed (the oversized frame's tail must never be consumed)", h, herr)
	}
}

// TestOversizedGenerateFrameRefusedByName covers the streaming read
// path: one good token, then a frame past the cap, and the terminal
// event carries ErrFrameTooLarge by name.
func TestOversizedGenerateFrameRefusedByName(t *testing.T) {
	c := dialScripted(t, "huge")
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ch, err := c.Generate(ctx, engine.GenerateRequest{Model: "fake-1b", Prompt: "hi"})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	var events []engine.TokenEvent
	for ev := range ch {
		events = append(events, ev)
	}
	if len(events) != 2 {
		t.Fatalf("events = %+v, want token + terminal error", events)
	}
	if !errors.Is(events[1].Err, engine.ErrFrameTooLarge) {
		t.Fatalf("terminal err = %v, want ErrFrameTooLarge", events[1].Err)
	}
}

// TestUnixGenerateAggregateOutputRefusedByName is the G198 proof:
// a peer streaming an endless run of individually legal token
// frames is stopped by the aggregate cap; the terminal event wraps
// ErrGenerationFailed and names the cap.
func TestUnixGenerateAggregateOutputRefusedByName(t *testing.T) {
	c := dialScripted(t, "endless")
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	ch, err := c.Generate(ctx, engine.GenerateRequest{Model: "fake-1b", Prompt: "hi"})
	if err != nil {
		t.Fatalf("Generate: %v", err)
	}
	var events []engine.TokenEvent
	for ev := range ch {
		events = append(events, ev)
	}
	if len(events) < 2 {
		t.Fatalf("events = %d, want streamed tokens plus the terminal refusal", len(events))
	}
	last := events[len(events)-1]
	if !errors.Is(last.Err, engine.ErrGenerationFailed) {
		t.Fatalf("terminal err = %v, want ErrGenerationFailed", last.Err)
	}
	if !strings.Contains(last.Err.Error(), "16777216") {
		t.Fatalf("terminal err = %v, want it to name the 16 MiB cap", last.Err)
	}
	for _, ev := range events[:len(events)-1] {
		if ev.Err != nil || ev.Done {
			t.Fatalf("mid-stream event = %+v, want plain tokens before the refusal", ev)
		}
	}
}

// TestUnixGenerateWatchersRetireWithTheStream is the G206 proof:
// 100 generations on a never-cancelled context leave no parked
// watcher goroutines behind. Before the fix each generation's
// context watcher exited only on cancellation, so the count would
// sit ~100 over baseline forever.
func TestUnixGenerateWatchersRetireWithTheStream(t *testing.T) {
	c := dial(t, fakeEngine(t, 1, "hello_ack"))
	ctx := context.Background() // never cancelled, on purpose
	gen := func() {
		ch, err := c.Generate(ctx, engine.GenerateRequest{Model: "fake-1b", Prompt: "hi"})
		if err != nil {
			t.Fatalf("Generate: %v", err)
		}
		for range ch {
		}
	}
	gen() // warm up: lazy runtime goroutines settle before baseline
	runtime.GC()
	baseline := runtime.NumGoroutine()
	for i := 0; i < 100; i++ {
		gen()
	}
	deadline := time.Now().Add(10 * time.Second)
	for {
		runtime.GC()
		if n := runtime.NumGoroutine(); n <= baseline+5 {
			return
		} else if time.Now().After(deadline) {
			t.Fatalf("goroutines = %d after 100 generations, baseline %d: watchers leaked", n, baseline)
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// TestSlowEngineReportsTimeoutNotHandshake is the honesty fix: the
// control connection's exchange deadline expiring on a slow but
// healthy engine is ErrTimeout. It must not wear ErrHandshake,
// which names a different fault.
func TestSlowEngineReportsTimeoutNotHandshake(t *testing.T) {
	c := dialScripted(t, "slowping")
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	_, err := c.DebugInfo(ctx)
	if !errors.Is(err, engine.ErrTimeout) {
		t.Fatalf("DebugInfo err = %v, want ErrTimeout", err)
	}
	if errors.Is(err, engine.ErrHandshake) {
		t.Fatalf("DebugInfo err = %v, must not be mislabeled a handshake failure", err)
	}
}
