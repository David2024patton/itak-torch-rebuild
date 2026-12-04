package server

import (
	"context"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/chattemplate"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

// g045Engine is a blocking fake at the engine seam: Generate parks
// on the release channel so a test can hold a scheduler slot open.
type g045Engine struct {
	calls   atomic.Int64
	started chan struct{}
	release chan struct{}
}

func newG045Engine() *g045Engine {
	return &g045Engine{started: make(chan struct{}, 16), release: make(chan struct{})}
}

func (f *g045Engine) Generate(_ context.Context, _ engine.GenerateRequest) (<-chan engine.TokenEvent, error) {
	f.calls.Add(1)
	f.started <- struct{}{}
	<-f.release
	ch := make(chan engine.TokenEvent, 1)
	ch <- engine.TokenEvent{Text: "ok", Done: true, FinishReason: "stop"}
	close(ch)
	return ch, nil
}

func (f *g045Engine) Embed(_ context.Context, req engine.EmbedRequest) (engine.EmbedResponse, error) {
	vecs := make([][]float32, len(req.Input))
	for i := range vecs {
		vecs[i] = []float32{0.1}
	}
	return engine.EmbedResponse{Model: req.Model, Vectors: vecs}, nil
}

func (f *g045Engine) Health(context.Context) (engine.HealthStatus, error) {
	return engine.HealthStatus{OK: true, Detail: "fake"}, nil
}

const g045Template = `{% for message in messages %}{{ message.role }}: {{ message.content }}
{% endfor %}`

func newG045Server(t *testing.T, eng engine.Client, parses *atomic.Int64, extra func(*Config)) (*Server, *httptest.Server) {
	t.Helper()
	cfg := Config{
		Engine:       eng,
		APIKey:       "test-key",
		Models:       []string{"glimmer"},
		CacheTTL:     time.Minute,
		ChatTemplate: g045Template,
	}
	if extra != nil {
		extra(&cfg)
	}
	s := New(cfg)
	s.parseFn = func(text string) (chattemplate.Template, error) {
		parses.Add(1)
		return chattemplate.Parse(text)
	}
	ts := httptest.NewServer(s.Handler())
	t.Cleanup(func() {
		ts.Close()
		s.Close()
	})
	return s, ts
}

func g045Post(t *testing.T, ts *httptest.Server, body string) (int, http.Header) {
	t.Helper()
	req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(body))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer test-key")
	resp, err := ts.Client().Do(req)
	if err != nil {
		t.Fatalf("Do: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()
	_, _ = io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header
}

const g045Body = `{"model":"glimmer","messages":[{"role":"user","content":"hi"}]}`

// TestChatCacheHitPerformsZeroTemplateParses is the G045 proof for
// the cache-first ordering and the parsed-template cache: the
// first request parses once; the identical second request is a
// cache hit and performs zero further parses (and zero engine
// calls).
func TestChatCacheHitPerformsZeroTemplateParses(t *testing.T) {
	eng := newG045Engine()
	close(eng.release) // never block
	var parses atomic.Int64
	_, ts := newG045Server(t, eng, &parses, nil)

	code, hdr := g045Post(t, ts, g045Body)
	if code != http.StatusOK || hdr.Get("X-Torch-Cache") != "miss" {
		t.Fatalf("first: status = %d, cache = %q; want 200 miss", code, hdr.Get("X-Torch-Cache"))
	}
	if got := parses.Load(); got != 1 {
		t.Fatalf("after first request: parses = %d, want 1", got)
	}
	code, hdr = g045Post(t, ts, g045Body)
	if code != http.StatusOK || hdr.Get("X-Torch-Cache") != "hit" {
		t.Fatalf("second: status = %d, cache = %q; want 200 hit", code, hdr.Get("X-Torch-Cache"))
	}
	if got := parses.Load(); got != 1 {
		t.Fatalf("cache hit re-parsed the template: parses = %d, want 1", got)
	}
	if got := eng.calls.Load(); got != 1 {
		t.Fatalf("cache hit called the engine: calls = %d, want 1", got)
	}
}

// TestChatBusyRefusalHappensBeforeRender is the G045 proof for
// the acquire-before-build ordering: with the single scheduler
// slot held and the wait queue full, a third request is refused
// engine_busy having performed no template parse at all.
func TestChatBusyRefusalHappensBeforeRender(t *testing.T) {
	eng := newG045Engine()
	var parses atomic.Int64
	s, ts := newG045Server(t, eng, &parses, func(cfg *Config) {
		cfg.MaxConcurrent = 1
		cfg.MaxWaitersPerLane = 1
	})

	done := make(chan int, 2)
	go func() { code, _ := g045Post(t, ts, g045Body); done <- code }()
	<-eng.started // first request holds the slot, parked in Generate

	go func() { code, _ := g045Post(t, ts, g045Body); done <- code }()
	deadline := time.Now().Add(5 * time.Second)
	for s.sched.Stats().NormalQueued != 1 {
		if time.Now().After(deadline) {
			t.Fatal("second request never queued")
		}
		time.Sleep(5 * time.Millisecond)
	}

	code, _ := g045Post(t, ts, g045Body)
	if code != http.StatusServiceUnavailable {
		t.Fatalf("third request: status = %d, want 503 engine_busy", code)
	}
	if got := parses.Load(); got != 1 {
		t.Fatalf("refused request rendered: parses = %d, want 1 (only the slot holder)", got)
	}
	close(eng.release)
	for i := 0; i < 2; i++ {
		if code := <-done; code != http.StatusOK {
			t.Fatalf("queued request: status = %d, want 200", code)
		}
	}
}

// BenchmarkChatCacheHit measures the served cost of a cache hit
// after the G045 reorder: no template parse, no render, no engine
// call. Before the fix the same request paid one parse plus one
// full render before the cache was consulted.
func BenchmarkChatCacheHit(b *testing.B) {
	eng := newG045Engine()
	close(eng.release)
	cfg := Config{
		Engine:       eng,
		APIKey:       "test-key",
		Models:       []string{"glimmer"},
		CacheTTL:     time.Minute,
		ChatTemplate: g045Template,
	}
	s := New(cfg)
	ts := httptest.NewServer(s.Handler())
	defer func() {
		ts.Close()
		s.Close()
	}()
	post := func(wantCache string) {
		req, err := http.NewRequest(http.MethodPost, ts.URL+"/v1/chat/completions", strings.NewReader(g045Body))
		if err != nil {
			b.Fatal(err)
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Authorization", "Bearer test-key")
		resp, err := ts.Client().Do(req)
		if err != nil {
			b.Fatal(err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
		if got := resp.Header.Get("X-Torch-Cache"); got != wantCache {
			b.Fatalf("cache header = %q, want %s", got, wantCache)
		}
	}
	post("miss") // prime the cache (the one miss)
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		post("hit")
	}
}
