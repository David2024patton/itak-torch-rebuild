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
//   - Every serving limit threaded from torchd's flags is operator
//     config; the chattemplate render budgets and the engine frame
//     cap are compiled-in safety limits, named in their packages,
//     and are not operator-tunable.
//   - /debug (behind auth) serves the diag registry plus scheduler and
//     cache stats, so the running system can explain itself.
package server

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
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
