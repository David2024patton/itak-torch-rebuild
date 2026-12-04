package server

import (
	"context"
	"net/http"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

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
