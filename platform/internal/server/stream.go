package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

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
