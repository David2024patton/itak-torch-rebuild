package server

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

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
