package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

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
