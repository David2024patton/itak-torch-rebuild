package server

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/chattemplate"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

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
