package main

import (
	"io"
	"log/slog"
	"strings"
	"testing"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
)

func TestAPIKeyProblem(t *testing.T) {
	// No key and no opt-out: refuse.
	t.Setenv("TORCH_ALLOW_NO_AUTH", "")
	if got := apiKeyProblem(""); !strings.Contains(got, "not set") {
		t.Fatalf("empty key problem = %q, want the not-set refusal", got)
	}
	// No key with the deliberate opt-out: allowed.
	t.Setenv("TORCH_ALLOW_NO_AUTH", "1")
	if got := apiKeyProblem(""); got != "" {
		t.Fatalf("empty key with opt-out problem = %q, want none", got)
	}
	// A short key: refused by name, with the floor stated.
	if got := apiKeyProblem("short"); !strings.Contains(got, "too short") || !strings.Contains(got, "16") {
		t.Fatalf("short key problem = %q, want the named too-short refusal", got)
	}
	// A long key: allowed.
	if got := apiKeyProblem("0123456789abcdef"); got != "" {
		t.Fatalf("16-char key problem = %q, want none", got)
	}
}

// TestSuperviseEngineRequiresExplicitSocket is the G287 proof:
// supervised mode with an empty socket path is a named refusal
// (engine.Unavailable, no process started, no effective socket),
// never the old predictable /tmp/itak-engine.sock default.
func TestSuperviseEngineRequiresExplicitSocket(t *testing.T) {
	log := slog.New(slog.NewTextHandler(io.Discard, nil))
	client, closer, socket := superviseEngine("/nonexistent/itak-engine", "model.gguf", "", "",
		5, time.Minute, 1, 8, log)
	if socket != "" {
		t.Fatalf("effective socket = %q, want empty (no /tmp default)", socket)
	}
	if closer != nil {
		t.Fatal("closer is non-nil: a supervisor was started for a refused configuration")
	}
	if _, ok := client.(engine.Unavailable); !ok {
		t.Fatalf("client = %T, want engine.Unavailable", client)
	}
}
