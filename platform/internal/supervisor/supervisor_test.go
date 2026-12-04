package supervisor_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/engine"
	"github.com/David2024patton/itak-torch-rebuild/platform/internal/supervisor"
)

// The fake engine is this test binary re-executed with an env flag:
// the classic os/exec helper-process pattern. It speaks just enough
// of the socket protocol to serve generations, and a generate whose
// prompt contains "die" kills the process mid-stream after one
// token, which is the T-9.11 fault: engine death during generation.
// The role and socket arrive as ITAK_ENGINE_* variables, which are
// exactly what the supervisor's child-environment allowlist passes.
func TestHelperProcess(_ *testing.T) {
	if os.Getenv("ITAK_ENGINE_FAKE") != "1" {
		return
	}
	runFakeEngine(os.Getenv("ITAK_ENGINE_FAKESOCKET"))
	os.Exit(0)
}

func runFakeEngine(socketPath string) {
	// Wave 1 probes, scripted by the environment: report which
	// variables survived the supervisor's allowlist, and burst a
	// single stderr line past the old 64 KiB scanner default
	// followed by a marker line.
	if reportDir := os.Getenv("ITAK_ENGINE_ENVREPORT"); reportDir != "" {
		_, keyPresent := os.LookupEnv("TORCH_API_KEY")
		_, markPresent := os.LookupEnv("ITAK_ENGINE_TESTMARK")
		_, pathPresent := os.LookupEnv("PATH")
		content := "TORCH_API_KEY=" + presentWord(keyPresent) +
			"\nITAK_ENGINE_TESTMARK=" + presentWord(markPresent) +
			"\nPATH=" + presentWord(pathPresent) + "\n"
		// The environment names only the directory (the test's own
		// TempDir); the file name is fixed here, so this process can
		// only ever write the one report file inside it.
		_ = os.WriteFile(filepath.Join(reportDir, "env-report.txt"), []byte(content), 0o600) //nolint:gosec // test-only: directory is the parent test's own TempDir, file name fixed above
	}
	if os.Getenv("ITAK_ENGINE_STDERRBURST") == "1" {
		fmt.Fprintf(os.Stderr, "%s\n", strings.Repeat("x", 200_000))
		fmt.Fprintln(os.Stderr, "stderr-after-big-line")
	}
	// L12 staging: when the file named by ITAK_ENGINE_SLOWFILE
	// exists, this incarnation announces itself (pid in the
	// ".started" sibling file) and then hangs before listening,
	// so a test can catch the supervisor mid-restart-launch: the
	// process exists but the socket never serves.
	if slow := os.Getenv("ITAK_ENGINE_SLOWFILE"); slow != "" {
		if _, err := os.Stat(slow); err == nil {
			_ = os.WriteFile(slow+".started", []byte(fmt.Sprint(os.Getpid())), 0o600)
			time.Sleep(30 * time.Second)
		}
	}
	// Like the real engine: a restarted process removes the stale
	// socket file its previous incarnation left behind.
	_ = os.Remove(socketPath) //nolint:gosec // test-controlled socket path from the test's own env
	ln, err := net.Listen("unix", socketPath)
	if err != nil {
		os.Exit(2)
	}
	// Like the real engine: the socket is pinned to 0600 after
	// binding, and the platform refuses to dial anything looser.
	if err := os.Chmod(socketPath, 0o600); err != nil { //nolint:gosec // test-controlled socket path from the test's own env, same as the Remove above
		os.Exit(2)
	}
	for {
		conn, err := ln.Accept()
		if err != nil {
			return
		}
		go serveFakeConn(conn)
	}
}

func presentWord(present bool) string {
	if present {
		return "present"
	}
	return "absent"
}

func serveFakeConn(conn net.Conn) {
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
			Op     string `json:"op"`
			Prompt string `json:"prompt"`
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
			if !write(map[string]any{"op": "pong", "detail": "fake"}) {
				return
			}
		case "debug":
			if !write(map[string]any{"op": "debug_info", "model": "fake-1b"}) {
				return
			}
		case "generate":
			if strings.Contains(f.Prompt, "die") {
				_ = write(map[string]any{"op": "token", "text": " Paris", "token_id": 13796})
				// Death mid-generation, no terminal frame. The
				// deferred conn close not running is the point:
				// a dead process runs no defers.
				os.Exit(3) //nolint:gocritic // simulated process death
			}
			if !write(map[string]any{"op": "token", "text": " Paris", "token_id": 13796}) {
				return
			}
			if !write(map[string]any{"op": "token", "text": "", "token_id": 0, "done": true, "finish_reason": "stop"}) {
				return
			}
		default:
			if !write(map[string]any{"op": "error", "code": "unknown_op", "message": "unknown op"}) {
				return
			}
		}
	}
}

func startSupervisor(t *testing.T, maxRestarts int) *supervisor.Supervisor {
	t.Helper()
	return startSupervisorWithWindow(t, maxRestarts, time.Minute)
}

func startSupervisorWithWindow(t *testing.T, maxRestarts int, window time.Duration) *supervisor.Supervisor {
	t.Helper()
	socket := filepath.Join(t.TempDir(), "engine.sock")
	sup := supervisor.New(supervisor.Config{
		Command:     os.Args[0],
		Args:        []string{"-test.run=TestHelperProcess"},
		SocketPath:  socket,
		MaxRestarts: maxRestarts,
		Window:      window,
		MinBackoff:  20 * time.Millisecond,
		MaxBackoff:  100 * time.Millisecond,
		DialTimeout: 10 * time.Second,
	})
	// The child learns its socket and role from the environment,
	// under the ITAK_ENGINE_* names the allowlist passes.
	t.Setenv("ITAK_ENGINE_FAKE", "1")
	t.Setenv("ITAK_ENGINE_FAKESOCKET", socket)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := sup.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(sup.Stop)
	return sup
}

func generate(t *testing.T, sup *supervisor.Supervisor, prompt string) []engine.TokenEvent {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	ch, err := sup.Generate(ctx, engine.GenerateRequest{Model: "fake-1b", Prompt: prompt})
	if err != nil {
		t.Fatalf("Generate(%q): %v", prompt, err)
	}
	var events []engine.TokenEvent
	for ev := range ch {
		events = append(events, ev)
	}
	return events
}

func waitFor(t *testing.T, what string, cond func() bool) {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		if cond() {
			return
		}
		time.Sleep(25 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for %s", what)
}

func healthy(sup *supervisor.Supervisor) bool {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	h, err := sup.Health(ctx)
	return err == nil && h.OK
}

// The T-9.11 proof shape, against a real child process: a generation
// runs; the engine dies mid-generation and the in-flight request
// answers with the named ErrEngineDied terminal event; the next
// request is served by the restarted engine.
func TestSupervisorRestartsEngineAfterMidGenerationDeath(t *testing.T) {
	sup := startSupervisor(t, 3)

	events := generate(t, sup, "The capital of France is")
	if len(events) != 2 || !events[1].Done {
		t.Fatalf("first generation events = %+v, want token + done", events)
	}

	events = generate(t, sup, "die mid-stream")
	if len(events) != 2 {
		t.Fatalf("dying generation events = %+v, want token + terminal error", events)
	}
	if !errors.Is(events[1].Err, engine.ErrEngineDied) {
		t.Fatalf("dying generation terminal err = %v, want ErrEngineDied", events[1].Err)
	}

	waitFor(t, "engine restart", func() bool {
		return sup.State().Restarts == 1 && healthy(sup)
	})

	events = generate(t, sup, "The capital of France is")
	if len(events) != 2 || !events[1].Done {
		t.Fatalf("post-restart generation events = %+v, want token + done", events)
	}
	st := sup.State()
	if !st.Running || st.Restarts != 1 || st.Exhausted {
		t.Fatalf("state = %+v, want running with 1 restart, not exhausted", st)
	}
}

// A budget of one restart means the second death is final: the
// supervisor reports exhaustion and refuses by name instead of
// crash-looping the engine forever.
func TestSupervisorRestartBudgetExhaustion(t *testing.T) {
	sup := startSupervisor(t, 1)

	generate(t, sup, "die once")
	waitFor(t, "first restart", func() bool {
		return sup.State().Restarts == 1 && healthy(sup)
	})

	generate(t, sup, "die twice")
	waitFor(t, "budget exhaustion", func() bool {
		return sup.State().Exhausted
	})

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if _, err := sup.Generate(ctx, engine.GenerateRequest{Prompt: "hello"}); !errors.Is(err, engine.ErrUnavailable) {
		t.Fatalf("Generate after exhaustion err = %v, want ErrUnavailable", err)
	}
	h, err := sup.Health(ctx)
	if err != nil || h.OK || !strings.Contains(h.Detail, "restart budget exhausted") {
		t.Fatalf("Health after exhaustion = %+v, %v; want not-OK naming the budget", h, err)
	}
	// Exhaustion is temporary (G288) but window-bound: inside the
	// window (a minute here) it must NOT clear on its own.
	time.Sleep(250 * time.Millisecond)
	if !sup.State().Exhausted {
		t.Fatal("exhaustion cleared inside the budget window; the refill must wait for the oldest restart to age out")
	}
}

// TestSupervisorBudgetRefillsAfterWindow is the G288 proof: with
// a short window, an exhausted budget refills on its own once the
// oldest restart ages out, the monitor relaunches the engine,
// and State reports it running again, with no operator action.
// The window is 2 seconds: long enough that the second death is
// processed well inside it even on a loaded host, short enough
// to watch the refill happen.
func TestSupervisorBudgetRefillsAfterWindow(t *testing.T) {
	sup := startSupervisorWithWindow(t, 1, 2*time.Second)

	generate(t, sup, "die once")
	waitFor(t, "first restart", func() bool {
		return sup.State().Restarts == 1 && healthy(sup)
	})

	generate(t, sup, "die twice")
	// Sample tightly: exhaustion shows, then clears by itself.
	sawExhausted := false
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		st := sup.State()
		if st.Exhausted {
			sawExhausted = true
		}
		if sawExhausted && !st.Exhausted && st.Running && healthy(sup) {
			return
		}
		time.Sleep(5 * time.Millisecond)
	}
	t.Fatalf("budget never refilled: sawExhausted=%v, final state %+v", sawExhausted, sup.State())
}

// TestSupervisorStopDuringRestartLaunchLeavesNothing is the
// critic cycle 1 L12 proof: Stop lands while a restart launch is
// in flight (the child process exists but has not started
// serving, and the dial budget has ~10s to run). Stop must cancel
// the launch, wait the monitor out, and return with no running
// child and no monitor left to resurrect one.
func TestSupervisorStopDuringRestartLaunchLeavesNothing(t *testing.T) {
	dir := t.TempDir()
	slow := filepath.Join(dir, "slow")
	// Set before Start: the first incarnation runs fast because
	// the slow file does not exist yet; creating it arms the
	// restart to hang mid-launch.
	t.Setenv("ITAK_ENGINE_SLOWFILE", slow)
	sup := startSupervisor(t, 3)

	events := generate(t, sup, "The capital of France is")
	if len(events) != 2 || !events[1].Done {
		t.Fatalf("first generation events = %+v, want token + done", events)
	}
	if err := os.WriteFile(slow, []byte("arm"), 0o600); err != nil {
		t.Fatalf("arm slow restart: %v", err)
	}
	events = generate(t, sup, "die mid-stream")
	if len(events) != 2 || !errors.Is(events[1].Err, engine.ErrEngineDied) {
		t.Fatalf("dying generation events = %+v, want token + ErrEngineDied", events)
	}

	// The restart launch is in flight once the slow child has
	// announced itself; the supervisor is inside its dial wait.
	var childPID int
	waitFor(t, "restart child to start", func() bool {
		b, err := os.ReadFile(slow + ".started") //nolint:gosec // test's own TempDir marker file
		if err != nil {
			return false
		}
		_, err = fmt.Sscan(string(b), &childPID)
		return err == nil && childPID > 0
	})

	stopped := make(chan struct{})
	go func() {
		sup.Stop()
		close(stopped)
	}()
	select {
	case <-stopped:
	case <-time.After(5 * time.Second):
		t.Fatal("Stop did not return within 5s of landing during a restart launch; the launch was not cancelled")
	}

	// The in-flight child is dead, not merely unsupervised.
	proc, err := os.FindProcess(childPID)
	if err != nil {
		t.Fatalf("FindProcess(%d): %v", childPID, err)
	}
	if err := proc.Signal(syscall.Signal(0)); err == nil {
		t.Fatalf("restart child %d is still alive after Stop returned", childPID)
	}

	// And nothing resurrects: the monitor is gone, so no new
	// incarnation can appear behind Stop's back.
	if st := sup.State(); st.Running {
		t.Fatalf("state after Stop = %+v, want not running", st)
	}
	time.Sleep(500 * time.Millisecond)
	st := sup.State()
	if st.Running || st.Restarts != 1 {
		t.Fatalf("state after settle = %+v, want not running with exactly the one counted restart", st)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if _, err := sup.Generate(ctx, engine.GenerateRequest{Prompt: "hello"}); !errors.Is(err, engine.ErrUnavailable) {
		t.Fatalf("Generate after Stop err = %v, want ErrUnavailable", err)
	}
}

// TestSupervisorChildEnvIsAllowlisted is the Wave 1 environment fix:
// the engine child receives PATH and ITAK_ENGINE_* variables only.
// TORCH_API_KEY, set in the supervisor's own environment here, must
// not reach the child.
func TestSupervisorChildEnvIsAllowlisted(t *testing.T) {
	reportDir := t.TempDir()
	report := filepath.Join(reportDir, "env-report.txt")
	t.Setenv("TORCH_API_KEY", "must-not-reach-the-engine")
	t.Setenv("ITAK_ENGINE_TESTMARK", "1")
	t.Setenv("ITAK_ENGINE_ENVREPORT", reportDir)
	startSupervisor(t, 1)

	waitFor(t, "child env report", func() bool {
		_, err := os.Stat(report)
		return err == nil
	})
	data, err := os.ReadFile(report) //nolint:gosec // test-only: path is this test's own TempDir joined with the fixed report file name
	if err != nil {
		t.Fatalf("read env report: %v", err)
	}
	for _, want := range []string{"TORCH_API_KEY=absent", "ITAK_ENGINE_TESTMARK=present", "PATH=present"} {
		if !strings.Contains(string(data), want) {
			t.Fatalf("env report missing %q:\n%s", want, data)
		}
	}
}

// logCapture is a slog handler that records messages and the "line"
// attribute of forwarded engine output.
type logCapture struct {
	mu    sync.Mutex
	lines []string
}

func (c *logCapture) Enabled(context.Context, slog.Level) bool { return true }

func (c *logCapture) Handle(_ context.Context, r slog.Record) error {
	text := r.Message
	r.Attrs(func(a slog.Attr) bool {
		if a.Key == "line" {
			text += "|" + a.Value.String()
		}
		return true
	})
	c.mu.Lock()
	c.lines = append(c.lines, text)
	c.mu.Unlock()
	return nil
}

func (c *logCapture) WithAttrs([]slog.Attr) slog.Handler { return c }
func (c *logCapture) WithGroup(string) slog.Handler      { return c }

func (c *logCapture) contains(substr string) bool {
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, l := range c.lines {
		if strings.Contains(l, substr) {
			return true
		}
	}
	return false
}

// TestSupervisorStderrPumpSurvivesLongLines is the H-2 regression:
// the fake engine writes one 200 KB stderr line (past the bufio
// default that used to kill the pump), then a marker line. Both the
// long line and the marker must reach the platform log; with the
// old scanner the marker never arrived and the pipe wedged.
func TestSupervisorStderrPumpSurvivesLongLines(t *testing.T) {
	t.Setenv("ITAK_ENGINE_STDERRBURST", "1")
	capture := &logCapture{}
	socket := filepath.Join(t.TempDir(), "engine.sock")
	sup := supervisor.New(supervisor.Config{
		Command:     os.Args[0],
		Args:        []string{"-test.run=TestHelperProcess"},
		SocketPath:  socket,
		MaxRestarts: 1,
		Window:      time.Minute,
		DialTimeout: 10 * time.Second,
		Logger:      slog.New(capture),
	})
	t.Setenv("ITAK_ENGINE_FAKE", "1")
	t.Setenv("ITAK_ENGINE_FAKESOCKET", socket)
	ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
	defer cancel()
	if err := sup.Start(ctx); err != nil {
		t.Fatalf("Start: %v", err)
	}
	t.Cleanup(sup.Stop)

	waitFor(t, "the long stderr line to be forwarded", func() bool {
		return capture.contains(strings.Repeat("x", 1000))
	})
	waitFor(t, "the marker line after the long line", func() bool {
		return capture.contains("stderr-after-big-line")
	})
	if capture.contains("forwarding ended abnormally") {
		t.Fatal("stderr pump reported an abnormal end on a line under the configured cap")
	}
}

// TestSupervisorSecondStartRefused is the G439 proof: a second
// Start is refused with the state error and launches nothing (the
// running incarnation keeps its pid), where before it would have
// started a second monitor whose deferred monitorDon close would
// panic.
func TestSupervisorSecondStartRefused(t *testing.T) {
	sup := startSupervisor(t, 1)
	before := sup.State()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	err := sup.Start(ctx)
	if err == nil || !strings.Contains(err.Error(), "already started") {
		t.Fatalf("second Start err = %v, want the already-started refusal", err)
	}
	after := sup.State()
	if !after.Running || after.PID != before.PID {
		t.Fatalf("state after refused Start = %+v, want the same running incarnation as %+v", after, before)
	}
}
