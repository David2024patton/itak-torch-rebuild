package auth

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"
)

// TestThrottleMapBoundedUnderDistinctSources is the G344 proof:
// failures from more distinct sources than the cap leave the
// failures map at or under throttleMaxSources, where before the
// fix the idle sweep freed nothing inside the window and the map
// grew without bound.
func TestThrottleMapBoundedUnderDistinctSources(t *testing.T) {
	m := New("s3cret", nil)
	for i := 0; i < throttleMaxSources+100; i++ {
		req := httptest.NewRequest(http.MethodGet, "/", nil)
		req.RemoteAddr = fmt.Sprintf("10.0.%d.%d:1234", i/256, i%256)
		m.throttle(req)
	}
	m.mu.Lock()
	n := len(m.failures)
	m.mu.Unlock()
	if n > throttleMaxSources {
		t.Fatalf("failures map holds %d entries after %d distinct sources, want <= %d",
			n, throttleMaxSources+100, throttleMaxSources)
	}
}
