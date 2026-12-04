package diag_test

import (
	"context"
	"testing"

	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
	"go.opentelemetry.io/otel/sdk/metric/metricdata"

	"github.com/David2024patton/itak-torch-rebuild/platform/internal/diag"
)

func TestRegistryCounts(t *testing.T) {
	r := diag.New()
	r.RecordRequest("GET /v1/models")
	r.RecordRequest("GET /v1/models")
	r.RecordRequest("POST /v1/chat/completions")
	r.RecordError()
	r.RecordAuthFailure()
	r.RecordEngineCall()
	r.RecordEngineError()

	s := r.Snapshot()
	if s.Requests != 3 || s.Errors != 1 || s.AuthFailures != 1 {
		t.Fatalf("Snapshot = %+v, want requests=3 errors=1 auth_failures=1", s)
	}
	if s.EngineCalls != 1 || s.EngineErrors != 1 {
		t.Fatalf("engine counters = %d/%d, want 1/1", s.EngineCalls, s.EngineErrors)
	}
	if s.Routes["GET /v1/models"] != 2 || s.Routes["POST /v1/chat/completions"] != 1 {
		t.Fatalf("route counts = %v", s.Routes)
	}
}

// TestRegistryMirrorsCountersToOTel is the G239 proof: with a
// MeterProvider attached, the Record methods increment the OTel
// counters of the same names alongside the registry atomics,
// read back through an in-memory metric reader.
func TestRegistryMirrorsCountersToOTel(t *testing.T) {
	reader := sdkmetric.NewManualReader()
	provider := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	r := diag.New()
	if err := r.AttachMeterProvider(provider); err != nil {
		t.Fatalf("AttachMeterProvider: %v", err)
	}
	r.RecordRequest("GET /v1/models")
	r.RecordRequest("GET /v1/models")
	r.RecordError()
	r.RecordEngineError()

	var rm metricdata.ResourceMetrics
	if err := reader.Collect(context.Background(), &rm); err != nil {
		t.Fatalf("Collect: %v", err)
	}
	got := map[string]int64{}
	for _, sm := range rm.ScopeMetrics {
		for _, m := range sm.Metrics {
			sum, ok := m.Data.(metricdata.Sum[int64])
			if !ok {
				continue
			}
			for _, dp := range sum.DataPoints {
				got[m.Name] += dp.Value
			}
		}
	}
	want := map[string]int64{
		"torch.requests":      2,
		"torch.errors":        1,
		"torch.engine_errors": 1,
	}
	for name, w := range want {
		if got[name] != w {
			t.Fatalf("%s = %d, want %d (collected: %v)", name, got[name], w, got)
		}
	}
}
