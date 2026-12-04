package diag

import (
	"context"
	"fmt"
	"log/slog"
	"os"
	"time"

	"go.opentelemetry.io/otel"
	"go.opentelemetry.io/otel/exporters/otlp/otlpmetric/otlpmetrichttp"
	"go.opentelemetry.io/otel/metric"
	"go.opentelemetry.io/otel/metric/noop"
	sdkmetric "go.opentelemetry.io/otel/sdk/metric"
)

// This file is the platform's OpenTelemetry surface (G239). The
// registry's five counters are the platform's telemetry from
// birth; this mirror additionally exports them through
// OpenTelemetry to OUR collector when OTEL_EXPORTER_OTLP_ENDPOINT
// names one. Unset, the counters stay exactly where they have
// always been: the /debug snapshot, and nothing leaves the
// process.

// otelMirror holds the OTel counters shadowing the registry's
// counters. A nil mirror on the Registry is the disabled state:
// the Record methods cost one nil check.
type otelMirror struct {
	requests     metric.Int64Counter
	errors       metric.Int64Counter
	authFailures metric.Int64Counter
	engineCalls  metric.Int64Counter
	engineErrors metric.Int64Counter
}

func newOTelMirror(m metric.Meter) (*otelMirror, error) {
	mir := &otelMirror{}
	var err error
	if mir.requests, err = m.Int64Counter("torch.requests", metric.WithDescription("served requests (diag registry mirror)")); err != nil {
		return nil, err
	}
	if mir.errors, err = m.Int64Counter("torch.errors", metric.WithDescription("error responses (diag registry mirror)")); err != nil {
		return nil, err
	}
	if mir.authFailures, err = m.Int64Counter("torch.auth_failures", metric.WithDescription("rejected API key checks (diag registry mirror)")); err != nil {
		return nil, err
	}
	if mir.engineCalls, err = m.Int64Counter("torch.engine_calls", metric.WithDescription("calls into the engine client (diag registry mirror)")); err != nil {
		return nil, err
	}
	if mir.engineErrors, err = m.Int64Counter("torch.engine_errors", metric.WithDescription("failed engine calls (diag registry mirror)")); err != nil {
		return nil, err
	}
	return mir, nil
}

// AttachMeterProvider builds the counter mirror on the given
// MeterProvider and attaches it to the registry. Production wires
// the OTLP provider from SetupTelemetry; tests wire an in-memory
// reader's provider.
func (r *Registry) AttachMeterProvider(p metric.MeterProvider) error {
	mir, err := newOTelMirror(p.Meter("torch.platform"))
	if err != nil {
		return fmt.Errorf("diag: build telemetry counters: %w", err)
	}
	r.mirror = mir
	return nil
}

// Telemetry is the running OTLP metric pipeline: the provider to
// attach to a Registry, and the Shutdown that flushes it.
type Telemetry struct {
	provider *sdkmetric.MeterProvider
}

// Provider returns the pipeline's MeterProvider.
func (t *Telemetry) Provider() metric.MeterProvider { return t.provider }

// Shutdown flushes and stops the pipeline.
func (t *Telemetry) Shutdown(ctx context.Context) error {
	if t == nil || t.provider == nil {
		return nil
	}
	return t.provider.Shutdown(ctx)
}

// SetupTelemetry builds the OTLP/HTTP metric pipeline when
// OTEL_EXPORTER_OTLP_ENDPOINT is set in the environment: an
// OTLP/HTTP exporter read by a PeriodicReader every 15 seconds,
// installed as the global MeterProvider, pointed at our own
// collector and nowhere else. When the variable is unset it
// installs the SDK's no-op provider, logs the one Info line, and
// returns a nil Telemetry: metrics stay in /debug only.
func SetupTelemetry(ctx context.Context, log *slog.Logger) (*Telemetry, error) {
	endpoint := os.Getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
	if endpoint == "" {
		otel.SetMeterProvider(noop.NewMeterProvider())
		log.Info("telemetry: OTEL_EXPORTER_OTLP_ENDPOINT unset; metrics stay in /debug only")
		return nil, nil
	}
	exp, err := otlpmetrichttp.New(ctx, otlpmetrichttp.WithEndpointURL(endpoint))
	if err != nil {
		return nil, fmt.Errorf("diag: OTLP/HTTP exporter for %q: %w", endpoint, err)
	}
	reader := sdkmetric.NewPeriodicReader(exp, sdkmetric.WithInterval(15*time.Second))
	provider := sdkmetric.NewMeterProvider(sdkmetric.WithReader(reader))
	otel.SetMeterProvider(provider)
	return &Telemetry{provider: provider}, nil
}
