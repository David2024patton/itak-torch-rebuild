# main.mojo - mojo-engine entry point.
#
# Print the named hello (engine name and version), load the
# config, refuse cleanly with the config's named error when the
# config is bad, and report the loader's own state by name. The
# generation loop and serving are later lanes (see DESIGN.md).

from std.os import getenv
from std.sys import exit

from config import ENGINE_NAME, ENGINE_VERSION, EngineConfig
from config import emit_effective, knob_specs, load_env_view
from config import telemetry_export_endpoint
from diag import log_debug
from gguf.loader import loader_state
from reasons import report_reason_oneshot
from telemetry import Telemetry, fnv1a64_hex, report_refusal_oneshot


def run() raises:
    print(ENGINE_NAME, ENGINE_VERSION)
    # The load steps run separately (the same three steps
    # EngineConfig.load() performs, in the same order) so
    # the entry point holds the env view: the telemetry
    # start span reports every knob's source from it.
    var view = load_env_view()
    var config = EngineConfig.load_from(view)
    _ = emit_effective(config, view)
    _ = log_debug("config", "model_path=" + config.model.model_path)
    _ = log_debug("config", "context_len=" + String(config.model.context_len))
    print("config ok: context_len", config.model.context_len)
    print("loader:", loader_state())
    # The OTEL lane: with an endpoint configured, the
    # hello run emits its engine.start span and flushes
    # before exiting. Disabled (the default) this holds
    # nothing and prints nothing extra.
    var tel = Telemetry(
        telemetry_export_endpoint(config.telemetry),
        ENGINE_NAME,
        ENGINE_VERSION,
        config.build_sha,
        batch_max_spans=config.telemetry.batch_max_spans,
        post_timeout_ms=config.telemetry.post_timeout_ms,
    )
    if tel.enabled:
        var from_default = 0
        var from_file = 0
        var from_env = 0
        var specs = knob_specs()
        for i in range(len(specs)):
            var src = view.source(specs[i].env_name)
            if src == "env":
                from_env += 1
            elif src == "file":
                from_file += 1
            else:
                from_default += 1
        tel.engine_start(
            fnv1a64_hex(config.model.model_path),
            config.model.context_len,
            len(specs),
            from_default,
            from_file,
            from_env,
            view.source("MOJO_ENGINE_OTEL_ENDPOINT"),
            config.settings_file,
        )
        tel.flush()


def main():
    try:
        run()
    except e:
        report_refusal_oneshot(
            getenv("MOJO_ENGINE_OTEL_ENDPOINT"),
            ENGINE_NAME,
            ENGINE_VERSION,
            String(e),
            "main",
        )
        report_reason_oneshot(String(e), "main")
        print("REFUSAL", e)
        exit(2)
