# runner.serve package: the serve runner's feature
# sections, split out of runner/serve_main.mojo by
# the modularity program. The facade file keeps the
# entry points (run, main); this package holds the
# dispatch, chat, registry, MCP, and generation
# sections, re-exported here so runner.serve mirrors
# the old module's surface.

from runner.serve.helpers import _mkdirs
from runner.serve.state import GenOutcome, ServeState
from runner.serve.generate_timed import _generate_timed, _generate_timed_device, _run_generation, ensure_resident_model
from runner.serve.history_cache import history_note_append, history_records, history_refresh
from runner.serve.chat import _do_chat
from runner.serve.registry import _model_detail_json, _registry_json
from runner.serve.mcp import _jsonrpc, _mcp_call, _mcp_dispatch, _mcp_result_json
from runner.serve.dispatch import _dispatch, _do_ingest, _with_serve_fields
