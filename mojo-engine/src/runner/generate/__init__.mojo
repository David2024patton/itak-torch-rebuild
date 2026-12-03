# runner.generate package: the generate runner's feature
# sections, split out of runner/generate_main.mojo by
# the modularity program. The facade file keeps the
# entry points (run, main); this package holds the
# arms and their shared pieces, re-exported here so
# runner.generate mirrors the old module's surface.

from runner.generate.helpers import EOS_ID, MAX_TOKENS, PROMPT_TEXT, _golden, _ids_string, _strict_ok, _use_gpu
from runner.generate.report import _report_prefill, _report_results
from runner.generate.gpu_phases import _gpu_generate_phase, _gpu_prefill_phase
from runner.generate.spec_cpu import _run_spec
from runner.generate.lookup_cpu import _run_lookup
from runner.generate.gpu_lookup import _run_gpu_lookup
from runner.generate.gpu_spec import _run_gpu_spec
from runner.generate.gpu_run import _run_gpu
