# microkernels/runner.mojo - the driver: list, run,
# baseline and compare modes.
#
# list prints the registry (never gated: the registry
# is read-only information). run times every host
# kernel and prints one filed line per kernel, with
# device rows reported CARD-OWED. baseline runs and
# files the rates as a baseline. compare runs and
# compares against a filed baseline, exiting nonzero
# when any module regresses. run, baseline and
# compare all sit behind the MOJO_ENGINE_MICRO_KERNELS
# switch (mkconfig.require_enabled).

from config.settings import load_env_view

from microkernels.compare import (
    KernelResult,
    compare_results,
    format_baseline,
    format_result_line,
    parse_baseline,
)
from microkernels.hammers import (
    hammer_dequant_f16,
    hammer_dequant_iq4_nl,
    hammer_dequant_q2_k,
    hammer_dequant_q3_k,
    hammer_dequant_q4_0,
    hammer_dequant_q8_0,
    hammer_gemm_f32,
    hammer_gemm_q4k,
    hammer_gemv_f32,
    hammer_gemv_q4k,
    hammer_gemv_q5k,
    hammer_gemv_q6k,
)
from microkernels.log import mlog
from microkernels.mkconfig import (
    MkConfig,
    load_mk_config,
    require_enabled,
    shape_dimensions,
    shape_for,
)
from microkernels.registry import KernelSpec, kernel_registry
from microkernels.steps import (
    hammer_attention_step,
    hammer_kv_append,
    hammer_sampler_step,
)
from microkernels.textutil import read_file_opt, write_file

comptime DEFAULT_BASELINE_PATH = "tools/microkernels/baseline.txt"
comptime DEFAULT_BASELINE_LABEL = (
    "host CPU on the authoring VM (no GPU); re-file on the machine you"
    " compare against"
)


struct Options(Copyable, Movable):
    var mode: String
    var shape_set: String
    var baseline_path: String
    var out_path: String
    var label: String
    var reps: Int
    var warmup: Int
    var tolerance_pct: Float64

    def __init__(out self):
        self.mode = String("list")
        self.shape_set = String("bench")
        self.baseline_path = String(DEFAULT_BASELINE_PATH)
        self.out_path = String("")
        self.label = String(DEFAULT_BASELINE_LABEL)
        self.reps = -1
        self.warmup = -1
        self.tolerance_pct = -1.0


def parse_args(args: List[String]) raises -> Options:
    var opts = Options()
    if len(args) >= 2:
        opts.mode = args[1]
    var i = 2
    while i < len(args):
        var flag = args[i]
        if i + 1 >= len(args):
            raise Error("microkernels_bad_args: flag " + flag + " needs a value")
        var value = args[i + 1]
        if flag == "--shape":
            opts.shape_set = value
        elif flag == "--baseline":
            opts.baseline_path = value
        elif flag == "--out":
            opts.out_path = value
        elif flag == "--label":
            opts.label = value
        elif flag == "--reps":
            opts.reps = Int(value)
        elif flag == "--warmup":
            opts.warmup = Int(value)
        elif flag == "--tolerance":
            var parsed = Float64(value)
            opts.tolerance_pct = parsed
        else:
            raise Error("microkernels_bad_args: unknown flag " + flag)
        i += 2
    return opts^


def run_kernel(
    spec: KernelSpec, cfg: MkConfig, set_name: String
) raises -> KernelResult:
    """Dispatch one host registry row to its hammer.
    A row with no hammer refuses by name: the registry
    and the hammers must grow together, and the
    self-tests hold that line."""
    var shape = shape_for(set_name, spec.name)
    var rate_check: Tuple[Float64, Float64]
    if spec.name == "gemv_f32":
        rate_check = hammer_gemv_f32(cfg, shape)
    elif spec.name == "gemv_q4k":
        rate_check = hammer_gemv_q4k(cfg, shape)
    elif spec.name == "gemv_q5k":
        rate_check = hammer_gemv_q5k(cfg, shape)
    elif spec.name == "gemv_q6k":
        rate_check = hammer_gemv_q6k(cfg, shape)
    elif spec.name == "gemm_f32":
        rate_check = hammer_gemm_f32(cfg, shape)
    elif spec.name == "gemm_q4k":
        rate_check = hammer_gemm_q4k(cfg, shape)
    elif spec.name == "dequant_f16":
        rate_check = hammer_dequant_f16(cfg, shape)
    elif spec.name == "dequant_q8_0":
        rate_check = hammer_dequant_q8_0(cfg, shape)
    elif spec.name == "dequant_q4_0":
        rate_check = hammer_dequant_q4_0(cfg, shape)
    elif spec.name == "dequant_q2_k":
        rate_check = hammer_dequant_q2_k(cfg, shape)
    elif spec.name == "dequant_q3_k":
        rate_check = hammer_dequant_q3_k(cfg, shape)
    elif spec.name == "dequant_iq4_nl":
        rate_check = hammer_dequant_iq4_nl(cfg, shape)
    elif spec.name == "attention_step":
        rate_check = hammer_attention_step(cfg, shape)
    elif spec.name == "kv_append":
        rate_check = hammer_kv_append(cfg, shape)
    elif spec.name == "sampler_step":
        rate_check = hammer_sampler_step(cfg, shape)
    else:
        raise Error(
            "microkernels_unknown_kernel: no hammer for registry row '"
            + spec.name
            + "'"
        )
    return KernelResult(
        spec.name,
        spec.module,
        shape_dimensions(spec.name, shape),
        spec.unit,
        rate_check[0],
        rate_check[1],
    )


def _load_gated_config(opts: Options) raises -> MkConfig:
    """Load the harness config through the production
    view and apply the switch gate plus any per-launch
    overrides. Every refusal is named."""
    var view = load_env_view()
    var cfg = load_mk_config(view)
    try:
        require_enabled(cfg)
    except e:
        _ = mlog("refusal", String(e))
        raise e
    if opts.reps >= 0:
        cfg.reps = opts.reps
    if opts.warmup >= 0:
        cfg.warmup = opts.warmup
    if opts.tolerance_pct >= 0.0:
        cfg.tolerance_pct = opts.tolerance_pct
    if cfg.reps <= 0 or cfg.warmup < 0:
        raise Error(
            "microkernels_bad_args: reps must be positive and warmup"
            " non-negative"
        )
    return cfg^


def _run_all(cfg: MkConfig, set_name: String) raises -> List[KernelResult]:
    """Time every host row; report every device row
    CARD-OWED. Prints the filed lines as it goes."""
    var results = List[KernelResult]()
    var specs = kernel_registry()
    for i in range(len(specs)):
        var spec = specs[i].copy()
        if spec.kind == "device":
            print(
                "MICROKERNEL name="
                + spec.name
                + " module="
                + spec.module
                + " kind=device status=CARD-OWED executor="
                + spec.executor
            )
            _ = mlog(
                "owed",
                spec.name + " device executor " + spec.executor + " not run on host",
            )
            continue
        var result = run_kernel(spec, cfg, set_name)
        print(format_result_line(result))
        _ = mlog("result", format_result_line(result))
        results.append(result^)
    return results^


def run(opts: Options) raises:
    if opts.mode == "list":
        var specs = kernel_registry()
        var host = 0
        var device = 0
        for i in range(len(specs)):
            var spec = specs[i].copy()
            if spec.kind == "host":
                host += 1
            else:
                device += 1
            print(
                "MICROKERNEL-REGISTRY name="
                + spec.name
                + " module="
                + spec.module
                + " kind="
                + spec.kind
                + " unit="
                + spec.unit
                + " executor="
                + spec.executor
            )
        _ = mlog(
            "list",
            String(len(specs))
            + " kernels ("
            + String(host)
            + " host, "
            + String(device)
            + " device)",
        )
        return
    if (
        opts.mode != "run"
        and opts.mode != "baseline"
        and opts.mode != "compare"
    ):
        raise Error(
            "microkernels_bad_args: unknown mode '"
            + opts.mode
            + "' (list | run | baseline | compare)"
        )
    var cfg = _load_gated_config(opts)
    var results = _run_all(cfg, opts.shape_set)
    if opts.mode == "run":
        if opts.out_path != "":
            write_file(opts.out_path, format_baseline(results, opts.label))
        return
    if opts.mode == "baseline":
        var path = opts.out_path
        if path == "":
            path = opts.baseline_path
        write_file(path, format_baseline(results, opts.label))
        print("MICROKERNEL-BASELINE-WRITTEN path=" + path)
        return
    # compare
    var text = read_file_opt(opts.baseline_path)
    if not text:
        raise Error(
            "microkernels_baseline_missing: no baseline file at "
            + opts.baseline_path
        )
    var baseline = parse_baseline(text.value())
    var verdict = compare_results(results, baseline, cfg.tolerance_pct)
    var lines = verdict[0].copy()
    for i in range(len(lines)):
        print(lines[i])
    _ = mlog("compare", String(verdict[1]) + " regression(s)")
    if verdict[1] > 0:
        raise Error(
            "microkernels_regressions: "
            + String(verdict[1])
            + " kernel(s) regressed, missing, or shape-changed against "
            + opts.baseline_path
        )
