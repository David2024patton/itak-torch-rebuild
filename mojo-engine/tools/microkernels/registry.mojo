# microkernels/registry.mojo - the kernel registry,
# as data.
#
# One row per suspect module. A host row names the
# engine CPU twin the hammer times (the twin is the
# module's own host implementation, the same code the
# engine's fixture tests pin). A device row names the
# existing server-proof executor that already isolates
# the module on the card: the harness registers it,
# reports it CARD-OWED on host runs, and never invents
# a device number (the repo's hardware-claims rule).
# Adding a kernel is adding a row here, a shape in
# mkconfig, and a hammer in hammers.mojo; the
# self-tests refuse a registry row with no hammer or
# no shape by name.

struct KernelSpec(Copyable, Movable):
    """One registry row."""

    var name: String
    var module: String
    var unit: String
    var kind: String  # "host" or "device"
    var executor: String

    def __init__(
        out self,
        name: String,
        module: String,
        unit: String,
        kind: String,
        executor: String,
    ):
        self.name = name
        self.module = module
        self.unit = unit
        self.kind = kind
        self.executor = executor


def kernel_registry() -> List[KernelSpec]:
    """The registry, in run order: GEMV, GEMM, dequant,
    attention, KV, sampler; host rows first per family,
    device rows at the end."""
    var specs = List[KernelSpec]()
    # GEMV family (kernels): the decode step's weight
    # stream, one row per stored format the engine
    # executes natively, plus the F32 reference.
    specs.append(
        KernelSpec(
            "gemv_f32", "kernels", "GB/s", "host", "kernels.f32_gemv.f32_gemv_cpu"
        )
    )
    specs.append(
        KernelSpec(
            "gemv_q4k", "kernels", "GB/s", "host", "kernels.k1_gemv.k1_gemv_cpu"
        )
    )
    specs.append(
        KernelSpec(
            "gemv_q5k", "kernels", "GB/s", "host", "kernels.q5k_gemv.q5k_gemv_cpu"
        )
    )
    specs.append(
        KernelSpec(
            "gemv_q6k", "kernels", "GB/s", "host", "kernels.q6k_gemv.q6k_gemv_cpu"
        )
    )
    # GEMM family (kernels): the prefill shape, batch
    # rows over the same twins.
    specs.append(
        KernelSpec(
            "gemm_f32", "kernels", "Gop/s", "host", "kernels.gemm.f32_gemm_cpu"
        )
    )
    specs.append(
        KernelSpec(
            "gemm_q4k", "kernels", "Gop/s", "host", "kernels.gemm.q4k_gemm_cpu"
        )
    )
    # Dequant family (kernels/dequant): one hammer per
    # major stored family the dequant module serves.
    # The K families' decode is exercised by the GEMV
    # hammers above (their decode lives inside the
    # GEMV twins; dequantize_tensor refuses them by
    # name as natively executed).
    specs.append(
        KernelSpec(
            "dequant_f16",
            "kernels",
            "GB/s",
            "host",
            "kernels.dequant.dequant_f16_row",
        )
    )
    specs.append(
        KernelSpec(
            "dequant_q8_0",
            "kernels",
            "GB/s",
            "host",
            "kernels.dequant.dequant_q8_0_row",
        )
    )
    specs.append(
        KernelSpec(
            "dequant_q4_0",
            "kernels",
            "GB/s",
            "host",
            "kernels.dequant.dequant_q4_0_row",
        )
    )
    specs.append(
        KernelSpec(
            "dequant_q2_k",
            "kernels",
            "GB/s",
            "host",
            "kernels.dequant.dequant_q2_k_row",
        )
    )
    specs.append(
        KernelSpec(
            "dequant_q3_k",
            "kernels",
            "GB/s",
            "host",
            "kernels.dequant.dequant_q3_k_row",
        )
    )
    specs.append(
        KernelSpec(
            "dequant_iq4_nl",
            "kernels",
            "GB/s",
            "host",
            "kernels.dequant.dequant_iq4_nl_row",
        )
    )
    # Attention: one decode step over the stored rows.
    specs.append(
        KernelSpec(
            "attention_step",
            "attention",
            "steps/s",
            "host",
            "attention.attention.attention_cpu",
        )
    )
    # KV cache: appends into one global layer.
    specs.append(
        KernelSpec(
            "kv_append", "kv", "ops/s", "host", "kv.cache.KvCache.append"
        )
    )
    # Sampler: one full distribution build.
    specs.append(
        KernelSpec(
            "sampler_step",
            "sampler",
            "ops/s",
            "host",
            "sampler.sampler.sampler_distribution",
        )
    )
    # Device rows: the server proofs that already
    # isolate these modules on the card. Registered,
    # reported CARD-OWED on host runs, never timed here.
    specs.append(
        KernelSpec(
            "gemv_device",
            "kernels",
            "GB/s",
            "device",
            "tests/server_proof_head_price11.mojo",
        )
    )
    specs.append(
        KernelSpec(
            "gemm_device",
            "kernels",
            "Gop/s",
            "device",
            "tests/server_proof_gemm.mojo",
        )
    )
    specs.append(
        KernelSpec(
            "attention_device",
            "attention",
            "steps/s",
            "device",
            "tests/server_proof_attention_gqa.mojo",
        )
    )
    specs.append(
        KernelSpec(
            "kv_append_device",
            "kv",
            "ops/s",
            "device",
            "tests/server_proof_kv_append_batch.mojo",
        )
    )
    return specs^


def find_kernel(name: String) -> Optional[KernelSpec]:
    """The registry row for a kernel name, or None."""
    var specs = kernel_registry()
    for i in range(len(specs)):
        if specs[i].name == name:
            return Optional[KernelSpec](specs[i].copy())
    return Optional[KernelSpec](None)
