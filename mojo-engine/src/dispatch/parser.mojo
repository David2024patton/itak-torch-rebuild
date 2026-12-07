# dispatch/parser.mojo - the operator table text
# format: one entry per line, fields separated by '|',
# named refusals for malformed lines and for duplicate
# rows. Split from dispatch/table.mojo (cycle-1 fix
# L166); table.mojo re-exports the whole dispatch
# surface.

from diag import log_debug

from dispatch.keys import (
    SHAPE_ANY,
    SHAPE_PREFILL_1022,
    SHAPE_PREFILL_512,
    SHAPE_ROW,
    SITE_DECODE_ATTENTION,
    SITE_DECODE_FFN_PAIR,
    SITE_DECODE_GEMV,
    SITE_DECODE_QKV,
    SITE_PREFILL_ATTENTION,
    SITE_PREFILL_GEMM,
    SITE_PREFILL_KV_APPEND,
    SITE_PREFILL_RESIDENCY,
    SITE_SPEC_VERIFY,
    SITE_SPEC_VERIFY_RESIDENCY,
    VARIANT_ATTN_F32,
    VARIANT_ATTN_GQA,
    VARIANT_ATTN_GQA_SPLITDOT,
    VARIANT_ATTN_UPSTREAM_BF16,
    VARIANT_DEQUANT_F16,
    VARIANT_DEQUANT_F16_ARENA,
    VARIANT_DEQUANT_F16_BIG,
    VARIANT_DEQUANT_F16_DBUF,
    VARIANT_DEQUANT_F16_FAST,
    VARIANT_FUSE_GATE_UP,
    VARIANT_FUSE_QKV,
    VARIANT_FUSE_QKV_MIXED_V,
    VARIANT_GATE_UP_SEPARATE_VDR,
    VARIANT_PREFILL_KV_APPEND_BATCH,
    VARIANT_PREFILL_RESIDENT,
    VARIANT_Q5K_VDR_HOIST,
    VARIANT_Q6K_VDR_R2,
    VARIANT_REFERENCE,
    VARIANT_VDR,
    VARIANT_VERIFY_GEMV,
    VARIANT_VERIFY_RESIDENT,
    VARIANT_WAVE32,
    VARIANT_WMMA,
    VARIANT_WMMA_WIDE,
    DispatchEntry,
    DispatchKey,
    is_dispatch_type_name,
)
from dispatch.resolution import DispatchTable

def _split_fields(line: String) raises -> List[String]:
    """Split one spec line on '|'. Fields may not contain
    the separator; that is the spec format's one rule."""
    var fields = List[String]()
    var start = 0
    var bytes = line.as_bytes()
    for i in range(len(bytes) + 1):
        if i == len(bytes) or bytes[i] == 124:  # '|'
            fields.append(String(line[byte=start:i]))
            start = i + 1
    return fields^


def parse_dispatch_table(spec: String) raises -> DispatchTable:
    """Parse an operator dispatch table from text.

    Format: one entry per line, fields separated by '|':
    site|type|shape|arch|batch|variant|selectable|identity
    Blank lines and lines starting with '#' are skipped.
    selectable and identity are exactly "0" or "1". Parsed
    rows carry citation "operator table" and an empty
    measured string: an operator row is an instruction,
    not evidence, and the table never dresses it as a
    measurement. Any malformed line refuses BY NAME
    (dispatch_table_bad_entry) naming the line.
    """
    var entries = List[DispatchEntry]()
    var lines = spec.split("\n")
    for li in range(len(lines)):
        var line = String(lines[li])
        if line == "" or line.startswith("#"):
            continue
        var f = _split_fields(line)
        if len(f) != 8:
            var _refusal_msg_12 = (
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " has "
                + String(len(f))
                + " fields, want 8: '"
                + line
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_12)
            raise Error(_refusal_msg_12)
        if f[0] == "":
            var _refusal_msg_11 = (
                "dispatch_table_empty_site: line "
                + String(li + 1)
                + " has an empty site field: '"
                + line
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_11)
            raise Error(_refusal_msg_11)
        if f[1] == "":
            var _refusal_msg_13 = (
                "dispatch_table_empty_type: line "
                + String(li + 1)
                + " has an empty tensor type field: '"
                + line
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_13)
            raise Error(_refusal_msg_13)
        if f[3] == "":
            var _refusal_msg_10 = (
                "dispatch_table_empty_arch: line "
                + String(li + 1)
                + " has an empty arch field: '"
                + line
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_10)
            raise Error(_refusal_msg_10)
        if f[4] == "":
            var _refusal_msg_9 = (
                "dispatch_table_empty_batch: line "
                + String(li + 1)
                + " has an empty batch field: '"
                + line
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_9)
            raise Error(_refusal_msg_9)
        if f[5] == "":
            var _refusal_msg_8 = (
                "dispatch_table_empty_variant: line "
                + String(li + 1)
                + " has an empty variant field: '"
                + line
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_8)
            raise Error(_refusal_msg_8)
        if f[6] != "0" and f[6] != "1":
            var _refusal_msg_7 = (
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " selectable must be 0 or 1, got '"
                + f[6]
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_7)
            raise Error(_refusal_msg_7)
        if f[7] != "0" and f[7] != "1":
            var _refusal_msg_6 = (
                "dispatch_table_bad_entry: line "
                + String(li + 1)
                + " identity must be 0 or 1, got '"
                + f[7]
                + "'"
            )
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_6)
            raise Error(_refusal_msg_6)
        if f[0] not in [SITE_DECODE_GEMV, SITE_DECODE_FFN_PAIR, SITE_DECODE_QKV, SITE_DECODE_ATTENTION, SITE_PREFILL_GEMM, SITE_PREFILL_ATTENTION, SITE_PREFILL_RESIDENCY, SITE_PREFILL_KV_APPEND, SITE_SPEC_VERIFY, SITE_SPEC_VERIFY_RESIDENCY]:
            var _refusal_msg_5 = "dispatch_table_unknown_site: line " + String(li + 1) + " names site '" + f[0] + "', which is not a dispatch site: '" + line + "'"
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_5)
            raise Error(_refusal_msg_5)
        if f[2] not in [SHAPE_ROW, SHAPE_ANY, SHAPE_PREFILL_512, SHAPE_PREFILL_1022]:
            var _refusal_msg_4 = "dispatch_table_unknown_shape: line " + String(li + 1) + " names shape class '" + f[2] + "': '" + line + "'"
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_4)
            raise Error(_refusal_msg_4)
        if not is_dispatch_type_name(f[1]):
            var _refusal_msg_14 = "dispatch_table_unknown_type: line " + String(li + 1) + " names tensor type '" + f[1] + "', which is not a dispatch tensor type: '" + line + "'"
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_14)
            raise Error(_refusal_msg_14)
        if f[4] not in ["b1", "b2_11", "b12p"]:
            var _refusal_msg_3 = "dispatch_table_unknown_batch: line " + String(li + 1) + " names batch class '" + f[4] + "': '" + line + "'"
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_3)
            raise Error(_refusal_msg_3)
        if f[5] not in [VARIANT_REFERENCE, VARIANT_VDR, VARIANT_WAVE32, VARIANT_FUSE_GATE_UP, VARIANT_GATE_UP_SEPARATE_VDR, VARIANT_Q5K_VDR_HOIST, VARIANT_Q6K_VDR_R2, VARIANT_FUSE_QKV, VARIANT_FUSE_QKV_MIXED_V, VARIANT_WMMA, VARIANT_WMMA_WIDE, VARIANT_DEQUANT_F16, VARIANT_DEQUANT_F16_BIG, VARIANT_DEQUANT_F16_FAST, VARIANT_DEQUANT_F16_DBUF, VARIANT_DEQUANT_F16_ARENA, VARIANT_ATTN_GQA, VARIANT_ATTN_GQA_SPLITDOT, VARIANT_ATTN_F32, VARIANT_ATTN_UPSTREAM_BF16, VARIANT_PREFILL_RESIDENT, VARIANT_PREFILL_KV_APPEND_BATCH, VARIANT_VERIFY_GEMV, VARIANT_VERIFY_RESIDENT]:
            var _refusal_msg_2 = "dispatch_table_unknown_variant: line " + String(li + 1) + " names variant '" + f[5] + "', which is not a named dispatch variant: '" + line + "'"
            _ = log_debug("dispatch", "refusing: " + _refusal_msg_2)
            raise Error(_refusal_msg_2)
        # Cycle-1 fix L33: a duplicate (key, variant) row
        # refuses by name - under first-match resolution
        # the second row could never fire, so accepting
        # it silently would file a dead instruction as
        # if it were live.
        for j in range(len(entries)):
            var prev = entries[j].copy()
            if (
                prev.key.site == f[0]
                and prev.key.tensor_type == f[1]
                and prev.key.shape_class == f[2]
                and prev.key.arch == f[3]
                and prev.key.batch_class == f[4]
                and prev.variant == f[5]
            ):
                var _refusal_msg_1 = (
                    "dispatch_table_duplicate_row: line "
                    + String(li + 1)
                    + " repeats the key and variant of an"
                    + " earlier row ('"
                    + line
                    + "'); the duplicate could never fire"
                    + " under first-match resolution"
                )
                _ = log_debug("dispatch", "refusing: " + _refusal_msg_1)
                raise Error(_refusal_msg_1)
        entries.append(
            DispatchEntry(
                DispatchKey(f[0], f[1], f[2], f[3], f[4]),
                f[5],
                f[6] == "1",
                f[7] == "1",
                "operator-declared; no filed measurement",
                "operator table",
                "",
            )
        )
    return DispatchTable(entries^)

