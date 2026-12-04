# qkv_v_census.mojo - attn_v tensor-type census tool
# (Tuning wave C1, 2026-11-29).
#
# Not a TestSuite file: a standalone host tool the tuning
# wave's C1 piece uses to enumerate, with the engine's own
# GGUF loader (gguf.loader.parse_gguf), the ggml type of
# every blk.N.attn_v.weight tensor in a model file, so the
# fused-QKV mixed-V variant is built against the file's
# ACTUAL V types instead of an assumption. Usage:
#
#   mojo run -I src tests/qkv_v_census.mojo <model.gguf>
#
# Prints one line per attn_v tensor (layer order as stored
# in the file) plus a summary count per type name, and a
# final CENSUS line. A missing or malformed file refuses
# by name through the loader's own gguf_* refusals.

from std.sys import argv, exit

from gguf.loader import ggml_type_name, parse_gguf


def main() raises:
    var args = List[String]()
    for a in argv():
        args.append(String(a))
    if len(args) < 2:
        print("REFUSAL qkv_v_census: usage: qkv_v_census <model.gguf>")
        exit(2)
    var model = parse_gguf(args[1])
    var layers = 0
    var q6k = 0
    var q4k = 0
    var other = 0
    for i in range(model.tensor_count()):
        var info = model.tensors[i].copy()
        if info.name.find("attn_v.weight") != -1:
            layers += 1
            print(
                "ATTN_V",
                info.name,
                "type",
                info.type_id,
                ggml_type_name(info.type_id),
            )
            if info.type_id == 14:
                q6k += 1
            elif info.type_id == 12:
                q4k += 1
            else:
                other += 1
    print(
        "CENSUS attn_v tensors",
        layers,
        "Q6_K",
        q6k,
        "Q4_K",
        q4k,
        "other",
        other,
    )
