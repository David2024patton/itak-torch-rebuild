# server_proof_model.mojo - Lane B3 rungs 2 and 3, run on the
# server against the real Glimmer file.
#
# RUNG 2: layer 0 (sliding) and layer 3 (global) alone. Input =
# this model's own embedding + weightless plain norm for token
# 13796 at position 0, fed through layer_step on a FRESH model
# (so the cache state is exactly position 0 for every layer;
# only the named layer's output is read). Prints the first 8
# output elements plus a Float64 checksum-style sum for the
# independent Python spot check to compare against. Rung 2
# gates both the sum (1e-4 relative) and the first 8
# elements against the counted record (1e-6 absolute;
# cycle-3 fix G232, the record copied from
# tests/server_proof_gpu_layer.mojo).
#
# RUNG 3: teacher-forced golden. A fresh model steps the
# prompt [200000, 954, 7963, 323, 11698, 373] (positions 0..5),
# then predicts after each step; the predictions must walk the
# golden stream [13796, 26, 1573, 373, 290, 2167, 26899,
# 1212]: after the prompt, argmax must be 13796; then the
# GOLDEN ids are fed one at a time and each next argmax must
# equal the next golden id. Prints one line per prediction:
# RUNG3 pos=<consumed position> pred=<id> golden=<id> ok=<0/1>
# plus the winning logit, and RUNG3 DONE pass=<count>/8.

from std.sys import exit
from std.time import perf_counter_ns

from model.model import GlimmerModel
from generate.sampler import greedy_argmax
from ops.rms_norm import rms_norm_plain_cpu

comptime MODEL_PATH = (
    "/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf"
)

# The counted rung-2 record (Wave B, Float64 spot check),
# copied from tests/server_proof_gpu_layer.mojo so this
# proof gates against the same record (cycle-3 fix G232).
comptime COUNTED_SUM_0 = 65.22733633872122
comptime COUNTED_SUM_3 = 157.77914571017027


def _counted_first8(layer: Int) -> List[Float64]:
    var out = List[Float64]()
    if layer == 0:
        for v in [
            0.08513339,
            0.026624471,
            -0.42816293,
            3.276528,
            -1.1669861,
            2.0494282,
            -0.08531731,
            0.34014347,
        ]:
            out.append(v)
    else:
        for v in [
            1.254974,
            -0.3695352,
            -0.49299628,
            1.3146128,
            -0.27929068,
            1.1605207,
            0.099737644,
            0.68446195,
        ]:
            out.append(v)
    return out^


def _top5(logits: List[Float32]) -> String:
    var ids = List[Int]()
    var vals = List[Float32]()
    for _ in range(5):
        ids.append(-1)
        vals.append(Float32(-1.0e30))
    for i in range(len(logits)):
        var v = logits[i]
        for r in range(5):
            if v > vals[r]:
                for s in range(4, r, -1):
                    vals[s] = vals[s - 1]
                    ids[s] = ids[s - 1]
                vals[r] = v
                ids[r] = i
                break
    var out = String("")
    for r in range(5):
        out += String(ids[r]) + ":" + String(vals[r]) + " "
    return out


def _row_stats(row: List[Float32]) -> String:
    var s = Float64(0.0)
    var mx = Float64(-1.0e30)
    for i in range(len(row)):
        s += Float64(row[i])
        if Float64(row[i]) > mx:
            mx = Float64(row[i])
    return (
        "sum="
        + String(s)
        + " max="
        + String(mx)
        + " first8="
        + String(row[0])
        + ","
        + String(row[1])
        + ","
        + String(row[2])
        + ","
        + String(row[3])
        + ","
        + String(row[4])
        + ","
        + String(row[5])
        + ","
        + String(row[6])
        + ","
        + String(row[7])
    )


def main() raises:
    var t0 = perf_counter_ns()
    var model = GlimmerModel.open(MODEL_PATH)
    var t_load = perf_counter_ns()
    print(
        "LOAD_DONE ms="
        + String((t_load - t0) // 1_000_000)
        + " embd_type="
        + String(model.embd.type_id)
        + " output_type="
        + String(model.output.type_id)
    )

    # ---- rung 2: single real layers at position 0 ----
    # The expected Float64 output sums are frozen from the
    # wave-b filing (bench/mojo-engine-wave-b-2026-11-07.md,
    # RUNG 2 EXECUTED), whose independent Python Float64 spot
    # check agreed with these rows at ~1e-6 relative. The
    # check below allows 1e-4 relative: two orders above the
    # recorded float32 noise, far below any route change's
    # effect on the sum. A mismatch fails the proof.
    var rung2_ok = True
    for target in [0, 3]:
        var expected_sum = COUNTED_SUM_0 if target == 0 else COUNTED_SUM_3
        var fresh = GlimmerModel.open(MODEL_PATH)
        var x = fresh.embed_token(13796)
        x = rms_norm_plain_cpu(x, fresh.cfg.rms_eps)
        var t1 = perf_counter_ns()
        var out = fresh.layer_step(x, target, 0)
        var t2 = perf_counter_ns()
        print(
            "RUNG2 layer="
            + String(target)
            + " ms="
            + String((t2 - t1) // 1_000_000)
            + " "
            + _row_stats(out)
        )
        var got_sum = Float64(0.0)
        for i in range(len(out)):
            got_sum += Float64(out[i])
        var rel = (got_sum - expected_sum) / expected_sum
        if rel < Float64(0.0):
            rel = -rel
        if rel <= Float64(1.0e-4):
            print(
                "RUNG2 SUM CHECK layer="
                + String(target)
                + " PASS rel="
                + String(rel)
            )
        else:
            print(
                "RUNG2 SUM CHECK layer="
                + String(target)
                + " FAIL sum="
                + String(got_sum)
                + " expected="
                + String(expected_sum)
            )
            rung2_ok = False
        # First-8 elements against the counted record
        # (cycle-3 fix G232): the sum alone is a many-to-one
        # map, so rung 2 also gates the row's first eight
        # elements; any element off by more than 1e-6
        # absolute fails rung 2.
        var first8 = _counted_first8(target)
        var f8_worst = Float64(0.0)
        for i in range(8):
            var d = Float64(out[i]) - first8[i]
            if d < Float64(0.0):
                d = -d
            if d > f8_worst:
                f8_worst = d
        if f8_worst <= Float64(1.0e-6):
            print(
                "RUNG2 FIRST8 CHECK layer="
                + String(target)
                + " PASS worst_abs="
                + String(f8_worst)
            )
        else:
            print(
                "RUNG2 FIRST8 CHECK layer="
                + String(target)
                + " FAIL worst_abs="
                + String(f8_worst)
            )
            rung2_ok = False

    # ---- rung 3: teacher-forced golden ----
    var gen = GlimmerModel.open(MODEL_PATH)
    var prompt = List[Int]()
    for t in [200000, 954, 7963, 323, 11698, 373]:
        prompt.append(t)
    var golden = List[Int]()
    for t in [13796, 26, 1573, 373, 290, 2167, 26899, 1212]:
        golden.append(t)
    var hidden = gen.forward_rows(prompt.copy())
    var passed = 0
    var t3 = perf_counter_ns()
    for gi in range(len(golden)):
        var logits = gen.logits(hidden)
        var pred = greedy_argmax(logits)
        var ok = 1 if pred == golden[gi] else 0
        passed += ok
        print(
            "RUNG3 idx="
            + String(gi)
            + " pred="
            + String(pred)
            + " golden="
            + String(golden[gi])
            + " ok="
            + String(ok)
            + " win_logit="
            + String(logits[pred])
        )
        if gi == 0:
            print("RUNG3 top5 " + _top5(logits))
        if gi < len(golden) - 1:
            var tstep = perf_counter_ns()
            hidden = gen.step(golden[gi], len(prompt) + gi)
            print(
                "RUNG3 step_ms="
                + String((perf_counter_ns() - tstep) // 1_000_000)
            )
    print(
        "RUNG3 DONE pass="
        + String(passed)
        + "/8 total_ms="
        + String((perf_counter_ns() - t3) // 1_000_000)
    )
    if passed != len(golden) or not rung2_ok:
        exit(1)
