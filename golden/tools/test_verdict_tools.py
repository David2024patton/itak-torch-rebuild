#!/usr/bin/env python3
"""Regression tests for the golden verdict tools' verdict plumbing.

Pins the critic-panel Category F fixes (2026-11-07):

- compare_traces: the first values gate the match (a permuted tensor
  with identical mean/variance must print DIVERGENT), and the process
  exits 1 on a divergence or a stage with no reference, 0 only on a
  full match.
- compare_layers stats(): cosine is 0.0 when exactly one side is all
  zeros, 1.0 only when both are (or when the tensors truly agree).

Fixtures are generated in a temp dir; nothing is read from the tree
beyond the tools themselves. Usage: test_verdict_tools.py; exits 0
when every case passes.
"""

import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FAILURES = []


def check(name, cond, detail=""):
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    if not cond:
        FAILURES.append(name)


def run_traces(trace_path, ref_dir):
    return subprocess.run(
        [sys.executable, str(HERE / "compare_traces.py"), str(trace_path), str(ref_dir)],
        capture_output=True, text=True)


def trace_line(stage, first):
    f = ",".join(repr(float(v)) for v in first)
    return (f"stage={stage} rows=1 cols=4 n=4 mean=2.5 var=1.25 max_abs=4.0 "
            f"last_mean=2.5 last_var=1.25 last_max_abs=4.0 "
            f"first=[{f}] last_first=[{f}]")


def trace_line2(stage, first, last_first, rows=1, cols=4, n=4,
                mean=2.5, var=1.25, max_abs=4.0,
                last_mean=2.5, last_var=1.25, last_max_abs=4.0):
    f = ",".join(repr(float(v)) for v in first)
    lf = ",".join(repr(float(v)) for v in last_first)
    return (f"stage={stage} rows={rows} cols={cols} n={n} mean={mean} "
            f"var={var} max_abs={max_abs} last_mean={last_mean} "
            f"last_var={last_var} last_max_abs={last_max_abs} "
            f"first=[{f}] last_first=[{lf}]")


def main():
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        ref = td / "ref"
        ref.mkdir()
        # Reference embed tensor [1,2,3,4].
        np.array([1, 2, 3, 4], dtype="<f4").tofile(ref / "embed.bin")
        (ref / "manifest.json").write_text(json.dumps({"embed": [4, 1]}))

        # A permutation has identical mean, population variance and
        # max_abs; only the first values differ. It must NOT match.
        perm = td / "permuted.txt"
        perm.write_text(trace_line("embed", [4, 3, 2, 1]) + "\n")
        r = run_traces(perm, ref)
        check("compare_traces: permuted tensor is DIVERGENT",
              "DIVERGENT" in r.stdout and "first divergent stage: embed" in r.stdout,
              f"rc={r.returncode}")
        check("compare_traces: permuted tensor exits 1", r.returncode == 1)

        # The faithful trace matches and exits 0.
        clean = td / "clean.txt"
        clean.write_text(trace_line("embed", [1, 2, 3, 4]) + "\n")
        r = run_traces(clean, ref)
        check("compare_traces: faithful trace matches and exits 0",
              "match" in r.stdout and "first divergent stage: None" in r.stdout
              and r.returncode == 0, f"rc={r.returncode}")

        # A stage with no reference tensor fails the run.
        noref = td / "noref.txt"
        noref.write_text(trace_line("embed", [1, 2, 3, 4]) + "\n"
                         + trace_line("layer.0.out", [1, 2, 3, 4]) + "\n")
        r = run_traces(noref, ref)
        check("compare_traces: NO REF stage exits 1",
              "NO REF" in r.stdout and r.returncode == 1, f"rc={r.returncode}")

        # A malformed (non-matching, non-empty) line refuses by name
        # instead of being silently skipped.
        garbled = td / "garbled.txt"
        garbled.write_text(trace_line("embed", [1, 2, 3, 4]) + "\n"
                           + "stage=embed rows=NaN this is not a trace line\n")
        r = run_traces(garbled, ref)
        check("compare_traces: malformed line exits 1 with trace_parse_error",
              r.returncode == 1 and "trace_parse_error" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")

        # An empty trace matches nothing and certifies nothing.
        emptyt = td / "empty_trace.txt"
        emptyt.write_text("")
        r = run_traces(emptyt, ref)
        check("compare_traces: empty trace exits 1",
              r.returncode == 1 and "trace_parse_error" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")

        # A reference stage our trace never produced fails the run.
        ref2 = td / "ref2"
        ref2.mkdir()
        np.array([1, 2, 3, 4], dtype="<f4").tofile(ref2 / "embed.bin")
        np.array([1, 2, 3, 4], dtype="<f4").tofile(ref2 / "result_norm.bin")
        (ref2 / "manifest.json").write_text(
            json.dumps({"embed": [4, 1], "result_norm": [4, 1]}))
        r = run_traces(clean, ref2)
        check("compare_traces: missing reference stage exits 1",
              r.returncode == 1 and "MISSING" in r.stdout,
              f"rc={r.returncode}")

        # --- G001 (cycle-3): the expected layer set comes from the
        # reference manifest; max_abs, whole-tensor first values and
        # shape gate the verdict; first lists must be full length;
        # duplicate stage lines refuse by name. ---
        def layer_ref(name, stems):
            d = td / name
            d.mkdir()
            man = {}
            for s in stems:
                np.array([1, 2, 3, 4], dtype="<f4").tofile(d / f"{s}.bin")
                man[s] = [4, 1]
            (d / "manifest.json").write_text(json.dumps(man))
            return d

        refL = layer_ref("refL", ["embed", "L00_out", "L01_out"])
        trunc = td / "trunc.txt"
        trunc.write_text(trace_line("embed", [1, 2, 3, 4]) + "\n"
                         + trace_line("layer.0.out", [1, 2, 3, 4]) + "\n")
        r = run_traces(trunc, refL)
        check("compare_traces: truncated layer set exits 1 naming MISSING layer.1.out",
              r.returncode == 1 and "MISSING" in r.stdout
              and "layer.1.out" in r.stdout, f"rc={r.returncode}")

        refM = layer_ref("refM", ["embed", "L00_out", "L01_out", "L02_out"])
        mid = td / "mid.txt"
        mid.write_text(trace_line("embed", [1, 2, 3, 4]) + "\n"
                       + trace_line("layer.0.out", [1, 2, 3, 4]) + "\n"
                       + trace_line("layer.2.out", [1, 2, 3, 4]) + "\n")
        r = run_traces(mid, refM)
        check("compare_traces: missing middle layer exits 1",
              r.returncode == 1 and "layer.1.out" in r.stdout,
              f"rc={r.returncode}")

        refNC = layer_ref("refNC", ["embed", "L00_out", "L02_out"])
        r = run_traces(clean, refNC)
        check("compare_traces: non-contiguous reference exits 1 with trace_parse_error",
              r.returncode == 1 and "trace_parse_error" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")

        dup = td / "dup.txt"
        dup.write_text(trace_line("embed", [1, 2, 3, 4]) + "\n"
                       + trace_line("embed", [1, 2, 3, 4]) + "\n")
        r = run_traces(dup, ref)
        check("compare_traces: duplicate stage exits 1 naming the duplicate",
              r.returncode == 1 and "trace_parse_error" in r.stderr
              and "duplicate" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")

        emptyf = td / "emptyf.txt"
        emptyf.write_text(trace_line2("embed", [], []) + "\n")
        r = run_traces(emptyf, ref)
        check("compare_traces: empty first lists are DIVERGENT and exit 1",
              r.returncode == 1 and "DIVERGENT" in r.stdout,
              f"rc={r.returncode}")

        ref8 = td / "ref8"
        ref8.mkdir()
        np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype="<f4").tofile(ref8 / "embed.bin")
        (ref8 / "manifest.json").write_text(json.dumps({"embed": [8, 1]}))
        short = td / "short.txt"
        short.write_text(trace_line2(
            "embed", [1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3],
            rows=1, cols=8, n=8, mean=4.5, var=5.25, max_abs=8.0,
            last_mean=4.5, last_var=5.25, last_max_abs=8.0) + "\n")
        r = run_traces(short, ref8)
        check("compare_traces: 3-of-8 last_first exits 1",
              r.returncode == 1 and "DIVERGENT" in r.stdout,
              f"rc={r.returncode}")

        mxo = td / "mxo.txt"
        mxo.write_text(trace_line2("embed", [1, 2, 3, 4], [1, 2, 3, 4],
                                   max_abs=999.0) + "\n")
        r = run_traces(mxo, ref)
        check("compare_traces: max_abs-only divergence exits 1",
              r.returncode == 1 and "DIVERGENT" in r.stdout,
              f"rc={r.returncode}")

        wfo = td / "wfo.txt"
        wfo.write_text(trace_line2("embed", [999, 2, 3, 4], [1, 2, 3, 4]) + "\n")
        r = run_traces(wfo, ref)
        check("compare_traces: whole-first-only divergence exits 1",
              r.returncode == 1 and "DIVERGENT" in r.stdout,
              f"rc={r.returncode}")

        shp = td / "shp.txt"
        shp.write_text(trace_line2("embed", [1, 2, 3, 4], [1, 2, 3, 4],
                                   rows=2, cols=2) + "\n")
        r = run_traces(shp, ref)
        check("compare_traces: rows/cols mismatch exits 1",
              r.returncode == 1 and "DIVERGENT" in r.stdout,
              f"rc={r.returncode}")

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        golden = td / "golden.jsonl"
        cand = td / "cand.jsonl"
        rec = {"id": "p1", "prompt": "hi", "prompt_token_ids": [1],
               "completion_token_ids": [2], "completion_text": "yo",
               "ended_with_eos": True}
        golden.write_text(json.dumps(rec) + "\n")
        cand.write_text(json.dumps(rec) + "\n")

        def run_compare(g, c):
            return subprocess.run(
                [sys.executable, str(HERE.parent / "compare.py"), str(g), str(c)],
                capture_output=True, text=True)

        r = run_compare(golden, cand)
        check("compare.py: identical pair exits 0", r.returncode == 0,
              f"rc={r.returncode}")

        # An empty golden fixture certifies nothing: 0/0 is not a pass.
        empty = td / "empty.jsonl"
        empty.write_text("")
        r = run_compare(empty, cand)
        check("compare.py: empty golden fixture exits 1",
              r.returncode == 1 and "golden_empty_fixture" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")

        # Identity is required: a golden meta carrying identity fields
        # refuses a candidate with no meta, and one omitting a field.
        meta = {"meta": {"model_file": "m.gguf", "model_sha256": "abc",
                         "prompts_sha256": "def"}}
        gmeta = td / "golden_meta.jsonl"
        gmeta.write_text(json.dumps(meta) + "\n" + json.dumps(rec) + "\n")
        r = run_compare(gmeta, cand)
        check("compare.py: no-meta candidate exits 1",
              r.returncode == 1 and "candidate_meta_missing" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")
        partial = td / "cand_partial.jsonl"
        partial.write_text(json.dumps({"meta": {"model_file": "m.gguf"}})
                           + "\n" + json.dumps(rec) + "\n")
        r = run_compare(gmeta, partial)
        check("compare.py: partial-meta candidate exits 1 naming fields",
              r.returncode == 1 and "candidate_meta_partial" in r.stderr
              and "model_sha256" in r.stderr and "prompts_sha256" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:120]}")
        full = td / "cand_full.jsonl"
        full.write_text(json.dumps(meta) + "\n" + json.dumps(rec) + "\n")
        r = run_compare(gmeta, full)
        check("compare.py: full-meta matching candidate exits 0",
              r.returncode == 0, f"rc={r.returncode}")

        # Records the golden set never asked for refuse certification.
        extra_rec = dict(rec, id="p_extra")
        extra = td / "cand_extra.jsonl"
        extra.write_text(json.dumps(rec) + "\n" + json.dumps(extra_rec) + "\n")
        r = run_compare(golden, extra)
        check("compare.py: candidate with an extra record exits 1",
              r.returncode == 1 and "not in golden" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:80]}")

        # Malformed records refuse by name, never a traceback.
        noid = td / "cand_noid.jsonl"
        noid.write_text(json.dumps({"prompt": "hi"}) + "\n")
        r = run_compare(golden, noid)
        check("compare.py: record without id exits 1 naming the line",
              r.returncode == 1 and "refusing to certify:" in r.stderr
              and "has no 'id'" in r.stderr and "Traceback" not in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:100]}")
        nofield = dict(rec)
        del nofield["completion_token_ids"]
        badfield = td / "cand_badfield.jsonl"
        badfield.write_text(json.dumps(nofield) + "\n")
        r = run_compare(golden, badfield)
        check("compare.py: record missing a field exits 1 naming it",
              r.returncode == 1 and "completion_token_ids" in r.stderr
              and "Traceback" not in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:100]}")
        badjson = td / "cand_badjson.jsonl"
        badjson.write_text("{not json\n")
        r = run_compare(golden, badjson)
        check("compare.py: invalid JSON exits 1 without a traceback",
              r.returncode == 1 and "not valid JSON" in r.stderr
              and "Traceback" not in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:100]}")

        # G165 (cycle-3): flags are parsed explicitly. An unknown
        # flag is a usage error (exit 2), never a silent downgrade
        # of --strict to a plain run.
        def run_compare_args(g, c, *flags):
            return subprocess.run(
                [sys.executable, str(HERE.parent / "compare.py"),
                 str(g), str(c), *flags],
                capture_output=True, text=True)

        r = run_compare_args(golden, cand, "--strictt")
        check("compare.py: unknown flag --strictt exits 2",
              r.returncode == 2, f"rc={r.returncode}")

        # --strict fails a text-identical pair that plain mode passes.
        textc = td / "cand_text.jsonl"
        trec = dict(rec, completion_token_ids=[3])
        textc.write_text(json.dumps(trec) + "\n")
        r = run_compare(golden, textc)
        check("compare.py: text-identical pair exits 0 without --strict",
              r.returncode == 0, f"rc={r.returncode}")
        r = run_compare_args(golden, textc, "--strict")
        check("compare.py: text-identical pair exits 1 with --strict",
              r.returncode == 1, f"rc={r.returncode}")

        # Meta is accepted only as the first non-empty line, once.
        twometa = td / "cand_twometa.jsonl"
        twometa.write_text(json.dumps(meta) + "\n" + json.dumps(meta)
                           + "\n" + json.dumps(rec) + "\n")
        r = run_compare(gmeta, twometa)
        check("compare.py: two meta lines exit 1",
              r.returncode == 1 and "second meta record" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:100]}")
        latemeta = td / "cand_latemeta.jsonl"
        latemeta.write_text(json.dumps(rec) + "\n" + json.dumps(meta) + "\n")
        r = run_compare(gmeta, latemeta)
        check("compare.py: meta after a record exits 1",
              r.returncode == 1 and "first" in r.stderr
              and "meta record" in r.stderr,
              f"rc={r.returncode} err={r.stderr.strip()[:100]}")

    spec = importlib.util.spec_from_file_location("compare_layers", HERE / "compare_layers.py")
    cl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cl)
    zeros = np.zeros((2, 4))
    live = np.full((2, 4), 0.05)
    check("compare_layers stats: dead vs live cosine is 0.0",
          cl.stats(zeros, live)[2] == 0.0, f"cos={cl.stats(zeros, live)[2]}")
    check("compare_layers stats: live vs dead cosine is 0.0",
          cl.stats(live, zeros)[2] == 0.0)
    check("compare_layers stats: both dead cosine is 1.0",
          cl.stats(zeros, zeros)[2] == 1.0)
    check("compare_layers stats: identical live cosine is 1.0",
          abs(cl.stats(live, live)[2] - 1.0) < 1e-12,
          f"cos={cl.stats(live, live)[2]}")

    # G003 (cycle-3): non-finite values fail closed. NaN or Inf on
    # either side must yield the divergent sentinel, never a match.
    nan_t = np.array([[np.nan, 1.0]], dtype=np.float64)
    inf_t = np.array([[np.inf, 1.0]], dtype=np.float64)
    plain = np.array([[0.0, 1.0]], dtype=np.float64)
    for nm, x, y in (("NaN vs live", nan_t, plain),
                     ("live vs NaN", plain, nan_t),
                     ("NaN vs NaN", nan_t, nan_t),
                     ("Inf vs live", inf_t, plain)):
        mx, mean, cos = cl.stats(x, y)
        check(f"compare_layers stats: {nm} is divergent",
              mx == float("inf") and cos == 0.0,
              f"mx={mx} cos={cos}")

    # G166 (cycle-3): fork_margins' margin is the winner's gap over
    # the best other token, never negative; the golden token's gap
    # to the winner is reported separately.
    spec = importlib.util.spec_from_file_location(
        "fork_margins", HERE / "fork_margins.py")
    fm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fm)

    def tops(*pairs):
        return [{"id": i, "logprob": lp} for i, lp in pairs]

    rep = fm.margin_report(tops((10, -0.5), (20, -3.5), (30, -4.0)), 20)
    check("fork_margins: golden second by 3.0 gives margin 3.000 EXCEEDS",
          abs(rep["margin"] - 3.0) < 1e-9 and rep["verdict"] == "EXCEEDS"
          and abs(rep["golden_gap"] - (-3.0)) < 1e-9,
          f"margin={rep['margin']} gap={rep['golden_gap']}")
    rep = fm.margin_report(tops((10, -0.5), (20, -0.6)), 20)
    check("fork_margins: near-tie margin 0.100 is within the band",
          abs(rep["margin"] - 0.1) < 1e-9 and rep["verdict"] == "within",
          f"margin={rep['margin']}")
    rep = fm.margin_report(tops((20, -0.5), (10, -4.0)), 20)
    check("fork_margins: golden-is-winner margin unchanged at 3.500",
          abs(rep["margin"] - 3.5) < 1e-9 and rep["golden_gap"] == 0.0,
          f"margin={rep['margin']}")
    rep = fm.margin_report(tops((10, -0.5), (30, -1.0)), 99)
    check("fork_margins: golden outside top-5 keeps winner margin, gap unmeasurable",
          abs(rep["margin"] - 0.5) < 1e-9 and rep["golden_gap"] is None,
          f"margin={rep['margin']}")

    # G184 (cycle-3): compare_probs.py checks the Glimmer top-5
    # fixture shape: top-5 ids exact and in order, sampled_token_id
    # exact, probabilities within PROB_TOL.
    top5_fixture = (HERE.parent / "fixtures"
                    / "Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.top5.jsonl")
    top5_lines = top5_fixture.read_text().splitlines()

    def run_probs(g, c):
        return subprocess.run(
            [sys.executable, str(HERE.parent / "compare_probs.py"),
             str(g), str(c)],
            capture_output=True, text=True)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        same = td / "same.top5.jsonl"
        same.write_text("\n".join(top5_lines) + "\n")
        r = run_probs(top5_fixture, same)
        check("compare_probs: fixture against itself exits 0",
              r.returncode == 0, f"rc={r.returncode} out={r.stdout[-120:]}")

        shifted = [json.loads(l) for l in top5_lines]
        for obj in shifted:
            if obj.get("id") == "factual_capital":
                obj["top5"][0]["prob"] += 0.05
        sh = td / "shifted.top5.jsonl"
        sh.write_text("\n".join(json.dumps(o) for o in shifted) + "\n")
        r = run_probs(top5_fixture, sh)
        check("compare_probs: top-1 prob shifted +0.05 exits 1 naming factual_capital",
              r.returncode == 1 and "factual_capital" in r.stdout
              and "top5[0].prob" in r.stdout,
              f"rc={r.returncode} out={r.stdout.strip()[:160]}")

        swapped = [json.loads(l) for l in top5_lines]
        for obj in swapped:
            if obj.get("id") == "factual_capital":
                obj["top5"][0], obj["top5"][1] = obj["top5"][1], obj["top5"][0]
        sw = td / "swapped.top5.jsonl"
        sw.write_text("\n".join(json.dumps(o) for o in swapped) + "\n")
        r = run_probs(top5_fixture, sw)
        check("compare_probs: two top-5 ids swapped exits 1",
              r.returncode == 1 and "factual_capital" in r.stdout,
              f"rc={r.returncode} out={r.stdout.strip()[:160]}")

    print(f"\n{len(FAILURES)} failure(s)" if FAILURES else "\nall cases passed")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
