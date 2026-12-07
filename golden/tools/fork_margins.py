#!/usr/bin/env python3
"""Fork-margin probe for a golden candidate (one-off analysis tool).

For every prompt where the candidate's completion diverges from the
golden fixture, find the first divergent index k, then ask llama.cpp
itself (throwaway CPU llama-server, same flags as gen_golden.py) for
the top-5 probabilities at that exact position, feeding the golden
prefix (prompt ids + golden completion ids before k) as token ids.

The reported margin is llama.cpp's own logit gap at the fork:
ln(p_winner) - ln(p_best_other). Greedy forks on margins smaller
than the cross-engine logit noise band are coin flips, not math
errors. The band referenced is the one RESULTS-layer-diff-qwen.md
measured on Qwen2.5-1.5B (up to ~0.78 logits); it was NOT measured
on the model probed here, and this script says so in its output.

The probe requests pre-sampling probabilities
(post_sampling_probs=false, as gen_first_token_probs.py does). A
response with no top_logprobs, or a winner logprob of exactly 0.0
(the one-hot signature of post-sampling probabilities), raises
instead of recording margins from an artifact.

Usage:
    fork_margins.py --golden <fixture.jsonl> --candidate <cand.jsonl>
                    --model <file.gguf>
                    [--bin-dir /home/server/llama.cpp/build-vulkan2/bin]
                    [--port 18931]

Standard library only.
"""

import argparse
import json
import math
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

QWEN_BAND = 0.78  # logits, cross-engine noise max measured on Qwen2.5


def load_records(path):
    records, order = {}, []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "meta" in obj and "id" not in obj:
                continue
            if obj["id"] in records:
                raise RuntimeError(
                    f"duplicate prompt id {obj['id']!r} in {path}")
            records[obj["id"]] = obj
            order.append(obj["id"])
    return records, order


def margin_report(tops, g_id):
    """Margin arithmetic for one fork, separated from the server
    plumbing so it is unit-testable on fabricated tops.

    The reported margin is the winner's gap over the best other
    token: tops[0] minus the best logprob among the remaining
    entries. It is never negative. (The pre-fix code measured the
    golden token against the best token that was not the golden
    token, which goes negative whenever the golden token is not
    llama.cpp's winner and calls the result a "winner margin".)
    The golden token's own gap to the winner is reported
    separately, and is not measurable when the golden token is
    outside the returned top list."""
    win = tops[0]
    others = [p for p in tops if p["id"] != win["id"]]
    margin = win["logprob"] - others[0]["logprob"] if others else None
    by_id = {p["id"]: p["logprob"] for p in tops}
    golden_gap = by_id[g_id] - win["logprob"] if g_id in by_id else None
    return {
        "winner_id": win["id"],
        "winner_logprob": win["logprob"],
        "margin": margin,
        "verdict": None if margin is None
                   else ("within" if margin < QWEN_BAND else "EXCEEDS"),
        "golden_gap": golden_gap,
        "by_id": by_id,
    }


def first_divergence(g_ids, c_ids):
    n = min(len(g_ids), len(c_ids))
    for i in range(n):
        if g_ids[i] != c_ids[i]:
            return i
    if len(g_ids) != len(c_ids):
        return n
    return None


def wait_health(port, proc, log_path):
    url = f"http://127.0.0.1:{port}/health"
    for _ in range(120):
        if proc.poll() is not None:
            tail = Path(log_path).read_text(errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited early; log tail:\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("llama-server did not become healthy in 60 s")


def top_probs(port, prefix_ids, n_probs=5):
    body = json.dumps({
        "prompt": prefix_ids,
        "n_predict": 1,
        "temperature": 0,
        "seed": 42,
        "n_probs": n_probs,
        "cache_prompt": False,
        # Pre-sampling probabilities, exactly as gen_first_token_probs.py
        # requests: without this flag the server reports post-sampling
        # probabilities, which at temperature 0 collapse to a one-hot
        # (winner logprob exactly 0.0) and make every margin an artifact.
        "post_sampling_probs": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=body, headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        resp = json.loads(r.read().decode("utf-8"))
    if resp["tokens_evaluated"] != len(prefix_ids):
        raise RuntimeError(
            f"prefix length mismatch: server evaluated "
            f"{resp['tokens_evaluated']}, probe fed {len(prefix_ids)}")
    steps = resp["completion_probabilities"]
    if len(steps) != 1:
        raise RuntimeError(f"expected exactly 1 step, got {len(steps)}")
    return steps[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", required=True, type=Path)
    ap.add_argument("--candidate", required=True, type=Path)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--bin-dir", type=Path,
                    default=Path("/home/server/llama.cpp/build-vulkan2/bin"))
    ap.add_argument("--port", type=int, default=18931)
    args = ap.parse_args()

    golden, order = load_records(args.golden)
    cand, _ = load_records(args.candidate)

    forks = []
    for pid in order:
        g, c = golden[pid], cand.get(pid)
        if c is None:
            print(f"{pid}: MISSING in candidate, skipped")
            continue
        if g["prompt_token_ids"] != c.get("prompt_token_ids"):
            print(f"{pid}: prompt ids differ, fork probe not meaningful, skipped")
            continue
        k = first_divergence(g["completion_token_ids"],
                             c["completion_token_ids"])
        if k is None:
            continue
        g_id = g["completion_token_ids"][k] if k < len(g["completion_token_ids"]) else None
        c_id = c["completion_token_ids"][k] if k < len(c["completion_token_ids"]) else None
        prefix = g["prompt_token_ids"] + g["completion_token_ids"][:k]
        forks.append((pid, k, g_id, c_id, prefix))

    if not forks:
        print("no divergent prompts to probe")
        return 0

    import tempfile
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as log:
        log_path = log.name
    proc = subprocess.Popen(
        [str(args.bin_dir / "llama-server"), "-m", str(args.model),
         "-ngl", "0", "-c", "512", "-t", "8",
         "--host", "127.0.0.1", "--port", str(args.port)],
        stdout=open(log_path, "ab"), stderr=subprocess.STDOUT,
    )
    try:
        wait_health(args.port, proc, log_path)
        print(f"probing {len(forks)} fork(s); band reference: {QWEN_BAND} "
              f"logits (measured on Qwen2.5-1.5B, not this model)")
        for pid, k, g_id, c_id, prefix in forks:
            step = top_probs(args.port, prefix)
            # This llama.cpp build returns per-step "top_logprobs":
            # [{id, token, bytes, logprob}], already in logit units.
            # An absent list means the server did not report
            # probabilities at all; a winner logprob of exactly 0.0 is
            # the one-hot signature of post-sampling probabilities.
            # Either way the margins would be artifacts: refuse loudly
            # instead of recording them.
            tops = step.get("top_logprobs")
            if not tops:
                raise RuntimeError(
                    f"{pid}: server returned no top_logprobs for the fork "
                    f"at {k}; margins are not measurable from this response")
            win = tops[0]
            if win["logprob"] == 0.0:
                raise RuntimeError(
                    f"{pid}: winner logprob is exactly 0.0 at the fork at "
                    f"{k}; the response carries post-sampling (one-hot) "
                    f"probabilities, so margins measured from it would be "
                    f"artifacts")
            rep = margin_report(tops, g_id)
            by_id = rep["by_id"]
            lp_win = by_id.get(g_id)
            line = f"{pid}: fork at {k}, golden {g_id} vs candidate {c_id}"
            if win["id"] != g_id:
                line += (f"; NOTE llama.cpp top-1 here is {win['id']} "
                         f"(logprob={win['logprob']:.3f}), "
                         f"not the fixture winner")
            if rep["margin"] is not None:
                line += (f"; llama.cpp winner margin = {rep['margin']:.3f} "
                         f"logits -> {rep['verdict']} the {QWEN_BAND} band")
            else:
                line += "; winner margin not measurable (single returned token)"
            if rep["golden_gap"] is not None:
                line += (f"; golden-vs-winner gap = "
                         f"{rep['golden_gap']:.3f} logits")
            else:
                line += ("; golden token outside llama.cpp top-5, "
                         "golden gap not measurable")
            if c_id in by_id and lp_win is not None:
                gap = lp_win - by_id[c_id]
                line += f"; winner-vs-candidate gap = {gap:.3f} logits"
            elif c_id is not None:
                line += "; candidate token outside llama.cpp top-5"
            print(line)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return 0


if __name__ == "__main__":
    sys.exit(main())
