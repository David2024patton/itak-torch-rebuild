#!/usr/bin/env python3
"""Diff an engine's first-token top-5 probabilities against the
llama.cpp golden top-5 fixture (gen_first_token_probs.py output).

Usage:
    compare_probs.py GOLDEN_TOP5.jsonl CANDIDATE_TOP5.jsonl

Both files are JSONL in the top-5 fixture shape: an optional first
line {"meta": {...}} followed by one record per prompt:

    {"id": ..., "prompt": ..., "prompt_token_ids": [...],
     "sampled_token_id": ...,
     "top5": [{"id": ..., "text": ..., "prob": ...}, ...]}

Meta identity is enforced exactly as compare.py enforces it: when
the golden meta carries model_sha256 or prompts_sha256, the
candidate meta must carry the same fields with the same values; a
missing, partial, or mismatching candidate meta is refused
(exit 1) before any prompt is compared. Meta is accepted only as
the first non-empty line, exactly once. Duplicate prompt ids are
refused.

Per prompt the candidate passes when its top-5 token ids match
the golden's exactly and in order, its sampled_token_id matches,
and every probability agrees within PROB_TOL. Exit code is 0 only
when every prompt passes; otherwise 1, with the first failing
prompt and field named.

Standard library only, so this runs anywhere python3 does.
"""

import json
import sys


# The T-9.3 first-token residue band measured on the Glimmer
# fixture is +/-0.0291 per position (TODO T-9.3, closed
# 2026-11-05); the pass/fail tolerance is that band rounded up.
PROB_TOL = 0.03

REQUIRED_RECORD_FIELDS = ("prompt", "prompt_token_ids", "sampled_token_id", "top5")
META_IDENTITY_FIELDS = ("model_file", "model_sha256", "prompts_sha256")


def load_records(path):
    meta = None
    records = {}
    order = []
    seen_line = False
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}: record on line {n} is not valid JSON: {e}") from e
            if "meta" in obj and "id" not in obj:
                if meta is not None:
                    raise ValueError(
                        f"{path}: second meta record on line {n}; a file "
                        f"carries exactly one meta record"
                    )
                if seen_line:
                    raise ValueError(
                        f"{path}: meta record on line {n} is not the first "
                        f"line; meta is accepted only as the first "
                        f"non-empty line of the file"
                    )
                meta = obj["meta"]
                seen_line = True
                continue
            seen_line = True
            if "id" not in obj:
                raise ValueError(f"{path}: record on line {n} has no 'id'")
            pid = obj["id"]
            for field in REQUIRED_RECORD_FIELDS:
                if field not in obj:
                    raise ValueError(
                        f"{path}: record {pid!r} on line {n} is missing "
                        f"required field {field!r}"
                    )
            if pid in records:
                raise ValueError(
                    f"{path}: duplicate prompt id {pid!r}; refusing to "
                    f"certify a file whose records overwrite each other"
                )
            records[pid] = obj
            order.append(pid)
    return meta, records, order


def check_meta(golden_path, golden_meta, cand_meta):
    """Return a refusal message, or None when identity checks pass."""
    if golden_meta is not None:
        if cand_meta is None:
            return (
                "refusing to certify: candidate_meta_missing: the golden "
                "fixture carries identity fields "
                f"({', '.join(f for f in META_IDENTITY_FIELDS if f in golden_meta)}) "
                "but the candidate has no meta record; model and prompt-set "
                "identity cannot be verified"
            )
        missing = [
            field
            for field in META_IDENTITY_FIELDS
            if field in golden_meta and field not in cand_meta
        ]
        if missing:
            return (
                "refusing to certify: candidate_meta_partial: candidate meta "
                f"omits identity field(s) the golden fixture carries: "
                f"{', '.join(missing)}; partial identity is not identity"
            )
        mismatched = [
            field
            for field in META_IDENTITY_FIELDS
            if field in golden_meta and field in cand_meta
            and golden_meta[field] != cand_meta[field]
        ]
        if mismatched:
            detail = ", ".join(
                f"{field}: golden {golden_meta[field]!r} vs candidate {cand_meta[field]!r}"
                for field in mismatched
            )
            return (
                f"refusing to certify: candidate meta does not match the "
                f"golden fixture ({detail}); the candidate was not produced "
                f"for this model and prompt set"
            )
    elif cand_meta is None:
        print(
            "warning: neither file carries a meta record; model and "
            "prompt-set identity cannot be verified",
            file=sys.stderr,
        )
    return None


def first_failure(g, c):
    """Return a description of the first failing field, or None."""
    if c.get("prompt_token_ids") != g["prompt_token_ids"]:
        return "prompt_token_ids differ from the golden record"
    if c.get("sampled_token_id") != g["sampled_token_id"]:
        return (
            f"sampled_token_id {c.get('sampled_token_id')} "
            f"!= golden {g['sampled_token_id']}"
        )
    gt, ct = g["top5"], c["top5"]
    if len(ct) != len(gt):
        return f"top5 carries {len(ct)} entries, golden carries {len(gt)}"
    for i, (ge, ce) in enumerate(zip(gt, ct)):
        if ce.get("id") != ge["id"]:
            return f"top5[{i}].id {ce.get('id')} != golden {ge['id']}"
        diff = abs(float(ce["prob"]) - float(ge["prob"]))
        if diff > PROB_TOL:
            return (
                f"top5[{i}].prob {ce['prob']} vs golden {ge['prob']} "
                f"(diff {diff:.6f} > PROB_TOL {PROB_TOL})"
            )
    return None


def main(argv):
    args = []
    for a in argv[1:]:
        if a.startswith("--"):
            print(f"compare_probs.py: unknown flag {a!r}", file=sys.stderr)
            print(__doc__)
            return 2
        args.append(a)
    if len(args) != 2:
        print(__doc__)
        return 2
    golden_path, cand_path = args
    try:
        golden_meta, golden, order = load_records(golden_path)
        cand_meta, cand, _ = load_records(cand_path)
    except ValueError as e:
        print(f"refusing to certify: {e}", file=sys.stderr)
        return 1

    if not order:
        print(
            f"refusing to certify: golden_empty_fixture: {golden_path} "
            f"carries zero prompt records; an empty fixture certifies "
            f"nothing (0/0 is not a pass)",
            file=sys.stderr,
        )
        return 1

    refusal = check_meta(golden_path, golden_meta, cand_meta)
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 1

    failures = 0
    for pid in order:
        c = cand.get(pid)
        if c is None:
            failures += 1
            print(f"{pid}: missing (no candidate record)")
            continue
        fail = first_failure(golden[pid], c)
        if fail is None:
            print(f"{pid}: match")
        else:
            failures += 1
            print(f"{pid}: FAIL {fail}")

    extra = [pid for pid in cand if pid not in golden]
    if extra:
        print(f"refusing to certify: candidate has {len(extra)} record(s) not in golden: {', '.join(extra)}", file=sys.stderr)
        return 1

    print(f"summary: {len(order) - failures}/{len(order)} prompts match "
          f"(PROB_TOL {PROB_TOL})")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
