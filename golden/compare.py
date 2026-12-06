#!/usr/bin/env python3
"""Diff an engine's generation output against llama.cpp golden fixtures.

Usage:
    compare.py GOLDEN.jsonl CANDIDATE.jsonl [--strict]

Both files are JSONL in the golden fixture shape written by gen_golden.py:
an optional first line {"meta": {...}} followed by one record per prompt:

    {"id": ..., "prompt": ...,
     "prompt_token_ids": [...],
     "completion_token_ids": [...],
     "completion_text": "..."}

Before any prompt is compared, the two files' meta records are checked
against each other: when the golden meta carries any of model_file,
model_sha256, or prompts_sha256, the candidate meta must carry the same
fields with the same values. A candidate with no meta record at all, or
one omitting an identity field the golden fixture carries, is refused
(exit 1) without comparing prompts: partial identity is not identity.
Duplicate prompt ids in either file are
refused: a record that silently overwrites another can certify a run
that was never compared.

Per prompt the verdict is one of:

    token-identical   completion token ids match the golden ids exactly
    text-identical    ids differ but the completion text matches exactly
    divergent         neither matches; the first divergence is reported
                      in token space (index, golden id vs candidate id)
                      and in text space (character offset). A prompt
                      whose text or prompt_token_ids differ from the
                      golden record, or whose ended_with_eos flag
                      differs, is divergent by definition: the candidate
                      did not answer the golden prompt.
    missing           the candidate has no record for this prompt

Exit code is 0 when every prompt is token-identical or text-identical,
1 otherwise. With --strict, text-identical also fails: verified text
(TODO T-9.4) means token-identical at temperature 0.

Standard library only, so this runs anywhere python3 does.
"""

import json
import sys


REQUIRED_RECORD_FIELDS = (
    "prompt",
    "prompt_token_ids",
    "completion_token_ids",
    "completion_text",
    "ended_with_eos",
)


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


META_IDENTITY_FIELDS = ("model_file", "model_sha256", "prompts_sha256")


def meta_mismatches(golden_meta, cand_meta):
    """Identity fields both metas carry whose values differ."""
    out = []
    for field in META_IDENTITY_FIELDS:
        if field in golden_meta and field in cand_meta:
            if golden_meta[field] != cand_meta[field]:
                out.append(field)
    return out


def first_token_divergence(golden_ids, cand_ids):
    """Return (index, golden_id_or_None, cand_id_or_None) of first mismatch."""
    n = min(len(golden_ids), len(cand_ids))
    for i in range(n):
        if golden_ids[i] != cand_ids[i]:
            return i, golden_ids[i], cand_ids[i]
    if len(golden_ids) != len(cand_ids):
        g = golden_ids[n] if n < len(golden_ids) else None
        c = cand_ids[n] if n < len(cand_ids) else None
        return n, g, c
    return None


def first_text_divergence(golden_text, cand_text):
    n = min(len(golden_text), len(cand_text))
    for i in range(n):
        if golden_text[i] != cand_text[i]:
            return i
    if len(golden_text) != len(cand_text):
        return n
    return None


def fmt_tok(t):
    return "EOS/end" if t is None else str(t)


def main(argv):
    strict = False
    args = []
    for a in argv[1:]:
        if a == "--strict":
            strict = True
        elif a.startswith("--"):
            print(f"compare.py: unknown flag {a!r}", file=sys.stderr)
            print(__doc__)
            return 2
        else:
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

    if golden_meta is not None:
        if cand_meta is None:
            print(
                "refusing to certify: candidate_meta_missing: the golden "
                "fixture carries identity fields "
                f"({', '.join(f for f in META_IDENTITY_FIELDS if f in golden_meta)}) "
                "but the candidate has no meta record; model and prompt-set "
                "identity cannot be verified",
                file=sys.stderr,
            )
            return 1
        missing = [
            field
            for field in META_IDENTITY_FIELDS
            if field in golden_meta and field not in cand_meta
        ]
        if missing:
            print(
                "refusing to certify: candidate_meta_partial: candidate meta "
                f"omits identity field(s) the golden fixture carries: "
                f"{', '.join(missing)}; partial identity is not identity",
                file=sys.stderr,
            )
            return 1
        mismatched = meta_mismatches(golden_meta, cand_meta)
        if mismatched:
            detail = ", ".join(
                f"{field}: golden {golden_meta[field]!r} vs candidate {cand_meta[field]!r}"
                for field in mismatched
            )
            print(
                f"refusing to certify: candidate meta does not match the golden "
                f"fixture ({detail}); the candidate was not produced for this "
                f"model and prompt set",
                file=sys.stderr,
            )
            return 1
    elif cand_meta is None:
        print(
            "warning: neither file carries a meta record; model and "
            "prompt-set identity cannot be verified",
            file=sys.stderr,
        )

    counts = {"token-identical": 0, "text-identical": 0, "divergent": 0, "missing": 0}
    for pid in order:
        g = golden[pid]
        c = cand.get(pid)
        if c is None:
            counts["missing"] += 1
            print(f"{pid}: missing (no candidate record)")
            continue

        notes = []
        prompt_mismatch = False
        if c.get("prompt") != g.get("prompt"):
            prompt_mismatch = True
            notes.append("prompt text differs from the golden record")
        if c.get("prompt_token_ids") != g["prompt_token_ids"]:
            prompt_mismatch = True
            div = first_token_divergence(g["prompt_token_ids"], c.get("prompt_token_ids", []))
            notes.append(
                f"prompt tokenization differs at index {div[0]} "
                f"(golden {fmt_tok(div[1])} vs candidate {fmt_tok(div[2])})"
            )
        eos_mismatch = c.get("ended_with_eos") != g.get("ended_with_eos")
        if eos_mismatch:
            notes.append(
                f"ended_with_eos differs (golden {g.get('ended_with_eos')} "
                f"vs candidate {c.get('ended_with_eos')})"
            )

        g_ids, c_ids = g["completion_token_ids"], c["completion_token_ids"]
        if prompt_mismatch or eos_mismatch:
            verdict = "divergent"
            div = first_token_divergence(g_ids, c_ids)
            if div is not None:
                notes.append(
                    f"first token divergence at index {div[0]} "
                    f"(golden {fmt_tok(div[1])} vs candidate {fmt_tok(div[2])})"
                )
        elif g_ids == c_ids:
            verdict = "token-identical"
        elif g["completion_text"] == c["completion_text"]:
            verdict = "text-identical"
            div = first_token_divergence(g_ids, c_ids)
            notes.append(
                f"first token divergence at index {div[0]} "
                f"(golden {fmt_tok(div[1])} vs candidate {fmt_tok(div[2])}), text still identical"
            )
        else:
            verdict = "divergent"
            div = first_token_divergence(g_ids, c_ids)
            if div is not None:
                notes.append(
                    f"first token divergence at index {div[0]} "
                    f"(golden {fmt_tok(div[1])} vs candidate {fmt_tok(div[2])})"
                )
            tdiv = first_text_divergence(g["completion_text"], c["completion_text"])
            if tdiv is not None:
                g_ctx = g["completion_text"][max(0, tdiv - 20):tdiv + 20]
                c_ctx = c["completion_text"][max(0, tdiv - 20):tdiv + 20]
                notes.append(f"first text divergence at char {tdiv}: golden ...{g_ctx!r} vs candidate ...{c_ctx!r}")

        counts[verdict] += 1
        suffix = "; ".join(notes)
        print(f"{pid}: {verdict}" + (f" ({suffix})" if suffix else ""))

    extra = [pid for pid in cand if pid not in golden]
    if extra:
        print(f"refusing to certify: candidate has {len(extra)} record(s) not in golden: {', '.join(extra)}", file=sys.stderr)
        return 1

    total = len(order)
    print(
        f"summary: {counts['token-identical']}/{total} token-identical, "
        f"{counts['text-identical']} text-identical, "
        f"{counts['divergent']} divergent, {counts['missing']} missing"
    )
    ok = counts["divergent"] == 0 and counts["missing"] == 0
    if strict:
        ok = ok and counts["text-identical"] == 0
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
