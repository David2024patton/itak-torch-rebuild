# Mojo engine wave H1: loader hardening past the field standard (2026-11-29)

Base: mojo-max-engine at 88602db. Lane: lane/h1-loader-hardening,
host-built only (no card, no server contact). Scope: queue brief
Lane H1 in ~/workspace/lanes/QUEUE-2026-11-29.md, sourced from the
every-engine teardown's "Where the field can be beaten", move 1.

## Audit summary

The parser (mojo-engine/src/gguf/loader.mojo) was audited end to
end against the llama.cpp / candle discipline: every length is
checked against the file before it is trusted, every count is
range-checked before it sizes an allocation, and every failure
is a named gguf_* refusal. Most of that discipline was already
present (buffered reader with per-read bounds, u64-to-Int length
cap, element-product overflow check, duplicate tensor names,
tensor data ranges vs file length, alignment power-of-two
range). The audit found four real gaps and one ordering defect;
all five are fixed and proven below.

## What was built (one feature per commit)

1. **Byte-length overflow refusal + overflow-safe tensor bounds**
   (7cf67e2). ggml_byte_len multiplied (elements / block) by
   block bytes with no overflow check: an F32 tensor claiming
   2^61 elements needs 2^63 bytes, which wrapped past the
   file-bounds check into a length the staged reader would have
   served as empty. ggml_byte_len now returns -1 on overflow,
   the new ggml_byte_len_overflows predicate lets parse refuse
   the file as gguf_length_overflow, and tensor_byte_len names
   the same refusal on access. The parse-time bounds check was
   rewritten in overflow-safe form (a lying rel_offset near
   2^62 can no longer wrap start + n back inside the file).

2. **Alignment range-checked in the unsigned domain** (48c608f).
   A u64 general.alignment of 2^63 wrapped to Int -2^63 at the
   Int conversion, which passes the signed power-of-two bit
   test (0x8000.. & 0x7FFF.. == 0) and the upper-bound check
   (the value is negative), leaving a garbage data_start. The
   unsigned metadata path now refuses values above 1048576 as
   gguf_invalid_format before converting.

3. **Trailing-byte audit** (2ecdb30). See the decision below.
   GgufFile carries trailing_bytes; a nonzero count emits a
   gguf_trailing_bytes line through the diagnostic channel at
   load, and nothing in the engine reads past the accounted
   end of tensor data.

4. **Chat template surfaced as untrusted content** (3631c28).
   tokenizer.chat_template is detected at parse and recorded
   on GgufFile (chat_template_present, chat_template_len; -1
   when the key holds a non-string). chat_template_notice()
   builds the named line (gguf_chat_template_untrusted:
   present, sized, reported only, never interpreted) and parse
   emits it through the diagnostic channel. The engine
   interprets no chat template anywhere (the serve layer
   states the same); the loader's duty is that a poisoned one
   is never invisible.

5. **Malformed-file corpus** (92ee109). New
   tests/test_loader_corpus.mojo, 18 cases, wired into
   run_tests.sh. The corpus caught a real ordering defect on
   its first run: a nested-array metadata value refused as
   gguf_truncated or gguf_unknown_metadata_type depending on
   how many payload bytes followed it. read_metadata_value now
   validates the array element type before the length, so the
   refusal is deterministic.

6. **Bounded mutation sweep, the fuzz entry point** (1188dad).
   See the fuzz section below.

## The trailing-byte decision: WARN, never refuse, never read

Bytes after the last tensor's data are declared by no structure
in the file. The loader's refusal contract covers the structures
the file declares (it refuses what it cannot size or bound);
making undeclared bytes fatal would break files this engine
loads today on evidence the loader cannot see. Silence, the
field-wide norm, is the actual Malspark gap: the November 2026
malicious GGUF repos hid payload bytes exactly there, and no
loader in the census looks. So: the load succeeds, the count is
recorded on the parsed file where any caller can policy on it,
the diagnostic channel names it at every load, and no code path
reads the bytes. A future serving policy that wants refusal has
the recorded count to refuse on.

Proof: a synthetic file with 37 appended junk bytes loads with
trailing_bytes == 37 and tensor bytes exact; the clean
synthetic file and the shipped tests/fixtures/tiny.gguf both
audit 0.

## Corpus list (tests/test_loader_corpus.mojo, 18 cases)

empty file; truncated header counts; truncated tensor
directory; truncated metadata value; short tensor data (one
byte); oversized tensor count (2^40); oversized metadata count
(2^40); count length overflow (2^63); lying string length;
lying array length; truncated array strings; bad alignment 48;
dimension counts 5 and 0; duplicate tensor name; non-UTF8
tensor name; nested array metadata; version 4. Each asserts its
specific named refusal. The fix commits added their own cases
in test_loader_full.mojo: byte-length overflow, lying tensor
offset, alignments 3 / 0 / u64 2^63, trailing bytes (flagged,
zero-on-clean), poisoned chat template, template absent.

## Fuzz entry point (scope item 5)

MAX 26.7 / Mojo 1.2 ships no libFuzzer-style harness: `mojo
--help` shows no fuzz (and no test) subcommand, and the repo's
standing fuzz-target work is TODO T-1.7, still open. The entry
point the toolchain supports is tests/test_loader_fuzz.mojo, a
deterministic bounded sweep wired into run_tests.sh: every
strict prefix of a known-good 144-byte file (144 truncations)
must refuse by name, and every single-byte corruption under
two masks (288 files) must parse or refuse by name. A crash, a
hang, or an unnamed error fails the gate. First run: 2/2 pass,
432 mutated files, zero unnamed refusals. The corpus tests
stand as the named-case layer beneath it. Named gap: a real
coverage-guided fuzz target still waits on toolchain support
(T-1.7); the sweep is the honest substitute, not the target
state.

## Test counts

- Baseline at 88602db: 288 tests, full gate green.
- After this lane: 317 tests, full gate green on this tree
  (run_tests: PASS, zero FAIL lines).
- test_loader_full.mojo: 14 -> 23. New files:
  test_loader_corpus.mojo (18), test_loader_fuzz.mojo (2).
- Full gate after each commit: c1 290, c2 293, c3 295,
  c4 297, all green. (The c4 gate run was interrupted once by
  a VM reboot and re-run to PASS in full.)

## Remaining gaps, by name

- **Fuzz target (T-1.7)**: no coverage-guided fuzzing exists
  for the parser; the bounded sweep above is the substitute.
- **GGUF version 2**: still refused by name
  (gguf_unsupported_version). Accepting v2 is a format-scope
  decision, not a hardening gap; llama.cpp accepts it.
- **Overlapping tensor ranges**: two tensors may claim the
  same bytes. The staged reader serves each range as declared,
  so the failure mode is wrong data, not unsafety; llama.cpp
  does not check this either. Not changed.
- **Zero-sized dimensions**: a dimension of 0 yields a
  0-element tensor that loads. Degenerate but bounded and
  consistent with ggml behavior. Not changed.
- **Server-side fixtures**: the production Glimmer and Qwen
  files were not re-parsed in this lane (no server contact by
  brief). Their shapes (v3, standard alignment, no trailing
  bytes by construction of their writers) are inside everything
  proven here, and the loader's real-file server proof
  (tests/loader_server_proof.mojo) is the card-window follow-up
  that re-proves them, as with every loader wave.
