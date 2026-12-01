# Mojo engine: the settings file on the card (the settings wave's owed leg)

Date: 2026-12-01. Tree: mojo-max-engine
3f0557542c2b52791e07498ad30b09596c8124d9 (the
settings-file landing). Authority: David's settings
order, the owed leg named in
bench/mojo-engine-wave-settings-file-2026-11-30.md,
and David's standing approval for the engine program
(2026-11-30 18:15 EST). Window record on the server:
~/gpu-settings-window-2026-12-01/ (driver
run_window_settings.sh, status, witness, raw leg
logs). Driver and the timing variant are kept with
the window record and at
~/workspace/lanes/card-window-settings-file/ on the
authoring VM.

## Verdict

The settings file is card-proven. Leg 1 (the owed
leg): the runner launched from an engine-settings.txt
passed the golden gate with every file-supplied knob
recorded source=file in its own diag record, and its
spot timings match the filed env-launched baseline
inside noise. Leg 2: live reload is now proven on the
real serve surface, not only at plan level: a behavior
knob applied live and the next request ran under it;
a memory knob refused by name with the running value
kept.

## Staging and window discipline

Staged by git archive of 3f05575 (tar sha256
0407b5ea5ee63d2524ea3be6145b62db2a7dda24f1dd144027142084497f4028,
verified on the server after transfer), STAGED_COMMIT
stamp plus three file hashes verified before any
build:

- src/config/settings.mojo
  d62b89c04f662d4e75434ecd4ac25deff3457ee2a58ac9646d0e11bd05798e97
- src/runner/generate_main.mojo
  8e57bd22543c7cdba1b1300695eb398ef891ee68097b00915c882ae4717b316f
- src/runner/serve_main.mojo
  bfa64475aa4b4939cc34c03b174ff13e1ff70eb3d95c2db1afaaeb343e128224

Phase lock held for every GPU step and released
before restore. Entry baseline healthy (8091, 18098,
container 8095 all 200; glimmer container restart
policy unless-stopped). Drain: policy pinned to no,
tenants stopped, VRAM after drain 33,247,232 bytes.
Host production Glimmer on 8080 was down as found
under David's standing keep-down order: never
started, never gated on, left down. Witness: max
gpu_busy_percent 100 (VERIFIED_GPU_EXECUTION); the
power sensor read empty in all 901 samples, recorded
as unreadable as always on this card.

One staging note: the timing variant from the
dispatch-default window (timing4) no longer compiles
on this tree; the config split moved EngineConfig's
fields into the per-module knobs structs. The window
used timing5, identical to timing4 except the nine
config field paths (config.model.*, config.attention.*,
config.prefill.*, config.dispatch.*), mirroring the
current runner construction. The measured method is
unchanged. The first window attempt stopped at that
build failure before any drain; nothing was touched.

Baseline gate on the staged tree, before the legs:
TEACHER_FORCED_GPU 8/8.

## Leg 1: the file-launched run

The settings file (the launch's only knob source):

    [model]
    MODEL_PATH=/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf
    [spec]
    SPEC_VERIFY_MIN_T=1

Launch env exceptions, named: MOJO_ENGINE_SETTINGS_FILE
(the file cannot name itself; env-only by design),
MOJO_ENGINE_DEBUG=1 (the diag seam switch; the
effective record prints only with it on), and
MOJO_ENGINE_GPU=1 (the runner's path selector, not a
config knob). Every MOJO_ENGINE_* config knob was
unset first; from_env=0 in the record below proves
none leaked in.

The runner's own diag record (verbatim):

    [mojo_engine][config] config.effective knob=MODEL_PATH value=/mnt/models/Muse-Glimmer-30B/Muse-Glimmer-30B-KQuant-17GB-Q4_K_M.gguf source=file
    [mojo_engine][config] config.effective knob=SPEC_VERIFY_MIN_T value=1 source=file
    [mojo_engine][config] config.effective summary file=/home/server/gpu-settings-window-2026-12-01/runner-settings.txt knobs=63 from_default=61 from_file=2 from_env=0

(Knob names print without the MOJO_ENGINE_ prefix in
the effective record; that is the record's spelling,
here and in leg 2.) The behavior knob SPEC_VERIFY_MIN_T
carries the file's value 1 against the compiled
default 2, recorded source=file.

Golden gate under the file launch:

    GOLDEN_FIRST8_MATCH 1
    TEXT_STRICT_OK 1
    TOKENS [13796, 26, 1573, 373, 290, 2167, 26899, 1212, 6996, 310, 11698, 341, 290, 2167, 26899, 1212]

Spot timing, same file launch, timing5 per-phase
processes (one model build per process), against the
filed env-launched baseline (dispatch-default window,
arm A, same tree family):

| measure | file launch | env arm A | delta |
|---|---|---|---|
| decode loop median | 26,613 us | 26,588 us | +0.09% |
| decode rate | 37.57 tok/s | 37.61 tok/s | -0.1% |
| prefill 512 median | 7,735 ms | 7,718 ms | +0.2% |
| prefill 512 rate | 66.19 tok/s | 66.34 tok/s | -0.2% |

No material change: the settings file costs nothing
measurable, as designed (it is a load-time source,
not a runtime path). The timing run's own golden
check passed (golden_first8_match 1, both poison
checks 0, verdict OK), and the prefill reps were
fingerprint-stable (hidden_sum 369.1010090652853 on
all three reps).

## Leg 2: live reload on the real serve surface

The serve binary was started from its own settings
file ([model] MODEL_PATH plus [serve] SERVE_HOST,
SERVE_PORT=18767, SERVE_DEFAULT_MAX_TOKENS=64,
SERVE_HISTORY_DIR in the window dir; launch env the
same three named exceptions). Its startup record:
config.effective summary file=.../serve-settings.txt
knobs=63 from_default=58 from_file=5 from_env=0, and
the listen line names backend=gpu on 127.0.0.1:18767.

Behavior knob, edited live while the server ran:
SERVE_DEFAULT_MAX_TOKENS 64 -> 8. The next chat
request (no max_tokens in the body, so the serve
default governs) tripped the watch at its boundary
and was then served under the new value. The
/debug/log ring, verbatim:

    [mojo_engine][settings.reload] settings_reload_applied knob=SERVE_DEFAULT_MAX_TOKENS old=64 new=8
    [mojo_engine][settings.reload] settings_reload_summary applied=1 refused=0

Served proof: the chat before the edit completed 64
tokens (finish length); the chat after the edit
completed exactly 8 tokens (finish length).

Memory knob, edited live: SERVE_PORT 18767 -> 18768.
The ring, verbatim:

    [mojo_engine][settings.reload] settings_reload_restart_required knob=SERVE_PORT running=18767 requested=18768
    [mojo_engine][settings.reload] settings_reload_summary applied=0 refused=1

Running value kept, proven on the wire: /health on
18767 still answered 200 after the edit; 18768
answered nothing. The server was then stopped by the
window.

## Restore verification

After the lock was released: restart policy restored
to unless-stopped; cortex-embed (8091) 200; chat
container (18098) 200; glimmer container (8095) 200;
8080 down as found; final VRAM used 25,706,786,816
bytes against the as-found 25,706,946,560 (the
tenants' own steady state); phase lock free. Cortex
core containers were never stopped (uptimes
uninterrupted).

## What this discharges

The settings wave's one owed card leg is discharged:
the settings file is proven on the card end to end
(launch source, golden gate, zero timing cost), and
live reload is proven on the live serve surface
(applied line with old and new, restart-required line
with both values, wire-level proof both times). The
wave note's "host-proven only" caveat no longer
stands.
