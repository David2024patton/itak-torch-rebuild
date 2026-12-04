# tuner/resolve.mojo - the correctness referee.
#
# A combination earns a timing run only by resolving
# through the engine's own code, in the engine's own
# order:
#   1. its knob sets parse as a settings file
#      (config.settings.parse_settings_text: unknown
#      keys and malformed lines refuse by name);
#   2. the values load into a config through the
#      EnvView seam (EngineConfig.load_from: every
#      value parser refuses by name);
#   3. the loaded config resolves through the dispatch
#      table (dispatch.table.dispatched_flags: a
#      malformed operator table refuses by name);
#   4. a site-forced combination is asked, by name, at
#      every key of its site (DispatchTable
#      .variant_decision): a measured loser refuses as
#      dispatch_loser, an unrowed variant as
#      dispatch_miss.
# A refusal at any step is the verdict: REFUSED, with
# the refusal's name extracted from the error itself.
# Nothing here re-implements a check the engine has.
#
# The referee also names the resolved route: a
# signature over the EffectiveFlags the runners would
# thread into the model. Two combinations with the same
# signature run the same routes; the sweep times the
# first and records the rest as its duplicates.

from config import EngineConfig, EnvView
from config.settings import knob_value, parse_settings_text
from dispatch.table import (
    DispatchKey,
    EffectiveFlags,
    dispatched_flags,
    parse_dispatch_table,
)

from tuner.combine import Combination
from tuner.log import tlog
from tuner.registry import Inventory
from tuner.textutil import env_is_set, join_strings, refusal_name


struct ResolveResult(Copyable, Movable):
    """One combination's referee verdict."""

    var ok: Bool
    var refusal: String
    var detail: String
    var signature: String
    var tuned: Bool

    def __init__(
        out self,
        ok: Bool,
        refusal: String,
        detail: String,
        signature: String,
        tuned: Bool,
    ):
        self.ok = ok
        self.refusal = refusal
        self.detail = detail
        self.signature = signature
        self.tuned = tuned


def _flag_bit(b: Bool) -> String:
    return "1" if b else "0"


def signature_exempt(env_name: String) -> Bool:
    """Value knobs that provably cannot affect routes
    and so stay out of the signature, each with its
    reason:
    - MOJO_ENGINE_MODEL_PATH: names the measured
      artifact; it is fixed for a whole sweep and is
      recorded in the run's filing, not a route.
    - MOJO_ENGINE_DISPATCH_TABLE: its route effect is
      fully reflected in the resolved EffectiveFlags
      bits the signature already carries.
    - MOJO_ENGINE_OTEL_ENDPOINT: the telemetry
      destination only; no route reads it.
    - The MOJO_ENGINE_SERVE_* knobs: the serve shell
      (host, port, directories, body/token ceilings,
      timeouts, debug ring, backend target); none
      reaches an engine route.
    Paths-slot knobs are exempt by coverage, not by
    this list: their resolved values already enter
    the signature through the EffectiveFlags text
    fields. Every other value knob's resolved value
    is appended (see resolved_value_knobs): when in
    doubt a knob signs, because a false 'distinct' is
    harmless and a false 'duplicate' misnames a route.
    """
    if env_name == "MOJO_ENGINE_MODEL_PATH":
        return True
    if env_name == "MOJO_ENGINE_DISPATCH_TABLE":
        return True
    if env_name == "MOJO_ENGINE_OTEL_ENDPOINT":
        return True
    if env_name.startswith("MOJO_ENGINE_SERVE_"):
        return True
    return False


def resolved_value_knobs(cfg: EngineConfig, inv: Inventory) -> String:
    """Every resolved value knob that reaches config
    state, as `NAME=value` pairs in registry order,
    rendered by the config module's own knob_value.
    Boolean knobs sign through the EffectiveFlags
    bits; paths-slot knobs through the text fields;
    signature_exempt knobs are named above."""
    var parts = List[String]()
    for i in range(len(inv.knobs)):
        var knob = inv.knobs[i].copy()
        if knob.boolean:
            continue
        if signature_exempt(knob.env_name):
            continue
        var is_paths_slot = False
        for s in range(len(inv.paths_slots)):
            if inv.paths_slots[s].env_name == knob.env_name:
                is_paths_slot = True
                break
        if is_paths_slot:
            continue
        parts.append(knob.env_name + "=" + knob_value(cfg, knob.env_name))
    return join_strings(parts, ";")


def signature_of(eff: EffectiveFlags, tuned: Bool, values: String) -> String:
    """The route signature: tuned-dispatch state, then
    the EffectiveFlags in declaration order (gemv_wave32,
    fuse_gate_up, fuse_qkv, fuse_qkv_mixed_v, gemv_vdr,
    gemv_q5k_hoist, prefill_wmma, prefill_wmma_wide,
    prefill_dequant_f16, prefill_dequant_f16_big,
    prefill_dequant_f16_fast, prefill_dequant_f16_dbuf,
    prefill_attn_gqa, prefill_attn_gqa_splitdot,
    prefill_resident, prefill_kv_append_batch,
    prefill_dequant_f16_arena, verify_resident,
    prefill_attn_upstream_bf16, gemv_q6k_r2), then
    the path resolution's text fields (preset,
    cache_dtype, cache_layout, matmul_operand,
    activation_dtype, rope_recipe, weight_format,
    device_path, sample_path, attn_state_layers,
    attn_route), then the resolved value knobs as a
    `:v=` tail of NAME=value pairs
    (resolved_value_knobs; the signature-exempt list
    names the value knobs that stay out, with
    reasons).
    Landing note (2026-12-02): the split-dot bit and
    the path fields joined the signature when Wave 12
    and Pathways Stage 1 landed; before that the
    split-dot opt-out single resolved to the default's
    signature, which misnamed a distinct route (the
    grouped kernel, on the old fingerprint pair) as a
    duplicate of the default.
    Landing note (2026-12-03, the Q6K landing): the
    gemv_q6k_r2 bit joined when the L172 lane landed;
    without it the knob-on combination (a distinct,
    card-proven route) signed identically to the
    default and the sweep would have recorded it as a
    duplicate of its knob-off twin - the same omission
    class as critic 1's F4."""
    var bits = String("")
    bits += _flag_bit(eff.gemv_wave32)
    bits += _flag_bit(eff.fuse_gate_up)
    bits += _flag_bit(eff.fuse_qkv)
    bits += _flag_bit(eff.fuse_qkv_mixed_v)
    bits += _flag_bit(eff.gemv_vdr)
    bits += _flag_bit(eff.gemv_q5k_hoist)
    bits += _flag_bit(eff.prefill_wmma)
    bits += _flag_bit(eff.prefill_wmma_wide)
    bits += _flag_bit(eff.prefill_dequant_f16)
    bits += _flag_bit(eff.prefill_dequant_f16_big)
    bits += _flag_bit(eff.prefill_dequant_f16_fast)
    bits += _flag_bit(eff.prefill_dequant_f16_dbuf)
    bits += _flag_bit(eff.prefill_attn_gqa)
    bits += _flag_bit(eff.prefill_attn_gqa_splitdot)
    bits += _flag_bit(eff.prefill_resident)
    bits += _flag_bit(eff.prefill_kv_append_batch)
    bits += _flag_bit(eff.prefill_dequant_f16_arena)
    bits += _flag_bit(eff.verify_resident)
    bits += _flag_bit(eff.prefill_attn_upstream_bf16)
    bits += _flag_bit(eff.gemv_q6k_r2)
    var paths = String(":p=")
    paths += eff.preset
    paths += "/" + eff.cache_dtype
    paths += "/" + eff.cache_layout
    paths += "/" + eff.matmul_operand
    paths += "/" + eff.activation_dtype
    paths += "/" + eff.rope_recipe
    paths += "/" + eff.weight_format
    paths += "/" + eff.device_path
    paths += "/" + eff.sample_path
    paths += "/" + eff.attn_state_layers
    paths += "/" + eff.attn_route
    # Landing note (2026-12-04, cycle-2 fix G304): the
    # resolved value knobs join the signature as a
    # `:v=` tail (NAME=value pairs from
    # resolved_value_knobs). Before this, two
    # combinations differing only in a value knob
    # (sampler, spec depth, thresholds) signed
    # identically and duplicate detection misnamed
    # the second as the first's duplicate - the
    # value-knob half of the omission class the two
    # landing notes above record for boolean bits.
    return ("td1:" if tuned else "td0:") + bits + paths + ":v=" + values


def resolve_combination(combo: Combination, inv: Inventory) -> ResolveResult:
    """Resolve one combination through the engine's own
    loaders. Never raises for a combination's own
    faults: every engine refusal becomes the verdict."""
    try:
        var text = combo.settings_text(inv)
        var values = parse_settings_text(text, "tuner-combination")
        var view = EnvView.with_file_layer(
            values^, "tuner-combination", True
        )
        var cfg = EngineConfig.load_from(view)
        if combo.table_spec != "":
            # The operator table is data: it lands on the
            # loaded config exactly where a parsed env
            # value lands (config.dispatch's parser is a
            # passthrough; the table's own parser runs
            # inside dispatched_flags and refuses by name).
            cfg.dispatch.table_spec = combo.table_spec
        var eff = dispatched_flags(cfg)
        if combo.forced_site != "":
            var table = parse_dispatch_table(combo.table_spec)
            for s in range(len(inv.sites)):
                if inv.sites[s].site != combo.forced_site:
                    continue
                for k in range(len(inv.sites[s].keys)):
                    var key_parts = inv.sites[s].keys[k].split("|")
                    var key = DispatchKey(
                        combo.forced_site,
                        String(key_parts[0]),
                        String(key_parts[1]),
                        String(key_parts[2]),
                        String(key_parts[3]),
                    )
                    var d = table.variant_decision(key, combo.forced_variant)
                    if d.loser:
                        _ = tlog(
                            "refused",
                            combo.id + " -> dispatch_loser at " + key.describe(),
                        )
                        return ResolveResult(
                            False,
                            "dispatch_loser",
                            d.alarm,
                            "",
                            cfg.dispatch.tuned_dispatch,
                        )
                    if not d.hit:
                        _ = tlog(
                            "refused",
                            combo.id + " -> dispatch_miss at " + key.describe(),
                        )
                        return ResolveResult(
                            False,
                            "dispatch_miss",
                            d.alarm,
                            "",
                            cfg.dispatch.tuned_dispatch,
                        )
        var sig = signature_of(
            eff, cfg.dispatch.tuned_dispatch, resolved_value_knobs(cfg, inv)
        )
        _ = tlog("resolve", combo.id + " -> " + sig)
        return ResolveResult(True, "", "", sig, cfg.dispatch.tuned_dispatch)
    except e:
        var name = refusal_name(String(e))
        _ = tlog("refused", combo.id + " -> " + name)
        return ResolveResult(False, name, String(e), "", False)


def env_contamination(inv: Inventory) -> List[String]:
    """Registry knobs the process environment already
    supplies. The EnvView seam reads the environment
    over the file layer, so a contaminated environment
    would silently rewrite every combination the
    referee resolves. The harness names them and
    refuses to resolve under them (tuner_env_not_clean)
    rather than filing numbers about the wrong
    configuration."""
    var dirty = List[String]()
    for i in range(len(inv.knobs)):
        if env_is_set(inv.knobs[i].env_name):
            dirty.append(inv.knobs[i].env_name)
    return dirty^
