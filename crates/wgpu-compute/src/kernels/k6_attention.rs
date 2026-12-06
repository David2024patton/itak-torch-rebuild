//! K6: grouped-query attention over resident GPU KV buffers
//! (BACKEND.md Section 3), plus the KV state the attention step
//! owns.
//!
//! The semantics are the `attention` crate's, restated for the
//! GPU and pinned by the crate's cross-backend tests: the score
//! scale is `1 / sqrt(head_dim)` (the crate's `AttentionParams`
//! default, which `cpu-compute` uses); a key at absolute position
//! `kp` is visible to a query at `p` when `kp <= p` (causal) and,
//! on windowed layers, when `kp` lies in `(p - window, p]`; query
//! heads group contiguously over KV heads (`kv_head = q_head /
//! (q_heads / kv_heads)`); softmax is max-subtracted.
//!
//! Three kernels, two forms of the same math:
//!
//! - **Scores**: one thread per (query row, Q head, stored key):
//!   the full dot product over the head dim, masked to negative
//!   infinity where the mask hides the key, written to a scratch
//!   buffer.
//! - **Reduce**: one workgroup per (query row, Q head), one lane
//!   per head-dim channel, running an online (streaming) softmax
//!   over the stored keys in oldest-first order while
//!   accumulating the value mix per channel. Online softmax is
//!   mathematically the reference's two-pass max-subtracted form;
//!   the float summation order differs, which is reassociation
//!   noise, disclosed here the same way K4 and K5 disclose
//!   theirs. Decode leanness: a single query row launches
//!   `q_heads` workgroups and reads each value row exactly once.
//!   Scores + reduce are the two-pass form; the trait path
//!   (`compute.rs`, one row per step) runs them.
//! - **Flash**: the fused form (see the flash shader below):
//!   scores, online softmax, and the value-weighted reduce in
//!   one dispatch, with no scores buffer at all. The resident
//!   session runs it at every shape, decode rows and prefill
//!   chunks alike (the chunk-plan switch is recorded in
//!   bench/flash-chunk-2026-11-04.md).
//! - **Flash, staged**: the same fused math with its memory
//!   traffic reorganized into llama.cpp's blocked form (see
//!   [`FLASH_STAGED_SHADER`]): K and V walked in blocks of
//!   32 keys staged in workgroup memory, 8 query rows per
//!   workgroup. Env-gated at the backend
//!   (`WGPU_COMPUTE_FLASH_STAGED` in `crate::compute`) and
//!   routed only for multi-row calls; it is the backend
//!   default for those calls (the variable's explicit
//!   `0` restores the shipped flash), and the shipped
//!   flash remains the single-row form in every switch
//!   position.
//! - **Flash over f16 KV**: both flash forms have an f16
//!   twin ([`FLASH_F16_SHADER`], [`FLASH_STAGED_F16_SHADER`])
//!   serving layers whose KV is stored as packed f16
//!   ([`KvStorage::F16`], selected per state at
//!   construction from `WGPU_COMPUTE_KV_F16` in
//!   `crate::compute`; default off). The twins bind the
//!   K/V buffers as `array<u32>` (two f16 values per word)
//!   and convert on read: the staged twin unpacks each
//!   staged element once into the same f32 workgroup tile
//!   the f32 form uses, so its workgroup-memory set is
//!   byte-identical; the shipped twin unpacks per load in
//!   its dot and reduce loops. Everything downstream of
//!   the unpack is the f32 form's operation sequence. The
//!   two-pass form has no f16 twin: it serves the trait
//!   path, whose state is f32 by construction, and its
//!   prepares refuse an f16 layer by name. The write-side
//!   conversion lives in K9's f16 preparation form (see
//!   `crate::kernels::k9_attn_prep`). Design, precision
//!   analysis, and the card gate that can move the
//!   default: bench/f16-kv-2026-11-07.md.
//!
//! KV state: like `cpu-compute`, this backend owns its KV
//! storage, because the `Cache` trait the forward hands over is
//! a position contract only. [`GpuKvState`] holds the
//! `attention` crate's `KvCache` as the host mirror (positions,
//! cross-checks, and the exact rows the GPU rotated, read back
//! once per call) plus one device buffer pair per layer. Global
//! layers address slots by absolute position and grow
//! geometrically; windowed layers are a fixed ring of `window`
//! slots, slot = `position % window`, exactly the host cache's
//! law. The device buffers are the ones K5's append writes and
//! this module's scores kernel reads.
//!
//! Head-dim bound: the reduce workgroup is 128 lanes, one per
//! channel, so `head_dim` above 128 refuses by name. Glimmer's
//! head dim is exactly 128; a future wider head needs a strided
//! reduce, which is a named extension, not a silent truncation.

use attention::{KvCache, LayerKind as AttnLayerKind};
use muse_glimmer::{GlimmerConfig, GlimmerError, LayerKind, Result as GlimmerResult};

use crate::device::GpuContext;
use crate::error::{Result, WgpuError};

use crate::diag::dbg_log;

/// Build a [`GlimmerError::StepFailed`] for `step` with `detail`
/// (the state half of this module speaks the trait's error, like
/// `cpu-compute` does).
fn step_failed(step: &'static str, detail: impl Into<String>) -> GlimmerError {
    GlimmerError::StepFailed {
        step,
        detail: detail.into(),
    }
}

/// Workgroup width of the reduce kernel: one lane per head-dim
/// channel, so also the largest head dim it serves.
const REDUCE_LANES: u32 = 128;

/// Threads per workgroup of the scores kernel.
const SCORES_WORKGROUP: u32 = 256;

/// The scores shader: one thread per (row, Q head, stored key).
const SCORES_SHADER: &str = r#"
struct ScoresParams {
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    stored: u32,
    first_pos: u32,
    start_pos: u32,
    window: u32,
    scale: f32,
    total: u32,
    grid_x: u32,
    ring: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read_write> scores: array<f32>;
@group(0) @binding(3) var<uniform> params: ScoresParams;

@compute @workgroup_size(256)
fn scores_main(@builtin(workgroup_id) wid: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat = (wid.y * params.grid_x + wid.x) * 256u + lid.x;
    if (flat >= params.total) {
        return;
    }
    let idx = flat % params.stored;
    let head = (flat / params.stored) % params.q_heads;
    let row = flat / (params.stored * params.q_heads);
    let kp = params.first_pos + idx;
    let p = params.start_pos + row;

    // The mask, the attention crate's `attends` restated: causal
    // everywhere, plus the window on windowed layers (written as
    // kp + window > p so no subtraction can underflow).
    var visible = kp <= p;
    if (params.window != 0u && kp + params.window <= p) {
        visible = false;
    }
    if (!visible) {
        scores[flat] = -1.0e30;
        return;
    }
    // The slot modulus is the ring capacity, NOT the mask
    // window: the two are the same for a decode-step ring, but
    // a chunked prefill ring is larger than the window (it must
    // hold every position any query in the chunk can see), and
    // slotting by the window there would alias positions a
    // chunk apart onto one slot.
    var slot = kp;
    if (params.ring != 0u) {
        slot = kp % params.ring;
    }
    let kv_head = head / (params.q_heads / params.kv_heads);
    let q_base = (row * params.q_heads + head) * params.head_dim;
    let k_base = (slot * params.kv_heads + kv_head) * params.head_dim;
    var s = 0.0;
    for (var d = 0u; d < params.head_dim; d++) {
        s += q[q_base + d] * keys[k_base + d];
    }
    scores[flat] = s * params.scale;
}
"#;

/// The reduce shader: one workgroup per (row, Q head), one lane
/// per channel, online softmax over the stored keys.
const REDUCE_SHADER: &str = r#"
struct ReduceParams {
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    stored: u32,
    first_pos: u32,
    window: u32,
    grid_x: u32,
    ring: u32,
    rows: u32,
}

@group(0) @binding(0) var<storage, read> scores: array<f32>;
@group(0) @binding(1) var<storage, read> values: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;
@group(0) @binding(3) var<uniform> params: ReduceParams;

@compute @workgroup_size(128)
fn reduce_main(@builtin(workgroup_id) wid: vec3<u32>,
               @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat_wg = wid.y * params.grid_x + wid.x;
    if (flat_wg >= params.rows * params.q_heads) {
        return;
    }
    let head = flat_wg % params.q_heads;
    let row = flat_wg / params.q_heads;
    let d = lid.x;
    if (d >= params.head_dim) {
        return;
    }
    let kv_head = head / (params.q_heads / params.kv_heads);
    let scores_base = (row * params.q_heads + head) * params.stored;

    var m = -1.0e30;
    var sum = 0.0;
    var acc = 0.0;
    for (var idx = 0u; idx < params.stored; idx++) {
        let sc = scores[scores_base + idx];
        if (sc <= -1.0e29) {
            continue;
        }
        if (sc > m) {
            let corr = exp(m - sc);
            acc *= corr;
            sum *= corr;
            m = sc;
        }
        let w = exp(sc - m);
        let kp = params.first_pos + idx;
        // Slot modulus is the ring capacity, as in the scores
        // kernel (see its note): never the mask window.
        var slot = kp;
        if (params.ring != 0u) {
            slot = kp % params.ring;
        }
        let v = values[(slot * params.kv_heads + kv_head) * params.head_dim + d];
        acc += w * v;
        sum += w;
    }
    out[(row * params.q_heads + head) * params.head_dim + d] = acc / sum;
}
"#;

/// The flash shader: scores, online softmax, and the
/// value-weighted reduce fused into one kernel, one workgroup
/// of 256 lanes per (query row, Q head), for the session
/// calls where the two-pass form's scores buffer and second
/// dispatch are pure overhead. The math is the two-pass math,
/// operation for operation: the score phase computes each
/// tile's 256 scores with the scores kernel's thread-to-key
/// mapping and dot order (masked keys get its -1e30 sentinel),
/// stages them in workgroup memory, and the lanes under the
/// head dim then run the reduce kernel's online-softmax loop
/// over the tile in the same ascending order, carrying their
/// (max, sum, accumulator) state across tiles in registers.
/// The sequence of float operations per output element is the
/// two-pass sequence, so the outputs agree with it to the bit
/// in exact arithmetic and to reassociation noise in floats
/// (the scores are computed identically; only their storage
/// differs). The kernel is shape-generic: one workgroup per
/// (query row, Q head) at any row count, the causal position
/// taken per row (`start_pos + row`), keys slotted modulo the
/// ring exactly as in the scores kernel, so the sliding mask
/// and the chunked ring carry over unchanged. The resident
/// session runs this form for decode rows and prefill chunks
/// alike; the two-pass form remains for the trait path.
const FLASH_SHADER: &str = r#"
struct FlashParams {
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    stored: u32,
    first_pos: u32,
    start_pos: u32,
    window: u32,
    ring: u32,
    scale: f32,
    grid_x: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: FlashParams;

var<workgroup> tile: array<f32, 256>;

@compute @workgroup_size(256)
fn flash_main(@builtin(workgroup_id) wid: vec3<u32>,
              @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat_wg = wid.y * params.grid_x + wid.x;
    if (flat_wg >= params.rows * params.q_heads) {
        return;
    }
    let head = flat_wg % params.q_heads;
    let row = flat_wg / params.q_heads;
    let lane = lid.x;
    let kv_head = head / (params.q_heads / params.kv_heads);
    let q_base = (row * params.q_heads + head) * params.head_dim;
    let p = params.start_pos + row;

    var m = -1.0e30;
    var sum = 0.0;
    var acc = 0.0;
    for (var t0 = 0u; t0 < params.stored; t0 += 256u) {
        // Score phase: lane l takes stored key t0 + l.
        let idx = t0 + lane;
        var sc = -1.0e30;
        if (idx < params.stored) {
            let kp = params.first_pos + idx;
            var visible = kp <= p;
            if (params.window != 0u && kp + params.window <= p) {
                visible = false;
            }
            if (visible) {
                var slot = kp;
                if (params.ring != 0u) {
                    slot = kp % params.ring;
                }
                let k_base = (slot * params.kv_heads + kv_head) * params.head_dim;
                var s = 0.0;
                for (var dd = 0u; dd < params.head_dim; dd++) {
                    s += q[q_base + dd] * keys[k_base + dd];
                }
                sc = s * params.scale;
            }
        }
        tile[lane] = sc;
        workgroupBarrier();
        // Reduce phase: the reduce kernel's loop over the
        // tile, ascending, state carried across tiles.
        if (lane < params.head_dim) {
            let tile_len = min(256u, params.stored - t0);
            for (var j = 0u; j < tile_len; j++) {
                let s2 = tile[j];
                if (s2 <= -1.0e29) {
                    continue;
                }
                if (s2 > m) {
                    let corr = exp(m - s2);
                    acc *= corr;
                    sum *= corr;
                    m = s2;
                }
                let w = exp(s2 - m);
                let kp = params.first_pos + t0 + j;
                var slot = kp;
                if (params.ring != 0u) {
                    slot = kp % params.ring;
                }
                let v = values[(slot * params.kv_heads + kv_head) * params.head_dim + lane];
                acc += w * v;
                sum += w;
            }
        }
        workgroupBarrier();
    }
    if (lane < params.head_dim) {
        out[q_base + lane] = acc / sum;
    }
}
"#;

/// Workgroup-memory bytes the staged flash form below
/// declares, pinned against its shader text by a unit test:
/// the K/V block tile (32 keys at a padded 129-float stride,
/// 4,128 f32), the query block tile (8 rows at the 128-float
/// head-dim bound, 1,024 f32), and the score tile (8 rows x
/// 32 keys, 256 f32): (4,128 + 1,024 + 256) * 4 = 21,632
/// bytes. A device granting less than this does not build
/// the staged pipeline at all (see
/// [`K6Pipeline::flash_staged_available`]); the backend
/// requests the adapter's own limits, and the server card
/// grants 64 KiB, so the staged set fits there with room.
pub const FLASH_STAGED_LDS_BYTES: u32 = 21_632;

/// The staged flash shader: the shipped flash math with the
/// memory traffic reorganized into llama.cpp's blocked form
/// (parity spec Family 5, bench/llama-parity-specs-2026-11-06.md
/// gap 5). One workgroup of 256 threads serves a block of
/// Br = 8 query rows for one Q head and walks the stored
/// keys in blocks of Bc = 32 (flash_attn_base.glsl:4-21's
/// Bc; the AMD scalar tuning at head dim 128 and row_split 1
/// picks block_rows 8 and block_cols 32, ggml-vulkan.cpp:
/// 1200-1245). Per KV block the workgroup stages the block's
/// K rows into workgroup memory with coalesced loads, scores
/// all 8 rows against the staged block, stages the block's
/// V rows into the same tile, and runs the online-softmax
/// accumulation reading V from workgroup memory. The query
/// block is staged once up front. The shipped form, by
/// contrast, stages only a 256-wide score tile: its score
/// phase reads every key row from global memory once per
/// query row and its reduce re-reads every value row from
/// global memory, which is the traffic that makes its cost
/// grow quadratically across a prompt (1,013.1 ms at 1,022
/// tokens, bench/prefill-profile-2026-11-05.md).
///
/// Thread map: `tid / 32` is the query row inside the block
/// and `tid % 32` is the lane. In the score phase lane `j`
/// owns key `j` of the block and computes the full dot over
/// the head dim from the two staged tiles. In the reduce
/// phase lane `l` owns channels `l`, `l + 32`, `l + 64`,
/// `l + 96` (those under the head dim) of its row and loops
/// the block's keys in ascending order. The K/V tile's row
/// stride is padded by one float (head_dim + 1) so the
/// score phase's simultaneous reads across keys and the
/// reduce phase's reads across channels both land on
/// distinct workgroup-memory banks at the head dims this
/// engine serves (128 and 64, both 0 mod 32).
///
/// Correctness contract: the per-element float operation
/// sequence is the shipped flash kernel's, exactly. Scores
/// are the same ascending-channel dot products of the same
/// values, multiplied by the same scale; masked keys take
/// the same -1.0e30 sentinel; the reduce carries (max, sum,
/// accumulator) across blocks in ascending key order with
/// the same per-key rescale and the same skip test. Only
/// the storage the operands pass through differs (workgroup
/// tiles instead of global buffers), so the outputs agree
/// with the shipped form to the bit in exact arithmetic and
/// to driver float-contraction noise in practice; the
/// device tests pin them against both the shipped flash and
/// the two-pass form. Staging reads the same KV slots the
/// shipped form reads: every key in the stored range is
/// visible to at least the block row at its own position,
/// so no slot outside the state's capacity is touched.
///
/// Bounds, stated: the head dim is capped at 128 by the
/// same `check_geom` the shipped form runs (the query tile
/// is sized at that bound), and the block walk is uniform
/// across the workgroup (every thread reaches every
/// barrier; rows past the call's row count stage as zeros,
/// compute, and are never written out).
const FLASH_STAGED_SHADER: &str = r#"
struct FlashParams {
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    stored: u32,
    first_pos: u32,
    start_pos: u32,
    window: u32,
    ring: u32,
    scale: f32,
    grid_x: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: FlashParams;

// The K/V block tile: 32 keys at a padded (head_dim + 1)
// stride, sized at the head-dim bound of 128.
var<workgroup> kv_tile: array<f32, 4128>;
// The query block tile: 8 rows at the head-dim bound.
var<workgroup> q_tile: array<f32, 1024>;
// The score tile: 8 rows x 32 keys.
var<workgroup> s_tile: array<f32, 256>;

@compute @workgroup_size(256)
fn flash_staged_main(@builtin(workgroup_id) wid: vec3<u32>,
                     @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat_wg = wid.y * params.grid_x + wid.x;
    let head = flat_wg % params.q_heads;
    let row_block = flat_wg / params.q_heads;
    if (row_block >= (params.rows + 7u) / 8u) {
        return;
    }
    let kv_head = head / (params.q_heads / params.kv_heads);
    let tid = lid.x;
    let row_in_block = tid / 32u;
    let lane = tid % 32u;
    let row = row_block * 8u + row_in_block;
    let p = params.start_pos + row;
    let hd = params.head_dim;
    let stride = hd + 1u;

    // Stage the query block once: rows past the call's row
    // count stage as zeros (they compute and never write
    // out, keeping every barrier uniform).
    for (var e = tid; e < 8u * hd; e += 256u) {
        let r = e / hd;
        let d = e % hd;
        let grow = row_block * 8u + r;
        var v = 0.0;
        if (grow < params.rows) {
            v = q[(grow * params.q_heads + head) * hd + d];
        }
        q_tile[r * hd + d] = v;
    }
    workgroupBarrier();

    var m = -1.0e30;
    var sum = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    for (var t0 = 0u; t0 < params.stored; t0 += 32u) {
        let block_len = min(32u, params.stored - t0);
        // Stage this block's K rows, slot-mapped exactly as
        // the shipped kernels slot them (the ring modulus is
        // the ring capacity, never the mask window).
        for (var e = tid; e < block_len * hd; e += 256u) {
            let j = e / hd;
            let d = e % hd;
            let kp = params.first_pos + t0 + j;
            var slot = kp;
            if (params.ring != 0u) {
                slot = kp % params.ring;
            }
            kv_tile[j * stride + d] =
                keys[(slot * params.kv_heads + kv_head) * hd + d];
        }
        workgroupBarrier();
        // Score phase: lane j scores key t0 + j for this
        // thread's row, the shipped mask and dot order.
        var sc = -1.0e30;
        if (lane < block_len) {
            let kp = params.first_pos + t0 + lane;
            var visible = kp <= p;
            if (params.window != 0u && kp + params.window <= p) {
                visible = false;
            }
            if (visible) {
                var s = 0.0;
                for (var d = 0u; d < hd; d++) {
                    s += q_tile[row_in_block * hd + d] * kv_tile[lane * stride + d];
                }
                sc = s * params.scale;
            }
        }
        s_tile[row_in_block * 32u + lane] = sc;
        workgroupBarrier();
        // Stage this block's V rows into the same tile (the
        // score phase's reads of the K staging are done).
        for (var e = tid; e < block_len * hd; e += 256u) {
            let j = e / hd;
            let d = e % hd;
            let kp = params.first_pos + t0 + j;
            var slot = kp;
            if (params.ring != 0u) {
                slot = kp % params.ring;
            }
            kv_tile[j * stride + d] =
                values[(slot * params.kv_heads + kv_head) * hd + d];
        }
        workgroupBarrier();
        // Reduce phase: the shipped online-softmax loop over
        // the block, ascending, state carried across blocks;
        // lane l accumulates channels l, l + 32, l + 64,
        // l + 96 of its row, reading V from the tile.
        for (var j = 0u; j < block_len; j++) {
            let s2 = s_tile[row_in_block * 32u + j];
            if (s2 <= -1.0e29) {
                continue;
            }
            if (s2 > m) {
                let corr = exp(m - s2);
                acc0 *= corr;
                acc1 *= corr;
                acc2 *= corr;
                acc3 *= corr;
                sum *= corr;
                m = s2;
            }
            let w = exp(s2 - m);
            let vbase = j * stride + lane;
            acc0 += w * kv_tile[vbase];
            if (lane + 32u < hd) {
                acc1 += w * kv_tile[vbase + 32u];
            }
            if (lane + 64u < hd) {
                acc2 += w * kv_tile[vbase + 64u];
            }
            if (lane + 96u < hd) {
                acc3 += w * kv_tile[vbase + 96u];
            }
            sum += w;
        }
        workgroupBarrier();
    }
    if (row < params.rows) {
        let out_base = (row * params.q_heads + head) * hd + lane;
        out[out_base] = acc0 / sum;
        if (lane + 32u < hd) {
            out[out_base + 32u] = acc1 / sum;
        }
        if (lane + 64u < hd) {
            out[out_base + 64u] = acc2 / sum;
        }
        if (lane + 96u < hd) {
            out[out_base + 96u] = acc3 / sum;
        }
    }
}
"#;

/// Load one element from a packed-f16 KV buffer (two f16
/// values per u32 word, the even element in the low half),
/// shared by both f16 flash shaders below as shader text:
/// `KV_LOAD_WGSL` is spliced into each so the two copies
/// cannot drift (the same composition K21F uses for its
/// dequant text). The conversion is WGSL's
/// `unpack2x16float`, the exact inverse of the
/// `pack2x16float` K9's f16 preparation writes with. Two
/// functions, one per binding, because they read the
/// shaders' globals directly: a pointer-to-storage
/// function parameter is legal WGSL but Naga's validator
/// rejects its access mode, and the globals cost nothing.
const KV_LOAD_WGSL: &str = r#"
fn kv_load_keys(i: u32) -> f32 {
    let pair = unpack2x16float(keys[i >> 1u]);
    return select(pair.y, pair.x, (i & 1u) == 0u);
}

fn kv_load_values(i: u32) -> f32 {
    let pair = unpack2x16float(values[i >> 1u]);
    return select(pair.y, pair.x, (i & 1u) == 0u);
}
"#;

/// [`FLASH_F16_SHADER`] with [`KV_LOAD_WGSL`] spliced in
/// at its marker: the text the pipeline build and the
/// shader tests actually consume.
fn flash_f16_source() -> String {
    FLASH_F16_SHADER.replace("// __KV_LOAD__", KV_LOAD_WGSL)
}

/// [`FLASH_STAGED_F16_SHADER`] with [`KV_LOAD_WGSL`]
/// spliced in at its marker, like [`flash_f16_source`].
fn flash_staged_f16_source() -> String {
    FLASH_STAGED_F16_SHADER.replace("// __KV_LOAD__", KV_LOAD_WGSL)
}

/// The flash shader over f16 KV: [`FLASH_SHADER`] with its
/// K and V bindings packed f16 and every KV load converted
/// on read through [`KV_LOAD_WGSL`]. Everything else (the
/// mask, the dot order, the online-softmax sequence, the
/// sentinel) is the shipped form's, operation for
/// operation; the only numeric difference from the f32
/// form is the stored values themselves, which carry the
/// f16 rounding the write side applied (see the precision
/// analysis in bench/f16-kv-2026-11-07.md). Built and
/// routed only for layers whose storage is
/// [`KvStorage::F16`]; an f32 layer never binds it.
const FLASH_F16_SHADER: &str = r#"
struct FlashParams {
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    stored: u32,
    first_pos: u32,
    start_pos: u32,
    window: u32,
    ring: u32,
    scale: f32,
    grid_x: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: FlashParams;

var<workgroup> tile: array<f32, 256>;
// __KV_LOAD__

@compute @workgroup_size(256)
fn flash_f16_main(@builtin(workgroup_id) wid: vec3<u32>,
                  @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat_wg = wid.y * params.grid_x + wid.x;
    if (flat_wg >= params.rows * params.q_heads) {
        return;
    }
    let head = flat_wg % params.q_heads;
    let row = flat_wg / params.q_heads;
    let lane = lid.x;
    let kv_head = head / (params.q_heads / params.kv_heads);
    let q_base = (row * params.q_heads + head) * params.head_dim;
    let p = params.start_pos + row;

    var m = -1.0e30;
    var sum = 0.0;
    var acc = 0.0;
    for (var t0 = 0u; t0 < params.stored; t0 += 256u) {
        // Score phase: lane l takes stored key t0 + l.
        let idx = t0 + lane;
        var sc = -1.0e30;
        if (idx < params.stored) {
            let kp = params.first_pos + idx;
            var visible = kp <= p;
            if (params.window != 0u && kp + params.window <= p) {
                visible = false;
            }
            if (visible) {
                var slot = kp;
                if (params.ring != 0u) {
                    slot = kp % params.ring;
                }
                let k_base = (slot * params.kv_heads + kv_head) * params.head_dim;
                var s = 0.0;
                for (var dd = 0u; dd < params.head_dim; dd++) {
                    s += q[q_base + dd] * kv_load_keys(k_base + dd);
                }
                sc = s * params.scale;
            }
        }
        tile[lane] = sc;
        workgroupBarrier();
        // Reduce phase: the reduce kernel's loop over the
        // tile, ascending, state carried across tiles.
        if (lane < params.head_dim) {
            let tile_len = min(256u, params.stored - t0);
            for (var j = 0u; j < tile_len; j++) {
                let s2 = tile[j];
                if (s2 <= -1.0e29) {
                    continue;
                }
                if (s2 > m) {
                    let corr = exp(m - s2);
                    acc *= corr;
                    sum *= corr;
                    m = s2;
                }
                let w = exp(s2 - m);
                let kp = params.first_pos + t0 + j;
                var slot = kp;
                if (params.ring != 0u) {
                    slot = kp % params.ring;
                }
                let v = kv_load_values(
                    (slot * params.kv_heads + kv_head) * params.head_dim + lane);
                acc += w * v;
                sum += w;
            }
        }
        workgroupBarrier();
    }
    if (lane < params.head_dim) {
        out[q_base + lane] = acc / sum;
    }
}
"#;

/// The staged flash shader over f16 KV:
/// [`FLASH_STAGED_SHADER`] with its K and V bindings
/// packed f16. The conversion happens exactly once per
/// staged element, at the staging loads, through
/// [`KV_LOAD_WGSL`]: the block lands in the same f32
/// workgroup tile the f32 form stages into, so the
/// staged set's bytes ([`FLASH_STAGED_LDS_BYTES`]) and
/// every downstream operation are the f32 form's. Built
/// under the same workgroup-storage grant as the staged
/// form and routed only for layers whose storage is
/// [`KvStorage::F16`].
const FLASH_STAGED_F16_SHADER: &str = r#"
struct FlashParams {
    rows: u32,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    stored: u32,
    first_pos: u32,
    start_pos: u32,
    window: u32,
    ring: u32,
    scale: f32,
    grid_x: u32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<u32>;
@group(0) @binding(2) var<storage, read> values: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(4) var<uniform> params: FlashParams;

// The K/V block tile: 32 keys at a padded (head_dim + 1)
// stride, sized at the head-dim bound of 128.
var<workgroup> kv_tile: array<f32, 4128>;
// The query block tile: 8 rows at the head-dim bound.
var<workgroup> q_tile: array<f32, 1024>;
// The score tile: 8 rows x 32 keys.
var<workgroup> s_tile: array<f32, 256>;
// __KV_LOAD__

@compute @workgroup_size(256)
fn flash_staged_f16_main(@builtin(workgroup_id) wid: vec3<u32>,
                         @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat_wg = wid.y * params.grid_x + wid.x;
    let head = flat_wg % params.q_heads;
    let row_block = flat_wg / params.q_heads;
    if (row_block >= (params.rows + 7u) / 8u) {
        return;
    }
    let kv_head = head / (params.q_heads / params.kv_heads);
    let tid = lid.x;
    let row_in_block = tid / 32u;
    let lane = tid % 32u;
    let row = row_block * 8u + row_in_block;
    let p = params.start_pos + row;
    let hd = params.head_dim;
    let stride = hd + 1u;

    // Stage the query block once: rows past the call's row
    // count stage as zeros (they compute and never write
    // out, keeping every barrier uniform).
    for (var e = tid; e < 8u * hd; e += 256u) {
        let r = e / hd;
        let d = e % hd;
        let grow = row_block * 8u + r;
        var v = 0.0;
        if (grow < params.rows) {
            v = q[(grow * params.q_heads + head) * hd + d];
        }
        q_tile[r * hd + d] = v;
    }
    workgroupBarrier();

    var m = -1.0e30;
    var sum = 0.0;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    for (var t0 = 0u; t0 < params.stored; t0 += 32u) {
        let block_len = min(32u, params.stored - t0);
        // Stage this block's K rows, converting on read:
        // the one unpack per element, into the f32 tile.
        for (var e = tid; e < block_len * hd; e += 256u) {
            let j = e / hd;
            let d = e % hd;
            let kp = params.first_pos + t0 + j;
            var slot = kp;
            if (params.ring != 0u) {
                slot = kp % params.ring;
            }
            kv_tile[j * stride + d] = kv_load_keys(
                (slot * params.kv_heads + kv_head) * hd + d);
        }
        workgroupBarrier();
        // Score phase: lane j scores key t0 + j for this
        // thread's row, the shipped mask and dot order.
        var sc = -1.0e30;
        if (lane < block_len) {
            let kp = params.first_pos + t0 + lane;
            var visible = kp <= p;
            if (params.window != 0u && kp + params.window <= p) {
                visible = false;
            }
            if (visible) {
                var s = 0.0;
                for (var d = 0u; d < hd; d++) {
                    s += q_tile[row_in_block * hd + d] * kv_tile[lane * stride + d];
                }
                sc = s * params.scale;
            }
        }
        s_tile[row_in_block * 32u + lane] = sc;
        workgroupBarrier();
        // Stage this block's V rows into the same tile,
        // converting on read like the K staging above.
        for (var e = tid; e < block_len * hd; e += 256u) {
            let j = e / hd;
            let d = e % hd;
            let kp = params.first_pos + t0 + j;
            var slot = kp;
            if (params.ring != 0u) {
                slot = kp % params.ring;
            }
            kv_tile[j * stride + d] = kv_load_values(
                (slot * params.kv_heads + kv_head) * hd + d);
        }
        workgroupBarrier();
        // Reduce phase: the shipped online-softmax loop over
        // the block, ascending, state carried across blocks;
        // lane l accumulates channels l, l + 32, l + 64,
        // l + 96 of its row, reading V from the tile.
        for (var j = 0u; j < block_len; j++) {
            let s2 = s_tile[row_in_block * 32u + j];
            if (s2 <= -1.0e29) {
                continue;
            }
            if (s2 > m) {
                let corr = exp(m - s2);
                acc0 *= corr;
                acc1 *= corr;
                acc2 *= corr;
                acc3 *= corr;
                sum *= corr;
                m = s2;
            }
            let w = exp(s2 - m);
            let vbase = j * stride + lane;
            acc0 += w * kv_tile[vbase];
            if (lane + 32u < hd) {
                acc1 += w * kv_tile[vbase + 32u];
            }
            if (lane + 64u < hd) {
                acc2 += w * kv_tile[vbase + 64u];
            }
            if (lane + 96u < hd) {
                acc3 += w * kv_tile[vbase + 96u];
            }
            sum += w;
        }
        workgroupBarrier();
    }
    if (row < params.rows) {
        let out_base = (row * params.q_heads + head) * hd + lane;
        out[out_base] = acc0 / sum;
        if (lane + 32u < hd) {
            out[out_base + 32u] = acc1 / sum;
        }
        if (lane + 64u < hd) {
            out[out_base + 64u] = acc2 / sum;
        }
        if (lane + 96u < hd) {
            out[out_base + 96u] = acc3 / sum;
        }
    }
}
"#;

/// The shape a [`GpuKvState`] was built from; the same discipline
/// as `cpu-compute`'s (a backend instance serves one model shape;
/// a different one arriving later is a refusal, not a rebuild).
#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheShape {
    layers: Vec<LayerKind>,
    kv_heads: u32,
    key_length: u32,
    value_length: u32,
    sliding_window: u32,
}

impl CacheShape {
    fn of(cfg: &GlimmerConfig) -> Self {
        CacheShape {
            layers: cfg.layers.clone(),
            kv_heads: cfg.kv_heads,
            key_length: cfg.key_length,
            value_length: cfg.value_length,
            sliding_window: cfg.sliding_window,
        }
    }
}

/// The element format a KV state's buffers store:
/// plain f32, or packed f16 (two values per u32 word,
/// the even element in the low half, converted on write
/// by K9's f16 preparation form and on read inside the
/// f16 flash forms). A state's format is fixed at its
/// construction and never changes across growth (the
/// growth copy is a raw byte copy, layout-preserving
/// under either format). Selected for the resident
/// session from `WGPU_COMPUTE_KV_F16` in `crate::compute`
/// (default [`KvStorage::F32`], the shipped behavior);
/// the trait path's state is f32 by construction. See
/// bench/f16-kv-2026-11-07.md for the design and the
/// precision analysis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvStorage {
    /// One f32 per element: the original layout.
    F32,
    /// One f16 per element, packed two per u32 word:
    /// half the bytes, half the attention read traffic.
    F16,
}

impl KvStorage {
    /// Bytes per stored element under this format.
    #[must_use]
    pub fn elem_bytes(self) -> usize {
        match self {
            KvStorage::F32 => 4,
            KvStorage::F16 => 2,
        }
    }

    /// The format's short name, for logs and refusals.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            KvStorage::F32 => "f32",
            KvStorage::F16 => "f16",
        }
    }
}

/// The total KV bytes a model of `cfg`'s shape holds at
/// full context under `storage`: every layer's capacity
/// rows (the context length for a global layer, the
/// sliding window for a windowed one) times the row's
/// K and V elements (`kv_heads` by `key_length` plus
/// `kv_heads` by `value_length`) times the format's
/// element bytes. Computed from the config, never a
/// hardcoded figure; the Glimmer values it produces are
/// pinned in the crate tests (3,653,238,784 bytes f32,
/// exactly half, 1,826,619,392, in f16: 13 global layers
/// at 131,072 rows plus 39 windowed layers at 2,048,
/// 2 KV heads at head dim 128 on each side).
#[must_use]
pub fn full_context_kv_bytes(cfg: &GlimmerConfig, storage: KvStorage) -> u64 {
    let rows: u64 = cfg
        .layers
        .iter()
        .map(|kind| match kind {
            LayerKind::Global => u64::from(cfg.context_length),
            LayerKind::SlidingWindow => u64::from(cfg.sliding_window),
        })
        .sum();
    rows * u64::from(cfg.kv_heads)
        * u64::from(cfg.key_length + cfg.value_length)
        * storage.elem_bytes() as u64
}

/// One layer's resident device KV: a K buffer and a V buffer of
/// `capacity` rows each, one row being `[kv_heads][head_dim]`
/// elements in the state's [`KvStorage`] format.
#[derive(Debug)]
pub struct LayerKv {
    /// Resident keys, slot-addressed (see the module docs).
    pub k: wgpu::Buffer,
    /// Resident values, slot-addressed like the keys.
    pub v: wgpu::Buffer,
    /// Rows the buffers currently hold.
    pub capacity: usize,
    /// The element format both buffers store, fixed by
    /// the owning [`DeviceKv`] at allocation: the
    /// prepare seams read it to select the kernel form
    /// that can read the buffers (the flash forms have
    /// an f16 twin each; the two-pass form refuses f16
    /// by name).
    pub storage: KvStorage,
}

/// The device half of the KV design, factored out of
/// [`GpuKvState`] so the device-resident session
/// ([`crate::session`]) can own the same per-layer buffers
/// without the host mirror: one buffer pair per layer, global
/// layers addressed by absolute position and grown
/// geometrically, windowed layers a fixed ring of `window`
/// slots, exactly the growth and slotting law the trait path
/// runs. Positions themselves are the owner's business here;
/// this struct manages storage only.
#[derive(Debug)]
pub struct DeviceKv {
    kinds: Vec<AttnLayerKind>,
    ring: usize,
    storage: KvStorage,
    layers: Vec<Option<LayerKv>>,
}

impl DeviceKv {
    /// Build the storage for a layer pattern: no buffers yet
    /// (they allocate on first append, per layer). `ring` is
    /// the capacity every windowed layer's ring gets: the
    /// sliding window itself for a step-at-a-time driver (the
    /// trait state), or the window plus chunk headroom for a
    /// chunked driver (the resident session; see
    /// [`AttendGeom::ring`] for why the two differ). The
    /// storage format is [`KvStorage::F32`]: the original
    /// layout, and the only one the trait path ever runs.
    #[must_use]
    pub fn new(pattern: &[AttnLayerKind], ring: usize) -> Self {
        Self::new_with_storage(pattern, ring, KvStorage::F32)
    }

    /// Build the storage like [`DeviceKv::new`], with an
    /// explicit element format for every layer's buffers.
    /// The format is fixed for the state's life: growth
    /// reallocates in the same format and byte-copies the
    /// old contents across, so a layer's format can never
    /// change under a prepared plan.
    #[must_use]
    pub fn new_with_storage(pattern: &[AttnLayerKind], ring: usize, storage: KvStorage) -> Self {
        DeviceKv {
            kinds: pattern.to_vec(),
            ring,
            storage,
            layers: (0..pattern.len()).map(|_| None).collect(),
        }
    }

    /// The windowed layers' ring capacity.
    #[must_use]
    pub fn ring(&self) -> usize {
        self.ring
    }

    /// The element format every layer's buffers store.
    #[must_use]
    pub fn storage(&self) -> KvStorage {
        self.storage
    }

    /// Make sure layer `layer`'s device buffers hold at least
    /// the rows its kind needs after `appended_total` appends:
    /// exactly the ring capacity for a windowed layer
    /// (allocated once), geometric growth for a global one
    /// (old contents copied across). Returns the layer's
    /// buffers.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `step` for an
    /// out-of-range layer.
    pub fn ensure_layer(
        &mut self,
        ctx: &GpuContext,
        layer: usize,
        kv_width: usize,
        appended_total: usize,
        step: &'static str,
    ) -> GlimmerResult<&LayerKv> {
        let kind = *self.kinds.get(layer).ok_or_else(|| {
            step_failed(
                step,
                format!("layer {layer} is outside the KV state's layer pattern"),
            )
        })?;
        // Packed f16 stores two elements per word, so a
        // row of odd width has no packing: refuse by
        // name here, at allocation, rather than letting
        // a kernel write past the row. (Every shape this
        // engine serves has an even KV width: the head
        // dim itself is even by the K9 bound and the KV
        // head count multiplies it.)
        if self.storage == KvStorage::F16 && kv_width % 2 != 0 {
            return Err(step_failed(
                step,
                format!(
                    "f16 kv storage packs two elements per word and needs an even \
                     kv row width; layer {layer} was asked for width {kv_width}"
                ),
            ));
        }
        let needed = match kind {
            AttnLayerKind::Global => appended_total,
            AttnLayerKind::Windowed { .. } => self.ring,
        };
        let slot = self.layers.get_mut(layer).ok_or_else(|| {
            step_failed(
                step,
                format!("layer {layer} is outside the KV state's layer pattern"),
            )
        })?;
        let current = slot.as_ref().map_or(0, |l| l.capacity);
        if current < needed {
            let new_capacity = if matches!(kind, AttnLayerKind::Windowed { .. }) {
                needed
            } else {
                needed.max(current.saturating_mul(2)).max(256)
            };
            let elem_bytes = self.storage.elem_bytes();
            let bytes = (new_capacity * kv_width * elem_bytes) as u64;
            let k = ctx.scratch_buffer(&format!("kv keys layer {layer}"), bytes);
            let v = ctx.scratch_buffer(&format!("kv values layer {layer}"), bytes);
            if let Some(old) = slot.as_ref() {
                let old_bytes = (old.capacity * kv_width * elem_bytes) as u64;
                let mut encoder =
                    ctx.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("kv grow copy"),
                        });
                encoder.copy_buffer_to_buffer(&old.k, 0, &k, 0, old_bytes);
                encoder.copy_buffer_to_buffer(&old.v, 0, &v, 0, old_bytes);
                ctx.queue.submit([encoder.finish()]);
            }
            dbg_log!(
                "kv layer {layer}: capacity {current} -> {new_capacity} rows ({bytes} bytes \
                 per buffer, {} storage)",
                self.storage.name()
            );
            *slot = Some(LayerKv {
                k,
                v,
                capacity: new_capacity,
                storage: self.storage,
            });
        }
        Ok(slot.as_ref().expect("the layer was just ensured"))
    }

    /// How many layers the pattern holds.
    #[must_use]
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Layer `layer`'s device buffers, once ensured.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `step` when the layer
    /// was never ensured.
    pub fn layer(&self, layer: usize, step: &'static str) -> GlimmerResult<&LayerKv> {
        self.layers
            .get(layer)
            .and_then(|l| l.as_ref())
            .ok_or_else(|| {
                step_failed(
                    step,
                    format!("layer {layer} has no device KV buffers; ensure_layer runs first"),
                )
            })
    }
}

/// The backend-owned KV state: the host mirror cache (the
/// position contract's other half) plus per-layer device buffers
/// (in [`DeviceKv`], the storage half).
#[derive(Debug)]
pub struct GpuKvState {
    host: KvCache,
    shape: CacheShape,
    kv: DeviceKv,
}

impl GpuKvState {
    /// Build the state for `cfg`'s shape: the host mirror from
    /// the config's layer pattern, no device buffers yet (they
    /// allocate on first append, per layer).
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `step` when the
    /// `attention` crate refuses the pattern.
    pub fn build(cfg: &GlimmerConfig, step: &'static str) -> GlimmerResult<Self> {
        let pattern: Vec<AttnLayerKind> = cfg
            .layers
            .iter()
            .map(|kind| match kind {
                LayerKind::Global => AttnLayerKind::Global,
                LayerKind::SlidingWindow => AttnLayerKind::Windowed {
                    window: cfg.sliding_window as usize,
                },
            })
            .collect();
        let host = KvCache::new(&pattern, cfg.kv_heads as usize, cfg.key_length as usize)
            .map_err(|e| step_failed(step, e.to_string()))?;
        dbg_log!(
            "gpu kv state built layers={} kv_heads={} head_dim={} window={}",
            pattern.len(),
            cfg.kv_heads,
            cfg.key_length,
            cfg.sliding_window
        );
        let kv = DeviceKv::new(&pattern, cfg.sliding_window as usize);
        Ok(GpuKvState {
            host,
            shape: CacheShape::of(cfg),
            kv,
        })
    }

    /// Refuse when `cfg`'s shape differs from the built one.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `step` on a mismatch,
    /// with `cpu-compute`'s wording for the same refusal.
    pub fn check_shape(&self, cfg: &GlimmerConfig, step: &'static str) -> GlimmerResult<()> {
        if self.shape != CacheShape::of(cfg) {
            return Err(step_failed(
                step,
                "this WgpuCompute already serves a model of a different shape; \
                 construct a fresh WgpuCompute per model (or reset this one) \
                 instead of retargeting it mid-sequence",
            ));
        }
        Ok(())
    }

    /// The host mirror cache (positions and stored rows).
    #[must_use]
    pub fn host(&self) -> &KvCache {
        &self.host
    }

    /// The host mirror cache, mutably (appends land here after
    /// K5 rotates, with the read-back rows, so the mirror holds
    /// exactly what the device computed).
    pub fn host_mut(&mut self) -> &mut KvCache {
        &mut self.host
    }

    /// Make sure layer `layer`'s device buffers hold at least
    /// the rows its kind needs after `appended_total` appends
    /// (the storage law lives in [`DeviceKv`]; this is the
    /// mirror-owning state's delegation to it). Returns the
    /// layer's buffers.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `step` for an
    /// out-of-range layer.
    pub fn ensure_layer(
        &mut self,
        ctx: &GpuContext,
        layer: usize,
        kv_width: usize,
        appended_total: usize,
        step: &'static str,
    ) -> GlimmerResult<&LayerKv> {
        self.kv
            .ensure_layer(ctx, layer, kv_width, appended_total, step)
    }

    /// Layer `layer`'s device buffers, once ensured.
    ///
    /// # Errors
    ///
    /// [`GlimmerError::StepFailed`] under `step` when the layer
    /// was never ensured.
    pub fn layer(&self, layer: usize, step: &'static str) -> GlimmerResult<&LayerKv> {
        self.kv.layer(layer, step)
    }
}

/// The geometry both K6 kernels share, bundled so the two calls
/// cannot disagree about the shape of the problem.
#[derive(Clone, Copy, Debug)]
pub struct AttendGeom {
    /// Query rows in this call (prompt chunk or 1 for decode).
    pub rows: usize,
    /// Query head count.
    pub q_heads: usize,
    /// KV head count.
    pub kv_heads: usize,
    /// Per-head dimension (keys and values share it here).
    pub head_dim: usize,
    /// Stored positions visible in the layer after the append.
    pub stored: usize,
    /// Absolute position of the oldest stored entry.
    pub first_pos: usize,
    /// Absolute position of the first query row.
    pub start_pos: usize,
    /// The layer's window, or `None` for a global layer.
    pub window: Option<usize>,
    /// The KV ring's capacity for a windowed layer: positions
    /// are slotted modulo this in the device buffers. Equal to
    /// the window when the ring holds exactly one window (the
    /// trait state's layout); larger for the resident session,
    /// whose chunked prefill needs every position any query in
    /// the chunk can see to survive the chunk's appends. The
    /// mask distance is always `window`, never this. `None`
    /// for a global layer (absolute addressing).
    pub ring: Option<usize>,
}

/// One prepared scores dispatch. The geometry's position part
/// (stored count, first stored position, query start) changes
/// every forward, so the call keeps its uniform buffer and
/// rewrites it wholesale through
/// [`K6ScoresCall::set_geometry`]; the buffers and the head
/// geometry are fixed at prepare time. The scores buffer it
/// writes is the caller's, sized for the largest geometry the
/// caller will set. This is the device-resident forward's unit
/// of composition (see [`crate::session`]); the one-shot entry
/// points prepare, encode, and submit.
#[derive(Debug)]
pub struct K6ScoresCall {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    grid: (u32, u32),
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    ring: Option<usize>,
    /// Diag timestamp stamp (see `crate::timestamps`); `None`
    /// unless the context carries a recorder.
    diag: Option<crate::timestamps::DiagStamp>,
}

impl K6ScoresCall {
    /// Record this call's dispatch into `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("k6 attention scores"),
            timestamp_writes: None,
        });
        self.encode_into(&mut pass);
    }

    /// Record this dispatch into an already-open compute
    /// `pass`: the composition form the device-resident
    /// session uses to chain a whole forward into one pass
    /// per segment (wgpu inserts the hazard barriers
    /// between dispatches inside the pass).
    pub fn encode_into(&self, pass: &mut wgpu::ComputePass<'_>) {
        let slot = self.diag.as_ref().and_then(|d| d.begin(pass));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.grid.0, self.grid.1, 1);
        if let (Some(d), Some(s)) = (&self.diag, slot) {
            d.end(pass, s);
        }
    }

    /// Point the scores at a new position window: `stored`
    /// entries are visible, the oldest at absolute position
    /// `first_pos`, the query rows starting at `start_pos`.
    /// Rewrites the uniform and the dispatch grid in one go.
    /// Same queue-ordering contract as
    /// [`crate::kernels::k5_rope_kv::K5RotateCall::set_start_position`]:
    /// call it while no submission using this call is in flight.
    pub fn set_geometry(
        &mut self,
        ctx: &GpuContext,
        stored: usize,
        first_pos: usize,
        start_pos: usize,
    ) {
        let total = self.rows * self.q_heads * stored;
        let total_wg = (total as u64).div_ceil(u64::from(SCORES_WORKGROUP));
        self.grid = crate::kernels::k1_q4k_gemv::grid_dims(total_wg);
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let params: [u32; 12] = [
            self.rows as u32,
            self.q_heads as u32,
            self.kv_heads as u32,
            self.head_dim as u32,
            stored as u32,
            first_pos as u32,
            start_pos as u32,
            self.window.map_or(0, |w| w as u32),
            scale.to_bits(),
            total as u32,
            self.grid.0,
            self.ring.map_or(0, |r| r as u32),
        ];
        let param_bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        ctx.queue.write_buffer(&self.params, 0, &param_bytes);
    }
}

/// One prepared reduce dispatch, the scores call's sibling: the
/// position part of its geometry rewrites through
/// [`K6ReduceCall::set_geometry`]; its grid (one workgroup per
/// query row and head) is position-independent.
#[derive(Debug)]
pub struct K6ReduceCall {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    grid: (u32, u32),
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    ring: Option<usize>,
    rows: usize,
    /// Diag timestamp stamp (see `crate::timestamps`); `None`
    /// unless the context carries a recorder.
    diag: Option<crate::timestamps::DiagStamp>,
}

impl K6ReduceCall {
    /// Record this call's dispatch into `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("k6 attention reduce"),
            timestamp_writes: None,
        });
        self.encode_into(&mut pass);
    }

    /// Record this dispatch into an already-open compute
    /// `pass`: the composition form the device-resident
    /// session uses to chain a whole forward into one pass
    /// per segment (wgpu inserts the hazard barriers
    /// between dispatches inside the pass).
    pub fn encode_into(&self, pass: &mut wgpu::ComputePass<'_>) {
        let slot = self.diag.as_ref().and_then(|d| d.begin(pass));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.grid.0, self.grid.1, 1);
        if let (Some(d), Some(s)) = (&self.diag, slot) {
            d.end(pass, s);
        }
    }

    /// Point the reduce at a new position window: `stored`
    /// entries, the oldest at absolute position `first_pos`.
    /// Same queue-ordering contract as the scores call's setter.
    pub fn set_geometry(&mut self, ctx: &GpuContext, stored: usize, first_pos: usize) {
        let params: [u32; 9] = [
            self.q_heads as u32,
            self.kv_heads as u32,
            self.head_dim as u32,
            stored as u32,
            first_pos as u32,
            self.window.map_or(0, |w| w as u32),
            self.grid.0,
            self.ring.map_or(0, |r| r as u32),
            self.rows as u32,
        ];
        let param_bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        ctx.queue.write_buffer(&self.params, 0, &param_bytes);
    }
}

/// One prepared flash dispatch: the fused scores + online
/// softmax + reduce for session calls of any shape. The position
/// part of its geometry rewrites through
/// [`K6FlashCall::set_geometry`]; its grid (one workgroup per
/// query row and head) is position-independent, like the
/// reduce call's.
#[derive(Debug)]
pub struct K6FlashCall {
    pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    params: wgpu::Buffer,
    grid: (u32, u32),
    rows: usize,
    q_heads: usize,
    kv_heads: usize,
    head_dim: usize,
    window: Option<usize>,
    ring: Option<usize>,
    /// Diag timestamp stamp (see `crate::timestamps`); `None`
    /// unless the context carries a recorder.
    diag: Option<crate::timestamps::DiagStamp>,
}

impl K6FlashCall {
    /// Record this call's dispatch into `encoder`.
    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("k6 attention flash"),
            timestamp_writes: None,
        });
        self.encode_into(&mut pass);
    }

    /// Record this dispatch into an already-open compute
    /// `pass`: the composition form the device-resident
    /// session uses to chain a whole forward into one pass
    /// per segment (wgpu inserts the hazard barriers
    /// between dispatches inside the pass).
    pub fn encode_into(&self, pass: &mut wgpu::ComputePass<'_>) {
        let slot = self.diag.as_ref().and_then(|d| d.begin(pass));
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.bind_group, &[]);
        pass.dispatch_workgroups(self.grid.0, self.grid.1, 1);
        if let (Some(d), Some(s)) = (&self.diag, slot) {
            d.end(pass, s);
        }
    }

    /// Point the flash at a new position window: `stored`
    /// entries are visible, the oldest at absolute position
    /// `first_pos`, the query rows starting at `start_pos`.
    /// Same queue-ordering contract as the scores call's
    /// setter.
    pub fn set_geometry(
        &mut self,
        ctx: &GpuContext,
        stored: usize,
        first_pos: usize,
        start_pos: usize,
    ) {
        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let params: [u32; 11] = [
            self.rows as u32,
            self.q_heads as u32,
            self.kv_heads as u32,
            self.head_dim as u32,
            stored as u32,
            first_pos as u32,
            start_pos as u32,
            self.window.map_or(0, |w| w as u32),
            self.ring.map_or(0, |r| r as u32),
            scale.to_bits(),
            self.grid.0,
        ];
        let param_bytes: Vec<u8> = params.iter().flat_map(|v| v.to_le_bytes()).collect();
        ctx.queue.write_buffer(&self.params, 0, &param_bytes);
    }
}

/// The compiled K6 pipelines (scores, reduce, and the fused
/// flash form, plus the staged flash form when the device
/// grants its workgroup-memory set).
#[derive(Debug)]
pub struct K6Pipeline {
    scores: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    flash: wgpu::ComputePipeline,
    /// The staged flash form (see [`FLASH_STAGED_SHADER`]);
    /// `None` on a device granting less workgroup storage
    /// than [`FLASH_STAGED_LDS_BYTES`], with the absence
    /// logged at construction. Routing to it is the
    /// backend's config (see `WGPU_COMPUTE_FLASH_STAGED` in
    /// `crate::compute`), never this struct's decision.
    flash_staged: Option<wgpu::ComputePipeline>,
    /// The shipped flash form over f16 KV (see
    /// [`FLASH_F16_SHADER`]): serves layers whose storage
    /// is [`KvStorage::F16`], selected per layer at
    /// prepare time from the layer's own format, so an
    /// f32 layer can never bind it (and vice versa).
    flash_f16: wgpu::ComputePipeline,
    /// The staged flash form over f16 KV (see
    /// [`FLASH_STAGED_F16_SHADER`]); `None` under exactly
    /// the staged form's workgroup-storage condition (its
    /// staging set is the same f32 tile, so the same
    /// [`FLASH_STAGED_LDS_BYTES`] bound applies).
    flash_staged_f16: Option<wgpu::ComputePipeline>,
}

impl K6Pipeline {
    /// Compile the K6 pipelines on `device`.
    ///
    /// # Errors
    ///
    /// [`WgpuError::Pipeline`] when wgpu rejects a shader.
    pub fn new(device: &wgpu::Device) -> Result<Self> {
        let build = |source: &str, entry: &'static str, label: &'static str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let scores = build(SCORES_SHADER, "scores_main", "k6 attention scores");
        let reduce = build(REDUCE_SHADER, "reduce_main", "k6 attention reduce");
        let flash = build(FLASH_SHADER, "flash_main", "k6 attention flash");
        // The f16 flash twin: built unconditionally like
        // its f32 sibling (its only workgroup memory is
        // the same 256-float score tile), so a defect in
        // the packed-load path fails at construction,
        // not on first f16 use. It serves only layers
        // whose storage is f16; building it costs one
        // shader compile and changes nothing about the
        // f32 path.
        let flash_f16_src = flash_f16_source();
        let flash_f16 = build(&flash_f16_src, "flash_f16_main", "k6 attention flash f16");
        // The staged flash form is optional on the K13
        // terms: a device granting less workgroup storage
        // than its staging set does not build it, and the
        // session keeps the shipped flash form there. A
        // device that does grant the set builds it
        // unconditionally, so a shader defect fails at
        // construction, not on first routed use. The
        // staged f16 twin shares the condition: its
        // staging set is the same f32 tile, so the same
        // bound applies.
        let granted = device.limits().max_compute_workgroup_storage_size;
        let flash_staged = if granted >= FLASH_STAGED_LDS_BYTES {
            Some(build(
                FLASH_STAGED_SHADER,
                "flash_staged_main",
                "k6 attention flash staged",
            ))
        } else {
            dbg_log!(
                "k6 flash staged unavailable: device grants {granted} bytes of \
                 workgroup storage, below the staged set's {FLASH_STAGED_LDS_BYTES} bytes"
            );
            None
        };
        let flash_staged_f16 = if granted >= FLASH_STAGED_LDS_BYTES {
            let src = flash_staged_f16_source();
            Some(build(
                &src,
                "flash_staged_f16_main",
                "k6 attention flash staged f16",
            ))
        } else {
            None
        };
        dbg_log!("k6 pipelines built");
        Ok(K6Pipeline {
            scores,
            reduce,
            flash,
            flash_staged,
            flash_f16,
            flash_staged_f16,
        })
    }

    /// Whether the staged flash form was built on this
    /// device (see [`FLASH_STAGED_SHADER`]). The session
    /// consults this alongside the backend's routing switch;
    /// an unavailable staged form is a silent-by-construction
    /// fallback to the shipped flash, with the absence
    /// already named in the construction log above and in
    /// the backend's config line.
    #[must_use]
    pub fn flash_staged_available(&self) -> bool {
        self.flash_staged.is_some()
    }

    /// Validate the geometry both kernels are about to run.
    fn check_geom(geom: &AttendGeom) -> Result<()> {
        if geom.rows == 0 || geom.stored == 0 {
            return Err(WgpuError::InvalidTensor {
                name: "k6 attention".to_string(),
                detail: format!(
                    "rows {} and stored {} must both be at least 1",
                    geom.rows, geom.stored
                ),
            });
        }
        if geom.q_heads == 0 || geom.kv_heads == 0 || geom.q_heads % geom.kv_heads != 0 {
            return Err(WgpuError::InvalidTensor {
                name: "k6 attention".to_string(),
                detail: format!(
                    "q_heads {} over kv_heads {} cannot group",
                    geom.q_heads, geom.kv_heads
                ),
            });
        }
        if geom.first_pos > geom.start_pos {
            return Err(WgpuError::InvalidTensor {
                name: "k6 attention".to_string(),
                detail: format!(
                    "oldest stored position {} is ahead of the first query \
                     position {}: the first row would attend to no key and \
                     its softmax sum would be zero",
                    geom.first_pos, geom.start_pos
                ),
            });
        }
        if let Some(window) = geom.window {
            if geom.first_pos + geom.stored + window <= geom.start_pos + geom.rows {
                return Err(WgpuError::InvalidTensor {
                    name: "k6 attention".to_string(),
                    detail: format!(
                        "window {window} over {} stored positions from {} leaves \
                         the last query row (position {}) with no visible key: \
                         its softmax sum would be zero",
                        geom.stored,
                        geom.first_pos,
                        geom.start_pos + geom.rows - 1
                    ),
                });
            }
        }
        if geom.head_dim == 0 || geom.head_dim > REDUCE_LANES as usize {
            return Err(WgpuError::InvalidTensor {
                name: "k6 attention".to_string(),
                detail: format!(
                    "head_dim {} is outside 1..={REDUCE_LANES}: the reduce workgroup \
                     is one lane per channel, so a wider head refuses by name here \
                     instead of truncating",
                    geom.head_dim
                ),
            });
        }
        Ok(())
    }

    /// Refuse a two-pass prepare over a layer whose KV
    /// is stored f16: the scores and reduce shaders read
    /// `array<f32>` KV and have no f16 twin, by design.
    /// The two-pass form serves the trait path, whose
    /// state is f32 by construction, so an f16 layer can
    /// only arrive here through a wiring mistake; naming
    /// it beats binding a packed buffer to an f32 shader
    /// and reading garbage. The flash forms are the f16
    /// readers (see [`FLASH_F16_SHADER`]).
    fn check_two_pass_storage(kv: &LayerKv, form: &str) -> Result<()> {
        if kv.storage == KvStorage::F16 {
            return Err(WgpuError::InvalidTensor {
                name: format!("k6 attention {form}"),
                detail: "the layer's kv is stored f16; the two-pass form reads f32 kv \
                         only. f16 kv is served by the flash forms (prepare_flash and \
                         prepare_flash_staged)"
                    .to_string(),
            });
        }
        Ok(())
    }

    /// Prepare a scores dispatch: `q` (device buffer, `[rows,
    /// q_width]`) against the layer's resident keys, writing the
    /// `[rows, q_heads, stored]` scores into the caller's
    /// `scores_buf` (sized for the largest geometry the caller
    /// will set through the returned call).
    ///
    /// # Errors
    ///
    /// [`WgpuError::InvalidTensor`] on an unusable geometry,
    /// or on a layer whose KV is stored f16 (see
    /// [`Self::check_two_pass_storage`]).
    pub fn prepare_scores(
        &self,
        ctx: &GpuContext,
        q: &wgpu::Buffer,
        kv: &LayerKv,
        scores_buf: &wgpu::Buffer,
        geom: &AttendGeom,
    ) -> Result<K6ScoresCall> {
        Self::check_geom(geom)?;
        Self::check_two_pass_storage(kv, "scores")?;
        let params_buf = ctx.uniform_buffer("k6 scores params", &[0u8; 48]);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("k6 scores bind group"),
            layout: &self.scores.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: kv.k.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: scores_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        let mut call = K6ScoresCall {
            pipeline: self.scores.clone(),
            bind_group,
            params: params_buf,
            grid: (0, 0),
            rows: geom.rows,
            q_heads: geom.q_heads,
            kv_heads: geom.kv_heads,
            head_dim: geom.head_dim,
            window: geom.window,
            ring: geom.ring,
            diag: ctx.diag_stamp(crate::timestamps::DispatchMeta {
                kernel: "k6_attn_scores",
                rows: geom.rows as u64,
                cols: (geom.q_heads * geom.head_dim) as u64,
                quant: "",
                weight_bytes: 0,
                shape: format!(
                    "rows={} q_heads={} kv_heads={} head_dim={} window={:?}",
                    geom.rows, geom.q_heads, geom.kv_heads, geom.head_dim, geom.window
                ),
            }),
        };
        call.set_geometry(ctx, geom.stored, geom.first_pos, geom.start_pos);
        Ok(call)
    }

    /// Run the scores kernel: `q` (device buffer, `[rows,
    /// q_width]`) against the layer's resident keys, producing
    /// the `[rows, q_heads, stored]` score buffer (device-side;
    /// the reduce kernel consumes it).
    ///
    /// # Errors
    ///
    /// [`WgpuError::InvalidTensor`] on an unusable geometry.
    pub fn scores(
        &self,
        ctx: &GpuContext,
        q: &wgpu::Buffer,
        kv: &LayerKv,
        geom: &AttendGeom,
    ) -> Result<wgpu::Buffer> {
        Self::check_geom(geom)?;
        let total = geom.rows * geom.q_heads * geom.stored;
        let scores_buf = ctx.scratch_buffer("k6 scores", (total * 4) as u64);
        let call = self.prepare_scores(ctx, q, kv, &scores_buf, geom)?;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("k6 scores run"),
            });
        call.encode(&mut encoder);
        ctx.queue.submit([encoder.finish()]);
        dbg_log!(
            "k6 scores: rows={} q_heads={} stored={} first_pos={}",
            geom.rows,
            geom.q_heads,
            geom.stored,
            geom.first_pos
        );
        Ok(scores_buf)
    }

    /// Prepare a reduce dispatch over a scores buffer and the
    /// layer's resident values, writing the attention output
    /// `[rows, q_width]` into the caller's `out` buffer.
    ///
    /// # Errors
    ///
    /// [`WgpuError::InvalidTensor`] on an unusable geometry,
    /// or on a layer whose KV is stored f16 (see
    /// [`Self::check_two_pass_storage`]).
    pub fn prepare_reduce(
        &self,
        ctx: &GpuContext,
        scores: &wgpu::Buffer,
        kv: &LayerKv,
        out: &wgpu::Buffer,
        geom: &AttendGeom,
    ) -> Result<K6ReduceCall> {
        Self::check_geom(geom)?;
        Self::check_two_pass_storage(kv, "reduce")?;
        let total_wg = (geom.rows * geom.q_heads) as u64;
        let grid = crate::kernels::k1_q4k_gemv::grid_dims(total_wg);
        let params_buf = ctx.uniform_buffer("k6 reduce params", &[0u8; 36]);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("k6 reduce bind group"),
            layout: &self.reduce.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scores.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: kv.v.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        let mut call = K6ReduceCall {
            pipeline: self.reduce.clone(),
            bind_group,
            params: params_buf,
            grid,
            q_heads: geom.q_heads,
            kv_heads: geom.kv_heads,
            head_dim: geom.head_dim,
            window: geom.window,
            ring: geom.ring,
            rows: geom.rows,
            diag: ctx.diag_stamp(crate::timestamps::DispatchMeta {
                kernel: "k6_attn_reduce",
                rows: geom.rows as u64,
                cols: (geom.q_heads * geom.head_dim) as u64,
                quant: "",
                weight_bytes: 0,
                shape: format!(
                    "q_heads={} kv_heads={} head_dim={} window={:?}",
                    geom.q_heads, geom.kv_heads, geom.head_dim, geom.window
                ),
            }),
        };
        call.set_geometry(ctx, geom.stored, geom.first_pos);
        Ok(call)
    }

    /// Prepare a flash dispatch: `q` (device buffer, `[rows,
    /// q_width]`) against the layer's resident keys and
    /// values, writing the attention output `[rows, q_width]`
    /// into the caller's `out` buffer in the one fused kernel
    /// (see [`FLASH_SHADER`]). The resident session picks this
    /// form at every shape; the two-pass form remains for the
    /// trait path's step-at-a-time calls. The layer's own
    /// storage format selects the shader: an f16 layer runs
    /// [`FLASH_F16_SHADER`] (diag stamp `k6_attn_flash_f16`),
    /// an f32 layer the shipped form, so the two layouts can
    /// never be read through each other's shader.
    ///
    /// # Errors
    ///
    /// [`WgpuError::InvalidTensor`] on an unusable geometry.
    pub fn prepare_flash(
        &self,
        ctx: &GpuContext,
        q: &wgpu::Buffer,
        kv: &LayerKv,
        out: &wgpu::Buffer,
        geom: &AttendGeom,
    ) -> Result<K6FlashCall> {
        let (pipeline, kernel, bind_label) = match kv.storage {
            KvStorage::F32 => (&self.flash, "k6_attn_flash", "k6 flash bind group"),
            KvStorage::F16 => (
                &self.flash_f16,
                "k6_attn_flash_f16",
                "k6 flash f16 bind group",
            ),
        };
        self.prepare_flash_form(
            ctx,
            q,
            kv,
            out,
            geom,
            pipeline,
            kernel,
            bind_label,
            (geom.rows * geom.q_heads) as u64,
        )
    }

    /// Prepare a staged flash dispatch: the same contract,
    /// bindings, params, and output as [`Self::prepare_flash`],
    /// run through the staged shader (see
    /// [`FLASH_STAGED_SHADER`], or its f16 twin
    /// [`FLASH_STAGED_F16_SHADER`] when the layer's storage
    /// is f16): one workgroup per block of
    /// 8 query rows and Q head, K/V walked in staged blocks
    /// of 32 keys. The session routes here only when the
    /// backend's flash-staged switch is on and the call has
    /// more than one row (a one-row call would stage a block
    /// for a single active row of eight; llama routes N == 1
    /// to its scalar path on the same reasoning,
    /// ggml-vulkan.cpp's `get_fa_tuning_params`).
    ///
    /// # Errors
    ///
    /// [`WgpuError::InvalidTensor`] on an unusable geometry,
    /// or when the staged pipeline was not built on this
    /// device (workgroup storage below
    /// [`FLASH_STAGED_LDS_BYTES`]): a named refusal, never a
    /// silent substitution. Callers that want the fallback
    /// check [`Self::flash_staged_available`] first, as the
    /// session does.
    pub fn prepare_flash_staged(
        &self,
        ctx: &GpuContext,
        q: &wgpu::Buffer,
        kv: &LayerKv,
        out: &wgpu::Buffer,
        geom: &AttendGeom,
    ) -> Result<K6FlashCall> {
        // The layer's storage format selects the twin, on
        // the same terms as prepare_flash: an f16 layer
        // runs the f16 staged form (diag stamp
        // k6_attn_flash_staged_f16), an f32 layer the
        // f32 one; both share the availability condition.
        let (pipeline, kernel, bind_label, form_name) = match kv.storage {
            KvStorage::F32 => (
                self.flash_staged.as_ref(),
                "k6_attn_flash_staged",
                "k6 flash staged bind group",
                "k6 attention flash staged",
            ),
            KvStorage::F16 => (
                self.flash_staged_f16.as_ref(),
                "k6_attn_flash_staged_f16",
                "k6 flash staged f16 bind group",
                "k6 attention flash staged f16",
            ),
        };
        let Some(pipeline) = pipeline else {
            return Err(WgpuError::InvalidTensor {
                name: form_name.to_string(),
                detail: format!(
                    "the staged flash pipeline was not built on this device: \
                     its staging set needs {FLASH_STAGED_LDS_BYTES} bytes of \
                     workgroup storage"
                ),
            });
        };
        self.prepare_flash_form(
            ctx,
            q,
            kv,
            out,
            geom,
            pipeline,
            kernel,
            bind_label,
            ((geom.rows.div_ceil(8)) * geom.q_heads) as u64,
        )
    }

    /// The shared body of the two flash prepares: identical
    /// bind group, params, and call shape; the forms differ
    /// only in pipeline, diag kernel name, and dispatch grid
    /// (one workgroup per query row in the shipped form, per
    /// block of 8 query rows in the staged form).
    #[allow(clippy::too_many_arguments)]
    fn prepare_flash_form(
        &self,
        ctx: &GpuContext,
        q: &wgpu::Buffer,
        kv: &LayerKv,
        out: &wgpu::Buffer,
        geom: &AttendGeom,
        pipeline: &wgpu::ComputePipeline,
        kernel: &'static str,
        bind_label: &'static str,
        total_wg: u64,
    ) -> Result<K6FlashCall> {
        Self::check_geom(geom)?;
        let grid = crate::kernels::k1_q4k_gemv::grid_dims(total_wg);
        let params_buf = ctx.uniform_buffer("k6 flash params", &[0u8; 44]);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(bind_label),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: q.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: kv.k.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: kv.v.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: params_buf.as_entire_binding(),
                },
            ],
        });
        let mut call = K6FlashCall {
            pipeline: pipeline.clone(),
            bind_group,
            params: params_buf,
            grid,
            rows: geom.rows,
            q_heads: geom.q_heads,
            kv_heads: geom.kv_heads,
            head_dim: geom.head_dim,
            window: geom.window,
            ring: geom.ring,
            diag: ctx.diag_stamp(crate::timestamps::DispatchMeta {
                kernel,
                rows: geom.rows as u64,
                cols: (geom.q_heads * geom.head_dim) as u64,
                quant: "",
                weight_bytes: 0,
                shape: format!(
                    "rows={} q_heads={} kv_heads={} head_dim={} window={:?}",
                    geom.rows, geom.q_heads, geom.kv_heads, geom.head_dim, geom.window
                ),
            }),
        };
        call.set_geometry(ctx, geom.stored, geom.first_pos, geom.start_pos);
        Ok(call)
    }

    /// Run the reduce kernel over a scores buffer from
    /// [`K6Pipeline::scores`] and the layer's resident values,
    /// returning the attention output `[rows, q_width]` on the
    /// host.
    ///
    /// # Errors
    ///
    /// [`WgpuError::InvalidTensor`] on an unusable geometry;
    /// [`WgpuError::Readback`] on map failure.
    pub fn reduce(
        &self,
        ctx: &GpuContext,
        scores: &wgpu::Buffer,
        kv: &LayerKv,
        geom: &AttendGeom,
    ) -> Result<Vec<f32>> {
        Self::check_geom(geom)?;
        let out_elems = geom.rows * geom.q_heads * geom.head_dim;
        let out_buf = ctx.scratch_buffer("k6 attention output", (out_elems * 4) as u64);
        let call = self.prepare_reduce(ctx, scores, kv, &out_buf, geom)?;
        let mut encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("k6 reduce run"),
            });
        call.encode(&mut encoder);
        ctx.queue.submit([encoder.finish()]);
        dbg_log!(
            "k6 reduce: rows={} q_heads={} stored={}",
            geom.rows,
            geom.q_heads,
            geom.stored
        );
        ctx.read_f32(&out_buf, out_elems)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shaders_carry_their_entry_points() {
        assert!(SCORES_SHADER.contains("fn scores_main"));
        assert!(REDUCE_SHADER.contains("fn reduce_main"));
        assert!(FLASH_SHADER.contains("fn flash_main"));
        assert!(FLASH_STAGED_SHADER.contains("fn flash_staged_main"));
        assert!(flash_f16_source().contains("fn flash_f16_main"));
        assert!(flash_staged_f16_source().contains("fn flash_staged_f16_main"));
        // The mask sentinel and its guard must agree: scores
        // writes -1e30, the reduce skips anything at that depth.
        assert!(SCORES_SHADER.contains("-1.0e30"));
        assert!(REDUCE_SHADER.contains("-1.0e29"));
        assert!(FLASH_SHADER.contains("-1.0e30"));
        assert!(FLASH_SHADER.contains("-1.0e29"));
        assert!(FLASH_STAGED_SHADER.contains("-1.0e30"));
        assert!(FLASH_STAGED_SHADER.contains("-1.0e29"));
        assert!(flash_f16_source().contains("-1.0e30"));
        assert!(flash_f16_source().contains("-1.0e29"));
        assert!(flash_staged_f16_source().contains("-1.0e30"));
        assert!(flash_staged_f16_source().contains("-1.0e29"));
    }

    #[test]
    fn f16_flash_shaders_bind_packed_kv_and_unpack_on_read() {
        // The f16 twins bind K and V as packed words and
        // route every KV load through the shared unpack
        // helper; the f32 forms must never carry the
        // packed bindings (a swapped shader constant
        // would otherwise compile and read garbage).
        for src in [flash_f16_source(), flash_staged_f16_source()] {
            assert!(src.contains("var<storage, read> keys: array<u32>;"));
            assert!(src.contains("var<storage, read> values: array<u32>;"));
            assert!(src.contains("fn kv_load_keys("));
            assert!(src.contains("fn kv_load_values("));
            assert!(src.contains("unpack2x16float"));
            assert!(src.contains("kv_load_keys("));
            assert!(src.contains("kv_load_values("));
            assert!(!src.contains("__KV_LOAD__"));
        }
        for src in [FLASH_SHADER, FLASH_STAGED_SHADER] {
            assert!(src.contains("var<storage, read> keys: array<f32>;"));
            assert!(!src.contains("unpack2x16float"));
        }
        // The staged twin stages into the same f32 tile
        // as the f32 form: the LDS set (and the pipeline
        // availability bound) is shared, not doubled.
        let staged_f16 = flash_staged_f16_source();
        assert!(staged_f16.contains("var<workgroup> kv_tile: array<f32, 4128>;"));
        assert!(staged_f16.contains("var<workgroup> q_tile: array<f32, 1024>;"));
        assert!(staged_f16.contains("var<workgroup> s_tile: array<f32, 256>;"));
    }

    #[test]
    fn plain_shaders_validate_under_naga() {
        // The adapterless-machine shader gate, extended to
        // every plain K6 shader source the pipeline build
        // consumes: the scores, reduce, and flash shaders
        // validate alongside the staged and f16 entries
        // (see staged_shader_validates_under_naga for what
        // this does and does not prove).
        for (label, src) in [
            ("scores", SCORES_SHADER),
            ("reduce", REDUCE_SHADER),
            ("flash", FLASH_SHADER),
        ] {
            let module = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| {
                panic!("{label} WGSL parse failed: {}", e.emit_to_string(src))
            });
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} Naga validation failed: {e:?}"));
        }
    }

    #[test]
    fn f16_flash_shaders_validate_under_naga() {
        // The adapterless-machine shader gate, on the
        // spliced text the pipeline build consumes (see
        // staged_shader_validates_under_naga for what
        // this does and does not prove).
        for (label, src) in [
            ("flash f16", flash_f16_source()),
            ("flash staged f16", flash_staged_f16_source()),
        ] {
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| {
                panic!("{label} WGSL parse failed: {}", e.emit_to_string(&src))
            });
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::all(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{label} Naga validation failed: {e:?}"));
        }
    }

    #[test]
    fn kv_storage_defaults_and_byte_math() {
        // The element sizes the whole format stands on.
        assert_eq!(KvStorage::F32.elem_bytes(), 4);
        assert_eq!(KvStorage::F16.elem_bytes(), 2);
        // A state built through the plain constructor is
        // f32: the trait path's construction, unchanged.
        let pattern = [AttnLayerKind::Global, AttnLayerKind::Windowed { window: 8 }];
        let state = DeviceKv::new(&pattern, 8);
        assert_eq!(state.storage(), KvStorage::F32);
        let state16 = DeviceKv::new_with_storage(&pattern, 8, KvStorage::F16);
        assert_eq!(state16.storage(), KvStorage::F16);
    }

    #[test]
    fn staged_lds_arithmetic_matches_the_shader() {
        // The three workgroup arrays, by their declared
        // sizes: the K/V block tile (32 keys at the padded
        // 129-float stride), the query block tile (8 rows
        // at the 128-float head-dim bound), and the score
        // tile (8 rows x 32 keys). Their byte sum is the
        // constant the pipeline build gates on; a shader
        // edit that grows a tile without moving the
        // constant (or the reverse) fails here, before a
        // device with exactly-enough storage misbuilds.
        assert!(FLASH_STAGED_SHADER.contains("var<workgroup> kv_tile: array<f32, 4128>;"));
        assert!(FLASH_STAGED_SHADER.contains("var<workgroup> q_tile: array<f32, 1024>;"));
        assert!(FLASH_STAGED_SHADER.contains("var<workgroup> s_tile: array<f32, 256>;"));
        assert_eq!((4128 + 1024 + 256) * 4, FLASH_STAGED_LDS_BYTES);
        assert_eq!(FLASH_STAGED_LDS_BYTES, 21_632);
    }

    #[test]
    fn staged_shader_validates_under_naga() {
        // The strongest shader gate a machine with no GPU
        // adapter at all can run: the staged shader must
        // parse and validate under Naga, the same front end
        // wgpu feeds the driver with. This proves the WGSL
        // is well-formed and well-typed; it does not prove
        // a driver's compiler accepts it or that the
        // staging wins on hardware, which is the server
        // protocol's work (bench/flash-rework-2026-11-06.md).
        let module = naga::front::wgsl::parse_str(FLASH_STAGED_SHADER).unwrap_or_else(|e| {
            panic!(
                "staged flash WGSL parse failed: {}",
                e.emit_to_string(FLASH_STAGED_SHADER)
            )
        });
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("staged flash Naga validation failed: {e:?}"));
    }

    #[test]
    fn geom_checks_refuse_bad_shapes() {
        let mut geom = AttendGeom {
            rows: 1,
            q_heads: 32,
            kv_heads: 2,
            head_dim: 128,
            stored: 4,
            first_pos: 0,
            start_pos: 0,
            window: Some(2048),
            ring: Some(2048),
        };
        assert!(K6Pipeline::check_geom(&geom).is_ok());
        geom.head_dim = 256;
        assert!(K6Pipeline::check_geom(&geom).is_err());
        geom.head_dim = 128;
        geom.q_heads = 5;
        assert!(K6Pipeline::check_geom(&geom).is_err());
        geom.q_heads = 32;
        geom.stored = 0;
        assert!(K6Pipeline::check_geom(&geom).is_err());
    }
}
