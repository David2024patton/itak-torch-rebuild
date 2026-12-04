//! K18 Q4_K small-batch family: staging, fold, shader, and pipeline.

use super::*;

/// Workgroup storage the Q4_K staging occupies at
/// `shape`, in bytes: the packed weight words
/// (`tile_n` x 64 words), the activation words (batch
/// cap x 65 words, the skewed stride K13 introduced),
/// the weight scale pairs (`tile_n` x 8 vec2), and the
/// activation scale pairs (batch cap x 8 vec2).
#[must_use]
pub const fn q4k_small_staging_bytes(shape: &SmallShape) -> u32 {
    shape.tile_n * 64 * 4
        + SMALL_MAX_BATCH * 65 * 4
        + shape.tile_n * 8 * 8
        + SMALL_MAX_BATCH * 8 * 8
}

/// The shipped Q4_K tile for these limits (see
/// [`shipped_shape_with`]).
#[must_use]
pub fn shipped_shape_q4k(limits: &wgpu::Limits) -> Option<SmallShape> {
    shipped_shape_with(limits, q4k_small_staging_bytes)
}

/// The inner product for the Q4_K-fold families
/// (Q4_K, Q5_K): K13's generation, unrolled over the
/// eight sub-blocks at generation time so every staged
/// offset is a compile-time constant. Per sub-block:
/// sixteen DP4A dots per staged word position over the
/// thread's 4x4 sub-tile, then the per-sub-block scale
/// fold `c * (d_x * sumi) - cmin * s`.
pub(crate) fn inner_q4k_fold() -> String {
    let mut inner = String::new();
    for sub in 0..8u32 {
        let so = sub * 8;
        inner.push_str("        {\n            var isum = array<i32, 16>();\n");
        for w in 0..8 {
            for j in 0..4 {
                inner.push_str(&format!(
                    "            let xv{j}w{w} = x_qs[m{j} * 65u + {so}u + {w}u];\n"
                ));
            }
            for i in 0..4 {
                inner.push_str(&format!(
                    "            let wv{i}w{w} = w_qs[(n_sub * 4u + {i}u) * 64u + {so}u + {w}u];\n"
                ));
            }
            for i in 0..4 {
                for j in 0..4 {
                    inner.push_str(&format!(
                        "            isum[{}] += dot4I8Packed(wv{i}w{w}, xv{j}w{w});\n",
                        i * 4 + j
                    ));
                }
            }
        }
        for i in 0..4 {
            inner.push_str(&format!(
                "            let c{i} = w_sm[(n_sub * 4u + {i}u) * 8u + {sub}u];\n"
            ));
        }
        for j in 0..4 {
            inner.push_str(&format!(
                "            let dm{j} = x_ds[m{j} * 8u + {sub}u];\n"
            ));
        }
        for i in 0..4 {
            for j in 0..4 {
                inner.push_str(&format!(
                    "            acc[{}] += c{i}.x * (dm{j}.x * f32(isum[{}])) - c{i}.y * dm{j}.y;\n",
                    i * 4 + j,
                    i * 4 + j
                ));
            }
        }
        inner.push_str("        }\n");
    }
    inner
}

/// The Q4_K small-batch shader for `shape`: K13's
/// stage and fold at the small-batch geometry (see
/// the module docs).
pub(crate) fn q4k_shader(shape: &SmallShape) -> String {
    let tile_n = shape.tile_n;
    let wg = shape.workgroup;
    let w_words = tile_n * 64;
    let w_pairs = tile_n * 8;
    let x_words = SMALL_MAX_BATCH * 65;
    let x_pairs = SMALL_MAX_BATCH * 8;
    let lane_setup = fill_template(LANE_SETUP_WGSL, shape, "");
    let act_stage = fill_template(ACT_STAGE_WGSL, shape, "vec2<f32>(v.x, v.y)");
    let inner = inner_q4k_fold();
    let stores = stores_wgsl();
    format!(
        r#"struct Params {{
    blocks_per_row: u32,
    out_rows: u32,
    batch: u32,
    blocks32: u32,
}}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> qs_in: array<u32>;
@group(0) @binding(2) var<storage, read> ds_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

var<workgroup> w_qs: array<u32, {w_words}>;
// The activation tile is row-skewed (65 words per row,
// K13's bank-conflict reasoning: a wavefront's batch
// lanes read the same word of different rows, and the
// odd stride puts each lane's word in its own bank).
var<workgroup> x_qs: array<u32, {x_words}>;
var<workgroup> w_sm: array<vec2<f32>, {w_pairs}>;
var<workgroup> x_ds: array<vec2<f32>, {x_pairs}>;
{F16_TO_F32_WGSL}{SCALE_MIN_K4_WGSL}
@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
{lane_setup}    for (var blk = 0u; blk < params.blocks_per_row; blk++) {{
        // Stage the tile's packed weight words and scale
        // pairs for this super-block column (K13's stage,
        // verbatim): task (n, g) owns output row n's four
        // word-groups; group g's eight raw words pack into
        // sub-blocks 2g (low nibbles) and 2g + 1 (high
        // nibbles). Rows past the tensor's end stage
        // zeros.
        for (var task = lane; task < {tile_n}u * 4u; task += {wg}u) {{
            let n = task / 4u;
            let g = task % 4u;
            let gn = tile_n0 + n;
            if (gn < params.out_rows) {{
                let bw = (gn * params.blocks_per_row + blk) * {BLOCK_WORDS_Q4K}u;
                let hw = weights[bw];
                let dd = f16_to_f32(hw & 0xffffu);
                let ddm = f16_to_f32(hw >> 16u);
                let sw = array<u32, 3>(weights[bw + 1u], weights[bw + 2u], weights[bw + 3u]);
                for (var h2 = 0u; h2 < 2u; h2++) {{
                    let j = g * 2u + h2;
                    let sm = scale_min_k4(j, sw);
                    w_sm[n * 8u + j] = vec2<f32>(dd * f32(sm.x), ddm * f32(sm.y));
                }}
                for (var w = 0u; w < 8u; w++) {{
                    let raw = weights[bw + 4u + g * 8u + w];
                    w_qs[(n * 8u + g * 2u) * 8u + w] = raw & 0x0f0f0f0fu;
                    w_qs[(n * 8u + g * 2u + 1u) * 8u + w] = (raw >> 4u) & 0x0f0f0f0fu;
                }}
            }} else {{
                for (var h2 = 0u; h2 < 2u; h2++) {{
                    w_sm[n * 8u + g * 2u + h2] = vec2<f32>(0.0);
                }}
                for (var w = 0u; w < 8u; w++) {{
                    w_qs[(n * 8u + g * 2u) * 8u + w] = 0u;
                    w_qs[(n * 8u + g * 2u + 1u) * 8u + w] = 0u;
                }}
            }}
        }}
{act_stage}        // Inner: the eight sub-blocks, unrolled at
        // generation time (constant staged offsets).
{inner}        workgroupBarrier();
    }}
{stores}}}
"#
    )
}

small_pipeline!(
    /// The compiled K18 Q4_K small-batch pipeline.
    /// Compilation happens at backend construction,
    /// like every kernel in this crate.
    K18Q4KPipeline, K1Weights, "q4k",
    q4k_small_staging_bytes, q4k_shader,
    "k18 q4_k small shader", "k18 q4_k small pipeline", "k18 q4_k small"
);
