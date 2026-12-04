//! K18 Q6_K small-batch family: staging, fold, shader, and pipeline.

use super::*;

/// Workgroup storage the Q6_K staging occupies at
/// `shape`, in bytes: like Q4_K's but the activation
/// scale entries are vec4 (this family reads the half
/// sums), which is what pushes tile 32 sixty-four bytes
/// past a default-limits grant.
#[must_use]
pub const fn q6k_small_staging_bytes(shape: &SmallShape) -> u32 {
    shape.tile_n * 64 * 4
        + SMALL_MAX_BATCH * 65 * 4
        + shape.tile_n * 8 * 8
        + SMALL_MAX_BATCH * 8 * 16
}

/// The shipped Q6_K tile for these limits (see
/// [`shipped_shape_with`]).
#[must_use]
pub fn shipped_shape_q6k(limits: &wgpu::Limits) -> Option<SmallShape> {
    shipped_shape_with(limits, q6k_small_staging_bytes)
}

/// The inner product for Q6_K: K14's generation. Per
/// sub-block: exact integer dots over the two
/// 16-element halves, then the per-half fold
/// `d * sc_h * (d_x * sumi_h - 32 * sh_h)`.
pub(crate) fn inner_q6k_fold() -> String {
    let mut inner = String::new();
    for sub in 0..8u32 {
        let so = sub * 8;
        inner.push_str(
            "        {\n            var isum_lo = array<i32, 16>();\n            var isum_hi = array<i32, 16>();\n",
        );
        for w in 0..8 {
            let acc_name = if w < 4 { "isum_lo" } else { "isum_hi" };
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
                        "            {acc_name}[{}] += dot4I8Packed(wv{i}w{w}, xv{j}w{w});\n",
                        i * 4 + j
                    ));
                }
            }
        }
        for i in 0..4 {
            inner.push_str(&format!(
                "            let sc{i} = w_sc[(n_sub * 4u + {i}u) * 8u + {sub}u];\n"
            ));
        }
        for j in 0..4 {
            inner.push_str(&format!(
                "            let dm{j} = x_ds[m{j} * 8u + {sub}u];\n"
            ));
        }
        for i in 0..4 {
            for j in 0..4 {
                let idx = i * 4 + j;
                inner.push_str(&format!(
                    "            acc[{idx}] += sc{i}.x * (dm{j}.x * f32(isum_lo[{idx}]) - 32.0 * dm{j}.z)\n                         + sc{i}.y * (dm{j}.x * f32(isum_hi[{idx}]) - 32.0 * dm{j}.w);\n"
                ));
            }
        }
        inner.push_str("        }\n");
    }
    inner
}

/// The Q6_K small-batch shader for `shape`: K14's
/// stage and per-half fold at the small-batch
/// geometry.
pub(crate) fn q6k_shader(shape: &SmallShape) -> String {
    let tile_n = shape.tile_n;
    let wg = shape.workgroup;
    let w_words = tile_n * 64;
    let w_pairs = tile_n * 8;
    let x_words = SMALL_MAX_BATCH * 65;
    let x_pairs = SMALL_MAX_BATCH * 8;
    let lane_setup = fill_template(LANE_SETUP_WGSL, shape, "");
    let act_stage = fill_template(ACT_STAGE_WGSL, shape, "v");
    let inner = inner_q6k_fold();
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
// K13's bank-conflict reasoning).
var<workgroup> x_qs: array<u32, {x_words}>;
var<workgroup> w_sc: array<vec2<f32>, {w_pairs}>;
var<workgroup> x_ds: array<vec4<f32>, {x_pairs}>;
{F16_TO_F32_WGSL}
// One signed sub-block scale: byte `j` of the block's 16-byte
// scale plane, whose four words the caller loaded. The shift
// through the top byte sign-extends the int8.
fn scale_at(scw: array<u32, 4>, j: u32) -> f32 {{
    let b = (scw[j >> 2u] >> (8u * (j & 3u))) & 0xffu;
    return f32(bitcast<i32>(b << 24u) >> 24);
}}

@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
{lane_setup}    for (var blk = 0u; blk < params.blocks_per_row; blk++) {{
        // Stage the tile's packed weight words and scale
        // pairs for this super-block column (K14's stage,
        // verbatim): task (n, j) owns output row n's
        // sub-block j; it assembles the 6-bit quants into
        // bytes (a ql nibble plus two qh bits) and packs
        // four per word. Rows past the tensor's end stage
        // zeros.
        for (var task = lane; task < {tile_n}u * 8u; task += {wg}u) {{
            let n = task / 8u;
            let j = task % 8u;
            let gn = tile_n0 + n;
            if (gn < params.out_rows) {{
                let bw = (gn * params.blocks_per_row + blk) * {BLOCK_WORDS_Q6K_DEV}u;
                let d = f16_to_f32(weights[bw + 52u] & 0xffffu);
                let scw = array<u32, 4>(
                    weights[bw + 48u], weights[bw + 49u],
                    weights[bw + 50u], weights[bw + 51u],
                );
                let h = j / 4u;
                let s = j % 4u;
                let ql_base = bw + h * 16u + (s & 1u) * 8u;
                let qh_base = bw + 32u + h * 8u;
                let shift = (s & 1u) * 2u + (s >> 1u) * 4u;
                let high = s >= 2u;
                for (var w = 0u; w < 8u; w++) {{
                    let qlb = unpack4xU8(weights[ql_base + w]);
                    let qhb = unpack4xU8(weights[qh_base + w]);
                    let nibs = select(qlb & vec4<u32>(0xfu), (qlb >> vec4<u32>(4u)) & vec4<u32>(0xfu), vec4<bool>(high));
                    let q = nibs | (((qhb >> vec4<u32>(shift)) & vec4<u32>(3u)) << vec4<u32>(4u));
                    w_qs[(n * 8u + j) * 8u + w] = pack4xU8(q);
                }}
                w_sc[n * 8u + j] = vec2<f32>(
                    d * scale_at(scw, h * 8u + 2u * s),
                    d * scale_at(scw, h * 8u + 1u + 2u * s));
            }} else {{
                for (var w = 0u; w < 8u; w++) {{
                    w_qs[(n * 8u + j) * 8u + w] = 0u;
                }}
                w_sc[n * 8u + j] = vec2<f32>(0.0);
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
    /// The compiled K18 Q6_K small-batch pipeline.
    /// Compilation happens at backend construction,
    /// like every kernel in this crate.
    K18Q6KPipeline, K2Weights, "q6k",
    q6k_small_staging_bytes, q6k_shader,
    "k18 q6_k small shader", "k18 q6_k small pipeline", "k18 q6_k small"
);
