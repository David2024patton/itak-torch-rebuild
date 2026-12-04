//! K18 Q5_K small-batch family: staging, shader, and pipeline.

use super::*;

use super::q4k::inner_q4k_fold;

/// Workgroup storage the Q5_K staging occupies at
/// `shape`: the same layout as Q4_K's (packed assembled
/// bytes, vec2 scale pairs), so the same bytes.
#[must_use]
pub const fn q5k_small_staging_bytes(shape: &SmallShape) -> u32 {
    q4k_small_staging_bytes(shape)
}

/// The shipped Q5_K tile for these limits (see
/// [`shipped_shape_with`]).
#[must_use]
pub fn shipped_shape_q5k(limits: &wgpu::Limits) -> Option<SmallShape> {
    shipped_shape_with(limits, q5k_small_staging_bytes)
}

/// The Q5_K small-batch shader for `shape`: the Q4_K
/// form's tiling and fold, with the stage assembling
/// each element's 5-bit quant into its own byte (a
/// `ql` nibble plus one bit of the shared `qh` plane:
/// bit `j` of `qh[l]` belongs to sub-block `j`), packed
/// four per word for `dot4I8Packed`, K14's assembly
/// idiom.
pub(crate) fn q5k_shader(shape: &SmallShape) -> String {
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
// K13's bank-conflict reasoning).
var<workgroup> x_qs: array<u32, {x_words}>;
var<workgroup> w_sm: array<vec2<f32>, {w_pairs}>;
var<workgroup> x_ds: array<vec2<f32>, {x_pairs}>;
{F16_TO_F32_WGSL}{SCALE_MIN_K4_WGSL}
@compute @workgroup_size({wg})
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {{
{lane_setup}    for (var blk = 0u; blk < params.blocks_per_row; blk++) {{
        // Stage the tile's assembled weight words and
        // scale pairs for this super-block column. Task
        // (n, j) owns output row n's sub-block j: the
        // ql plane starts at word 12 of the block, the
        // qh plane at word 4; sub-block j reads group
        // g = j / 2's ql words (low nibbles for even j,
        // high for odd) and bit j of each qh byte. Rows
        // past the tensor's end stage zeros.
        for (var task = lane; task < {tile_n}u * 8u; task += {wg}u) {{
            let n = task / 8u;
            let j = task % 8u;
            let gn = tile_n0 + n;
            if (gn < params.out_rows) {{
                let bw = (gn * params.blocks_per_row + blk) * {BLOCK_WORDS_Q5K}u;
                let hw = weights[bw];
                let dd = f16_to_f32(hw & 0xffffu);
                let ddm = f16_to_f32(hw >> 16u);
                let sw = array<u32, 3>(weights[bw + 1u], weights[bw + 2u], weights[bw + 3u]);
                let sm = scale_min_k4(j, sw);
                w_sm[n * 8u + j] = vec2<f32>(dd * f32(sm.x), ddm * f32(sm.y));
                let g = j / 2u;
                let high = (j & 1u) == 1u;
                for (var w = 0u; w < 8u; w++) {{
                    let qlb = unpack4xU8(weights[bw + 12u + g * 8u + w]);
                    let qhb = unpack4xU8(weights[bw + 4u + w]);
                    let nibs = select(qlb & vec4<u32>(0xfu), (qlb >> vec4<u32>(4u)) & vec4<u32>(0xfu), vec4<bool>(high));
                    let q = nibs | (((qhb >> vec4<u32>(j)) & vec4<u32>(1u)) << vec4<u32>(4u));
                    w_qs[(n * 8u + j) * 8u + w] = pack4xU8(q);
                }}
            }} else {{
                w_sm[n * 8u + j] = vec2<f32>(0.0);
                for (var w = 0u; w < 8u; w++) {{
                    w_qs[(n * 8u + j) * 8u + w] = 0u;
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
    /// The compiled K18 Q5_K small-batch pipeline.
    /// Compilation happens at backend construction,
    /// like every kernel in this crate.
    K18Q5KPipeline, K3Weights, "q5k",
    q5k_small_staging_bytes, q5k_shader,
    "k18 q5_k small shader", "k18 q5_k small pipeline", "k18 q5_k small"
);
