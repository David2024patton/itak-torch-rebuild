//! Integer-dot throughput probe: the evidence for whether
//! WGSL's packed i8 dot actually reaches the hardware's
//! integer dot instruction on this backend (RADV's
//! `v_dot4_i32_i8`), rather than naga decomposing it into
//! scalar integer multiplies.
//!
//! Three register-loop kernels, identical launch geometry
//! and trip counts, so their rates are directly comparable:
//!
//! - `packed`: one `dot4I8Packed` per step (4 int MACs).
//! - `unpack`: `unpack4xI8` into a `vec4<i32>` and a vector
//!   dot per step (the same 4 int MACs, if the compiler keeps
//!   them vectorized; if it scalarizes them, this collapses).
//! - `fp32`: two fused multiply-adds per step (4 FLOPs),
//!   the FP32 reference rate.
//!
//! Every arm runs 8 independent accumulator chains,
//! round-robined by step (and, in the packed arm, 8
//! independent LCG input streams), so no arm's rate is
//! bound by one chain's latency: what is measured is
//! issue throughput. Against that structure the rule is:
//! a packed rate well above the fp32 FMA rate (per step)
//! means the integer dot instruction is doing the work:
//! a packed rate well above the fp32 FMA rate (per step) is
//! the signal this probe can actually give: it shows the
//! packed form is not scalarized to the fp32 pipe's rate.
//! This probe measures aggregate throughput only; it does not
//! measure a per-clock or per-lane issue rate, and no such
//! rate is claimed here. A packed rate near the fp32
//! rate means the "integer path" is scalar multiplies in
//! disguise, and the MMQ kernels' measured rate must be
//! read with that in mind. (The earlier single-chain form
//! of this probe measured a serial dependency chain's
//! latency, not throughput, and its rates cannot be read
//! with this rule.) The loop bodies mix the step index
//! into the inputs so nothing constant-folds, and each
//! thread writes one word at the end so nothing
//! dead-code-eliminates.
//!
//! Usage: dp4a_probe [--iters N] [--steps N]

use std::process::ExitCode;
use std::time::Instant;

use wgpu_compute::{DetectPolicy, WgpuCompute, WgpuError};

fn arg(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

const SHADER: &str = "
@group(0) @binding(0) var<storage, read_write> sink: array<i32, 1048576>;

const STEPS: u32 = __STEPS__u;

@compute @workgroup_size(256)
fn packed_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // 8 independent LCG streams and 8 independent
    // accumulators, round-robined by step: no chain is
    // long enough to bind the rate, so the loop measures
    // issue throughput, not latency.
    var a0: u32 = 0x01020304u + idx;
    var a1: u32 = 0x11121314u + idx;
    var a2: u32 = 0x21222324u + idx;
    var a3: u32 = 0x31323334u + idx;
    var a4: u32 = 0x41424344u + idx;
    var a5: u32 = 0x51525354u + idx;
    var a6: u32 = 0x61626364u + idx;
    var a7: u32 = 0x71727374u + idx;
    var b: u32 = 0x05060708u;
    var acc0: i32 = 0;
    var acc1: i32 = 0;
    var acc2: i32 = 0;
    var acc3: i32 = 0;
    var acc4: i32 = 0;
    var acc5: i32 = 0;
    var acc6: i32 = 0;
    var acc7: i32 = 0;
    for (var i = 0u; i < STEPS; i += 8u) {
        a0 = a0 * 1664525u + 1013904223u;
        acc0 += dot4I8Packed(a0, b);
        a1 = a1 * 1664525u + 1013904223u;
        acc1 += dot4I8Packed(a1, b);
        a2 = a2 * 1664525u + 1013904223u;
        acc2 += dot4I8Packed(a2, b);
        a3 = a3 * 1664525u + 1013904223u;
        acc3 += dot4I8Packed(a3, b);
        a4 = a4 * 1664525u + 1013904223u;
        acc4 += dot4I8Packed(a4, b);
        a5 = a5 * 1664525u + 1013904223u;
        acc5 += dot4I8Packed(a5, b);
        a6 = a6 * 1664525u + 1013904223u;
        acc6 += dot4I8Packed(a6, b);
        a7 = a7 * 1664525u + 1013904223u;
        acc7 += dot4I8Packed(a7, b);
    }
    sink[idx] = acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7;
}

@compute @workgroup_size(256)
fn unpack_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    var a0: u32 = 0x01020304u + idx;
    var a1: u32 = 0x11121314u + idx;
    var a2: u32 = 0x21222324u + idx;
    var a3: u32 = 0x31323334u + idx;
    var a4: u32 = 0x41424344u + idx;
    var a5: u32 = 0x51525354u + idx;
    var a6: u32 = 0x61626364u + idx;
    var a7: u32 = 0x71727374u + idx;
    let b = vec4<i32>(5, 6, 7, 8);
    var acc0: i32 = 0;
    var acc1: i32 = 0;
    var acc2: i32 = 0;
    var acc3: i32 = 0;
    var acc4: i32 = 0;
    var acc5: i32 = 0;
    var acc6: i32 = 0;
    var acc7: i32 = 0;
    for (var i = 0u; i < STEPS; i += 8u) {
        a0 = a0 * 1664525u + 1013904223u;
        acc0 += dot(unpack4xI8(a0), b);
        a1 = a1 * 1664525u + 1013904223u;
        acc1 += dot(unpack4xI8(a1), b);
        a2 = a2 * 1664525u + 1013904223u;
        acc2 += dot(unpack4xI8(a2), b);
        a3 = a3 * 1664525u + 1013904223u;
        acc3 += dot(unpack4xI8(a3), b);
        a4 = a4 * 1664525u + 1013904223u;
        acc4 += dot(unpack4xI8(a4), b);
        a5 = a5 * 1664525u + 1013904223u;
        acc5 += dot(unpack4xI8(a5), b);
        a6 = a6 * 1664525u + 1013904223u;
        acc6 += dot(unpack4xI8(a6), b);
        a7 = a7 * 1664525u + 1013904223u;
        acc7 += dot(unpack4xI8(a7), b);
    }
    sink[idx] = acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7;
}

@compute @workgroup_size(256)
fn fp32_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    // 8 independent (a, acc) chains, round-robined by step,
    // as in the integer arms.
    var a0: f32 = 1.0009765625 + f32(idx) * 0.0000001;
    var a1: f32 = 1.0019531250 + f32(idx) * 0.0000002;
    var a2: f32 = 1.0029296875 + f32(idx) * 0.0000003;
    var a3: f32 = 1.0039062500 + f32(idx) * 0.0000004;
    var a4: f32 = 1.0048828125 + f32(idx) * 0.0000005;
    var a5: f32 = 1.0058593750 + f32(idx) * 0.0000006;
    var a6: f32 = 1.0068359375 + f32(idx) * 0.0000007;
    var a7: f32 = 1.0078125000 + f32(idx) * 0.0000008;
    var acc0: f32 = 0.0;
    var acc1: f32 = 0.0;
    var acc2: f32 = 0.0;
    var acc3: f32 = 0.0;
    var acc4: f32 = 0.0;
    var acc5: f32 = 0.0;
    var acc6: f32 = 0.0;
    var acc7: f32 = 0.0;
    for (var i = 0u; i < STEPS; i += 8u) {
        acc0 = a0 * acc0 + 1.0000001;
        a0 = a0 * 1.0000001 + 0.0000001;
        acc1 = a1 * acc1 + 1.0000002;
        a1 = a1 * 1.0000002 + 0.0000002;
        acc2 = a2 * acc2 + 1.0000003;
        a2 = a2 * 1.0000003 + 0.0000003;
        acc3 = a3 * acc3 + 1.0000004;
        a3 = a3 * 1.0000004 + 0.0000004;
        acc4 = a4 * acc4 + 1.0000005;
        a4 = a4 * 1.0000005 + 0.0000005;
        acc5 = a5 * acc5 + 1.0000006;
        a5 = a5 * 1.0000006 + 0.0000006;
        acc6 = a6 * acc6 + 1.0000007;
        a6 = a6 * 1.0000007 + 0.0000007;
        acc7 = a7 * acc7 + 1.0000008;
        a7 = a7 * 1.0000008 + 0.0000008;
    }
    sink[idx] = i32(acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7);
}
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let iters: u32 = arg(&args, "--iters")
        .and_then(|s| s.parse().ok())
        .unwrap_or(20);
    let steps: u32 = arg(&args, "--steps")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    // The arms run 8 round-robined chains per loop trip, so
    // the trip count is a whole number of 8-step blocks.
    let steps = steps.div_ceil(8) * 8;
    let backend = match WgpuCompute::with_policy(&DetectPolicy::default()) {
        Ok(b) => b,
        Err(WgpuError::NoSuitableAdapter { seen, .. }) => {
            println!(
                "SKIP: no suitable GPU on this machine (enumerated: [{}])",
                seen.join("; ")
            );
            return ExitCode::from(77);
        }
        Err(e) => {
            eprintln!("backend construction failed: {e}");
            return ExitCode::from(2);
        }
    };
    let ctx = backend.context();
    println!("adapter: {}", ctx.adapter.name);
    let threads: u64 = 1_048_576;
    let workgroups = (threads / 256) as u32;
    let src = SHADER.replace("__STEPS__", &steps.to_string());
    let module = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dp4a probe"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
    let sink = ctx.scratch_buffer("dp4a sink", threads * 4);
    let layout = ctx
        .device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dp4a probe layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
    let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("dp4a probe bind group"),
        layout: &layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: sink.as_entire_binding(),
        }],
    });
    let pipe_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dp4a probe pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
    for (name, entry) in [
        ("packed dot4I8Packed", "packed_main"),
        ("unpack vec4<i32> dot", "unpack_main"),
        ("fp32 fma", "fp32_main"),
    ] {
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: Some(&pipe_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
        let run = |ctx: &wgpu_compute::GpuContext| {
            let mut encoder = ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("dp4a probe pass"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("dp4a probe"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(workgroups, 1, 1);
            }
            ctx.queue.submit([encoder.finish()]);
        };
        for _ in 0..3 {
            run(ctx);
        }
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll after warmup");
        let start = Instant::now();
        for _ in 0..iters {
            run(ctx);
        }
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll after timed loop");
        let secs = start.elapsed().as_secs_f64() / f64::from(iters);
        let steps_done = threads * u64::from(steps);
        if name.starts_with("fp32") {
            let tflops = steps_done as f64 * 4.0 / secs / 1e12;
            println!("{name:<22} {:>8.3} ms  {tflops:>7.2} TFLOPS", secs * 1e3);
        } else {
            let tops = steps_done as f64 * 4.0 / secs / 1e12;
            println!(
                "{name:<22} {:>8.3} ms  {tops:>7.2} TOPS (int8 MAC)",
                secs * 1e3
            );
        }
    }
    ExitCode::SUCCESS
}
