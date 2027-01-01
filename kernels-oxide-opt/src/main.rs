//! Block-per-row kernels vs shared-memory-cached variants (row loaded once, exp stored once).
//! cols must be <= 4096 (16 KB shared row). Sweep: rows 4096, cols 256..4096.
//! Run: cargo oxide run oxide_opt

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use std::time::Instant;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= out.len()),
    )]
    pub fn softmax_block(x: &[f32], cols: u32, mut out: DisjointSlice<f32>) {
        static mut SMAX: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SSUM: SharedArray<f32, 8> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let c = cols as usize;
        let base = (thread::blockIdx_x() as usize) * c;
        let lane = warp::lane_id();
        let wid = tid / 32;

        let mut m = f32::NEG_INFINITY;
        let mut j = tid;
        while j < c {
            let v = x[base + j];
            if v > m {
                m = v;
            }
            j += 256;
        }
        let wm = warp::reduce_max_f32(m);
        if lane == 0 {
            unsafe {
                SMAX[wid] = wm;
            }
        }
        thread::sync_threads();
        let mut bm = f32::NEG_INFINITY;
        let mut w = 0usize;
        while w < 8 {
            let v = unsafe { SMAX[w] };
            if v > bm {
                bm = v;
            }
            w += 1;
        }

        let mut s = 0.0f32;
        j = tid;
        while j < c {
            s += (x[base + j] - bm).exp();
            j += 256;
        }
        let ws = warp::reduce_sum_f32(s);
        if lane == 0 {
            unsafe {
                SSUM[wid] = ws;
            }
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        w = 0;
        while w < 8 {
            total += unsafe { SSUM[w] };
            w += 1;
        }

        j = tid;
        while j < c {
            unsafe {
                *out.get_unchecked_mut(base + j) = (x[base + j] - bm).exp() / total;
            }
            j += 256;
        }
    }

    /// Row cached in shared memory: one global read, one exp per element, multiply by reciprocal.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= out.len()),
    )]
    pub fn softmax_smem(x: &[f32], cols: u32, mut out: DisjointSlice<f32>) {
        static mut ROW: SharedArray<f32, 4096> = SharedArray::UNINIT;
        static mut SMAX: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SSUM: SharedArray<f32, 8> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let c = cols as usize;
        let base = (thread::blockIdx_x() as usize) * c;
        let lane = warp::lane_id();
        let wid = tid / 32;

        let mut m = f32::NEG_INFINITY;
        let mut j = tid;
        while j < c {
            let v = x[base + j];
            unsafe {
                ROW[j] = v;
            }
            if v > m {
                m = v;
            }
            j += 256;
        }
        let wm = warp::reduce_max_f32(m);
        if lane == 0 {
            unsafe {
                SMAX[wid] = wm;
            }
        }
        thread::sync_threads();
        let mut bm = f32::NEG_INFINITY;
        let mut w = 0usize;
        while w < 8 {
            let v = unsafe { SMAX[w] };
            if v > bm {
                bm = v;
            }
            w += 1;
        }

        let mut s = 0.0f32;
        j = tid;
        while j < c {
            let e = (unsafe { ROW[j] } - bm).exp();
            unsafe {
                ROW[j] = e;
            }
            s += e;
            j += 256;
        }
        let ws = warp::reduce_sum_f32(s);
        if lane == 0 {
            unsafe {
                SSUM[wid] = ws;
            }
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        w = 0;
        while w < 8 {
            total += unsafe { SSUM[w] };
            w += 1;
        }
        let inv = 1.0f32 / total;

        j = tid;
        while j < c {
            unsafe {
                *out.get_unchecked_mut(base + j) = ROW[j] * inv;
            }
            j += 256;
        }
    }

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= out.len()),
    )]
    pub fn layernorm_affine_block(
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        cols: u32,
        mut out: DisjointSlice<f32>,
    ) {
        static mut SSUM: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SVAR: SharedArray<f32, 8> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let c = cols as usize;
        let base = (thread::blockIdx_x() as usize) * c;
        let lane = warp::lane_id();
        let wid = tid / 32;

        let mut s = 0.0f32;
        let mut j = tid;
        while j < c {
            s += x[base + j];
            j += 256;
        }
        let ws = warp::reduce_sum_f32(s);
        if lane == 0 {
            unsafe {
                SSUM[wid] = ws;
            }
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            total += unsafe { SSUM[w] };
            w += 1;
        }
        let mean = total / (c as f32);

        let mut v = 0.0f32;
        j = tid;
        while j < c {
            let d = x[base + j] - mean;
            v += d * d;
            j += 256;
        }
        let wv = warp::reduce_sum_f32(v);
        if lane == 0 {
            unsafe {
                SVAR[wid] = wv;
            }
        }
        thread::sync_threads();
        let mut vt = 0.0f32;
        w = 0;
        while w < 8 {
            vt += unsafe { SVAR[w] };
            w += 1;
        }
        let inv = 1.0f32 / (vt / (c as f32) + 1e-5f32).sqrt();

        j = tid;
        while j < c {
            unsafe {
                *out.get_unchecked_mut(base + j) =
                    (x[base + j] - mean) * inv * gamma[j] + beta[j];
            }
            j += 256;
        }
    }

    /// Row cached in shared memory: one global read of x.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= out.len()),
    )]
    pub fn layernorm_affine_smem(
        x: &[f32],
        gamma: &[f32],
        beta: &[f32],
        cols: u32,
        mut out: DisjointSlice<f32>,
    ) {
        static mut ROW: SharedArray<f32, 4096> = SharedArray::UNINIT;
        static mut SSUM: SharedArray<f32, 8> = SharedArray::UNINIT;
        static mut SVAR: SharedArray<f32, 8> = SharedArray::UNINIT;

        let tid = thread::threadIdx_x() as usize;
        let c = cols as usize;
        let base = (thread::blockIdx_x() as usize) * c;
        let lane = warp::lane_id();
        let wid = tid / 32;

        let mut s = 0.0f32;
        let mut j = tid;
        while j < c {
            let v = x[base + j];
            unsafe {
                ROW[j] = v;
            }
            s += v;
            j += 256;
        }
        let ws = warp::reduce_sum_f32(s);
        if lane == 0 {
            unsafe {
                SSUM[wid] = ws;
            }
        }
        thread::sync_threads();
        let mut total = 0.0f32;
        let mut w = 0usize;
        while w < 8 {
            total += unsafe { SSUM[w] };
            w += 1;
        }
        let mean = total / (c as f32);

        let mut v = 0.0f32;
        j = tid;
        while j < c {
            let d = unsafe { ROW[j] } - mean;
            v += d * d;
            j += 256;
        }
        let wv = warp::reduce_sum_f32(v);
        if lane == 0 {
            unsafe {
                SVAR[wid] = wv;
            }
        }
        thread::sync_threads();
        let mut vt = 0.0f32;
        w = 0;
        while w < 8 {
            vt += unsafe { SVAR[w] };
            w += 1;
        }
        let inv = 1.0f32 / (vt / (c as f32) + 1e-5f32).sqrt();

        j = tid;
        while j < c {
            unsafe {
                *out.get_unchecked_mut(base + j) = (ROW[j] - mean) * inv * gamma[j] + beta[j];
            }
            j += 256;
        }
    }
}

fn cpu_softmax(x: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (r, row) in x.chunks(cols).enumerate() {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
        for (c, v) in row.iter().enumerate() {
            out[r * cols + c] = (v - max).exp() / sum;
        }
    }
    out
}

fn cpu_layernorm_affine(x: &[f32], gamma: &[f32], beta: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (r, row) in x.chunks(cols).enumerate() {
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + 1e-5f32).sqrt();
        for (c, v) in row.iter().enumerate() {
            out[r * cols + c] = (v - mean) * inv * gamma[c] + beta[c];
        }
    }
    out
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const ROWS: usize = 4096;
    const COLS_LIST: [usize; 5] = [256, 512, 1024, 2048, 4096];
    const WARMUP: usize = 10;
    const PIPE_ITERS: usize = 20;
    const PIPE_REPEATS: usize = 5;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { kernels::load(&ctx) }?;

    let cfg_block = LaunchConfig1D::new(ROWS as u32, 256, 0);
    let prep_sm = module.prepare_softmax_block(cfg_block)?;
    let prep_sm_s = module.prepare_softmax_smem(cfg_block)?;
    let prep_ln = module.prepare_layernorm_affine_block(cfg_block)?;
    let prep_ln_s = module.prepare_layernorm_affine_smem(cfg_block)?;

    macro_rules! bench {
        ($name:expr, $cols:expr, $out:expr, $reference:expr, $tol:expr, $launch:expr) => {{
            for _ in 0..WARMUP {
                $launch;
            }
            stream.synchronize()?;
            let got = $out.to_host_vec(&stream)?;
            let err = max_err(&got, $reference);
            let mut runs: Vec<f64> = Vec::new();
            for _ in 0..PIPE_REPEATS {
                let t = Instant::now();
                for _ in 0..PIPE_ITERS {
                    $launch;
                }
                stream.synchronize()?;
                runs.push(t.elapsed().as_secs_f64() * 1000.0 / PIPE_ITERS as f64);
            }
            runs.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let median = runs[PIPE_REPEATS / 2];
            let gbps = (2 * ROWS * $cols * 4) as f64 / (median * 1.0e6);
            println!(
                "cols={:<5} {:<24} median {:>7.3} ms | best {:>7.3} ms | {:>6.1} GB/s | err={:.2e}",
                $cols, $name, median, runs[0], gbps, err
            );
            err < $tol
        }};
    }

    println!("rows={ROWS} (pipelined: {PIPE_ITERS} launches, 1 sync, {PIPE_REPEATS} repeats)");
    let mut all_ok = true;
    for &cols in COLS_LIST.iter() {
        let n = ROWS * cols;
        let x_host: Vec<f32> = (0..n).map(|i| ((i * 37 % 101) as f32) / 10.0 - 5.0).collect();
        let gamma_host: Vec<f32> = (0..cols).map(|j| 1.0 + ((j % 7) as f32) * 0.01).collect();
        let beta_host: Vec<f32> = (0..cols).map(|j| ((j % 5) as f32) * 0.1 - 0.2).collect();

        let x_dev = DeviceBuffer::from_host(&stream, &x_host)?;
        let g_dev = DeviceBuffer::from_host(&stream, &gamma_host)?;
        let b_dev = DeviceBuffer::from_host(&stream, &beta_host)?;
        let mut out = DeviceBuffer::<f32>::zeroed(&stream, n)?;

        let sm_ref = cpu_softmax(&x_host, cols);
        let ln_ref = cpu_layernorm_affine(&x_host, &gamma_host, &beta_host, cols);

        let a = bench!(
            "softmax block",
            cols,
            out,
            &sm_ref,
            1e-4,
            module.softmax_block(&stream, &prep_sm, &x_dev, cols as u32, &mut out)?
        );
        let b = bench!(
            "softmax smem",
            cols,
            out,
            &sm_ref,
            1e-4,
            module.softmax_smem(&stream, &prep_sm_s, &x_dev, cols as u32, &mut out)?
        );
        let c = bench!(
            "layernorm affine block",
            cols,
            out,
            &ln_ref,
            1e-3,
            module.layernorm_affine_block(
                &stream,
                &prep_ln,
                &x_dev,
                &g_dev,
                &b_dev,
                cols as u32,
                &mut out
            )?
        );
        let d = bench!(
            "layernorm affine smem",
            cols,
            out,
            &ln_ref,
            1e-3,
            module.layernorm_affine_smem(
                &stream,
                &prep_ln_s,
                &x_dev,
                &g_dev,
                &b_dev,
                cols as u32,
                &mut out
            )?
        );
        all_ok = all_ok && a && b && c && d;
    }

    if all_ok {
        println!("SUCCESS: all kernels match CPU reference");
        Ok(())
    } else {
        println!("FAILED: mismatch vs CPU reference");
        std::process::exit(1);
    }
}
