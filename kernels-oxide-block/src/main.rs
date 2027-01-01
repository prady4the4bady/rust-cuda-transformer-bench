//! Block-per-row softmax and layernorm (shared memory + warp reductions) vs the naive kernels.
//! Patterns copied from NVIDIA's safe_warp_reduce example. Run: cargo oxide run oxide_block

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig, LaunchConfig1D};
use cuda_device::{
    DisjointSlice, SharedArray, cuda_module, kernel, launch_bounds, launch_contract, thread, warp,
};
use std::time::Instant;

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    pub fn softmax(x: &[f32], cols: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            let c = cols as usize;
            let base = (i / c) * c;
            let mut max = x[base];
            let mut j = 1;
            while j < c {
                if x[base + j] > max {
                    max = x[base + j];
                }
                j += 1;
            }
            let mut sum = 0.0f32;
            j = 0;
            while j < c {
                sum += (x[base + j] - max).exp();
                j += 1;
            }
            *o = (x[i] - max).exp() / sum;
        }
    }

    #[kernel]
    pub fn layernorm(x: &[f32], cols: u32, mut out: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(o) = out.get_mut(idx) {
            let c = cols as usize;
            let base = (i / c) * c;
            let mut sum = 0.0f32;
            let mut j = 0;
            while j < c {
                sum += x[base + j];
                j += 1;
            }
            let mean = sum / (c as f32);
            let mut var = 0.0f32;
            j = 0;
            while j < c {
                let d = x[base + j] - mean;
                var += d * d;
                j += 1;
            }
            var = var / (c as f32);
            *o = (x[i] - mean) / (var + 1e-5f32).sqrt();
        }
    }

    /// One 256-thread block per row.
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

    /// One 256-thread block per row.
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= out.len()),
    )]
    pub fn layernorm_block(x: &[f32], cols: u32, mut out: DisjointSlice<f32>) {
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
                *out.get_unchecked_mut(base + j) = (x[base + j] - mean) * inv;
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

fn cpu_layernorm(x: &[f32], cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; x.len()];
    for (r, row) in x.chunks(cols).enumerate() {
        let mean = row.iter().sum::<f32>() / cols as f32;
        let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        let inv = 1.0 / (var + 1e-5f32).sqrt();
        for (c, v) in row.iter().enumerate() {
            out[r * cols + c] = (v - mean) * inv;
        }
    }
    out
}

fn max_err(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    const ROWS: usize = 4096;
    const COLS: usize = 1024;
    const N: usize = ROWS * COLS;
    const ITERS: usize = 20;

    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let module = unsafe { kernels::load(&ctx) }?;

    let x_host: Vec<f32> = (0..N).map(|i| ((i * 37 % 101) as f32) / 10.0 - 5.0).collect();
    let x_dev = DeviceBuffer::from_host(&stream, &x_host)?;
    let mut out = DeviceBuffer::<f32>::zeroed(&stream, N)?;

    let cfg_block = LaunchConfig1D::new(ROWS as u32, 256, 0);
    let prep_sm = module.prepare_softmax_block(cfg_block)?;
    let prep_ln = module.prepare_layernorm_block(cfg_block)?;

    let sm_ref = cpu_softmax(&x_host, COLS);
    let ln_ref = cpu_layernorm(&x_host, COLS);

    macro_rules! bench {
        ($name:expr, $reference:expr, $tol:expr, $launch:expr) => {{
            $launch;
            stream.synchronize()?;
            let got = out.to_host_vec(&stream)?;
            let err = max_err(&got, $reference);
            let t = Instant::now();
            for _ in 0..ITERS {
                $launch;
            }
            stream.synchronize()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;
            println!("{:<18} err={:.2e}  {:.3} ms/iter", $name, err, ms);
            err < $tol
        }};
    }

    println!("rows={ROWS} cols={COLS}");
    let a = bench!(
        "softmax naive",
        &sm_ref,
        1e-4,
        unsafe {
            module.softmax(
                &stream,
                LaunchConfig::for_num_elems(N as u32),
                &x_dev,
                COLS as u32,
                &mut out,
            )
        }?
    );
    let b = bench!(
        "softmax block",
        &sm_ref,
        1e-4,
        module.softmax_block(&stream, &prep_sm, &x_dev, COLS as u32, &mut out)?
    );
    let c = bench!(
        "layernorm naive",
        &ln_ref,
        1e-3,
        unsafe {
            module.layernorm(
                &stream,
                LaunchConfig::for_num_elems(N as u32),
                &x_dev,
                COLS as u32,
                &mut out,
            )
        }?
    );
    let d = bench!(
        "layernorm block",
        &ln_ref,
        1e-3,
        module.layernorm_block(&stream, &prep_ln, &x_dev, COLS as u32, &mut out)?
    );

    if a && b && c && d {
        println!("SUCCESS: all kernels match CPU reference");
        Ok(())
    } else {
        println!("FAILED: mismatch vs CPU reference");
        std::process::exit(1);
    }
}
