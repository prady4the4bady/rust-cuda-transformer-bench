//! Naive first-pass softmax and layernorm in cuda-oxide.
//! One thread per output element; each thread re-reads its row. Correct first, fast later.
//! Layout is copied from NVIDIA's vecadd example. Run: cargo oxide run oxide_bench

use cuda_core::LaunchConfig;
use cuda_core::{CudaContext, DeviceBuffer};
use cuda_device::{DisjointSlice, cuda_module, kernel, thread};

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

fn main() {
    const ROWS: usize = 64;
    const COLS: usize = 128;
    const N: usize = ROWS * COLS;

    let ctx = CudaContext::new(0).expect("Failed to create CUDA context");
    let stream = ctx.default_stream();
    let module = kernels::load(&ctx).expect("Failed to load embedded CUDA module");

    let x_host: Vec<f32> = (0..N).map(|i| ((i * 37 % 101) as f32) / 10.0 - 5.0).collect();
    let x_dev = DeviceBuffer::from_host(&stream, &x_host).unwrap();

    let mut sm_dev = DeviceBuffer::<f32>::zeroed(&stream, N).unwrap();
    // SAFETY: launch shape covers N elements; buffers hold N f32 each.
    unsafe {
        module.softmax(
            &stream,
            LaunchConfig::for_num_elems(N as u32),
            &x_dev,
            COLS as u32,
            &mut sm_dev,
        )
    }
    .expect("softmax launch failed");
    let sm_gpu = sm_dev.to_host_vec(&stream).unwrap();
    let sm_err = max_err(&sm_gpu, &cpu_softmax(&x_host, COLS));
    println!("softmax   max abs err = {sm_err:e}");

    let mut ln_dev = DeviceBuffer::<f32>::zeroed(&stream, N).unwrap();
    // SAFETY: same shape as above.
    unsafe {
        module.layernorm(
            &stream,
            LaunchConfig::for_num_elems(N as u32),
            &x_dev,
            COLS as u32,
            &mut ln_dev,
        )
    }
    .expect("layernorm launch failed");
    let ln_gpu = ln_dev.to_host_vec(&stream).unwrap();
    let ln_err = max_err(&ln_gpu, &cpu_layernorm(&x_host, COLS));
    println!("layernorm max abs err = {ln_err:e}");

    if sm_err < 1e-4 && ln_err < 1e-3 {
        println!("SUCCESS: kernels match CPU reference");
    } else {
        println!("FAILED: mismatch vs CPU reference");
        std::process::exit(1);
    }
}
