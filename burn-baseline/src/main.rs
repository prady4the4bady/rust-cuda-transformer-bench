//! Burn 0.21 CUDA baseline: softmax and LayerNorm on a [4096, 1024] f32 tensor.
//! Two timing modes: per-call (sync after each call) and pipelined (20 launches, one sync),
//! the latter matching kernels-oxide-block/src/main.rs.

use burn::backend::Cuda;
use burn::nn::LayerNormConfig;
use burn::tensor::backend::Backend;
use burn::tensor::{activation, Device, Distribution, Tensor};
use std::time::Instant;

type B = Cuda;

const ROWS: usize = 4096;
const COLS: usize = 1024;
const WARMUP: usize = 50;
const ITERS: usize = 100;
const PIPE_ITERS: usize = 20;
const PIPE_REPEATS: usize = 5;

fn bench(name: &str, device: &Device<B>, f: impl Fn() -> Tensor<B, 2>) {
    let t0 = Instant::now();
    std::hint::black_box(f());
    let _ = B::sync(device);
    let first = t0.elapsed().as_secs_f64() * 1000.0;

    for _ in 0..WARMUP {
        std::hint::black_box(f());
    }
    let _ = B::sync(device);

    let mut ms: Vec<f64> = Vec::with_capacity(ITERS);
    for _ in 0..ITERS {
        let t = Instant::now();
        std::hint::black_box(f());
        let _ = B::sync(device);
        ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{:<16} per-call first {:>9.3} | min {:>8.3} | median {:>8.3} | max {:>8.3} ms",
        name, first, ms[0], ms[ITERS / 2], ms[ITERS - 1]
    );

    let mut pipe: Vec<f64> = Vec::with_capacity(PIPE_REPEATS);
    for _ in 0..PIPE_REPEATS {
        let t = Instant::now();
        for _ in 0..PIPE_ITERS {
            std::hint::black_box(f());
        }
        let _ = B::sync(device);
        pipe.push(t.elapsed().as_secs_f64() * 1000.0 / PIPE_ITERS as f64);
    }
    pipe.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "{:<16} pipelined ({} launches, 1 sync) best {:>8.3} | median {:>8.3} ms/iter",
        name, PIPE_ITERS, pipe[0], pipe[PIPE_REPEATS / 2]
    );
}

fn main() {
    let device: Device<B> = Default::default();
    let x = Tensor::<B, 2>::random([ROWS, COLS], Distribution::Default, &device);
    let ln = LayerNormConfig::new(COLS).init::<B>(&device);
    let _ = B::sync(&device);

    println!("rows={ROWS} cols={COLS} warmup={WARMUP} iters={ITERS}");
    bench("burn softmax", &device, || activation::softmax(x.clone(), 1usize));
    bench("burn layernorm", &device, || ln.forward(x.clone()));
}
