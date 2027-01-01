//! Burn 0.21 CUDA baseline: softmax and LayerNorm on a [4096, 1024] f32 tensor.
//! Per-iteration timing (sync after each call) so compile/autotune spikes are visible.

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
        "{:<16} first {:>9.3} | min {:>8.3} | median {:>8.3} | max {:>8.3} ms",
        name, first, ms[0], ms[ITERS / 2], ms[ITERS - 1]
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
