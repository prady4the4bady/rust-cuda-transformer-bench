//! Burn 0.21 CUDA baseline: softmax and LayerNorm (with scale/shift) on [4096, cols] f32 tensors,
//! cols swept over 256..4096. Reports per-call median and pipelined median (20 launches, 1 sync).

use burn::backend::Cuda;
use burn::nn::LayerNormConfig;
use burn::tensor::backend::Backend;
use burn::tensor::{activation, Device, Distribution, Tensor};
use std::time::Instant;

type B = Cuda;

const ROWS: usize = 4096;
const COLS_LIST: [usize; 5] = [256, 512, 1024, 2048, 4096];
const WARMUP: usize = 50;
const ITERS: usize = 100;
const PIPE_ITERS: usize = 20;
const PIPE_REPEATS: usize = 5;

fn bench(name: &str, device: &Device<B>, f: impl Fn() -> Tensor<B, 2>) {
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
        "{:<28} per-call median {:>7.3} ms | pipelined median {:>7.3} ms",
        name,
        ms[ITERS / 2],
        pipe[PIPE_REPEATS / 2]
    );
}

fn main() {
    let device: Device<B> = Default::default();
    println!("rows={ROWS} warmup={WARMUP} iters={ITERS}");
    for &cols in COLS_LIST.iter() {
        let x = Tensor::<B, 2>::random([ROWS, cols], Distribution::Default, &device);
        let ln = LayerNormConfig::new(cols).init::<B>(&device);
        let _ = B::sync(&device);

        bench(&format!("cols={cols} burn softmax"), &device, || {
            activation::softmax(x.clone(), 1usize)
        });
        bench(&format!("cols={cols} burn layernorm"), &device, || {
            ln.forward(x.clone())
        });
    }
}
