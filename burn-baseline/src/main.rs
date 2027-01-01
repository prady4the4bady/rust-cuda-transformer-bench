//! Burn 0.21 CUDA baseline: softmax and LayerNorm on a [4096, 1024] f32 tensor.
//! Same shape as kernels-oxide-block so the ms/iter numbers are comparable.

use burn::nn::LayerNormConfig;
use burn::tensor::{activation, Device, Distribution, Tensor};
use std::time::Instant;

const ROWS: usize = 4096;
const COLS: usize = 1024;
const WARMUP: usize = 5;
const ITERS: usize = 100;

fn bench(name: &str, device: &Device, f: impl Fn() -> Tensor<2>) {
    for _ in 0..WARMUP {
        std::hint::black_box(f());
    }
    let _ = device.sync();
    let t = Instant::now();
    for _ in 0..ITERS {
        std::hint::black_box(f());
    }
    let _ = device.sync();
    let ms = t.elapsed().as_secs_f64() * 1000.0 / ITERS as f64;
    println!("{:<22} {:.3} ms/iter", name, ms);
}

fn main() {
    let device = Device::cuda(0);
    let x: Tensor<2> = Tensor::random([ROWS, COLS], Distribution::Default, &device);
    let ln = LayerNormConfig::new(COLS).init(&device);
    let _ = device.sync();

    println!("rows={ROWS} cols={COLS}");
    bench("burn softmax", &device, || activation::softmax(x.clone(), 1usize));
    bench("burn layernorm", &device, || ln.forward(x.clone()));
}
