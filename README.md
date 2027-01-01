# rust-cuda-transformer-bench

Softmax and LayerNorm on a `[4096, 1024]` f32 tensor, on a Colab Tesla T4 (CUDA 13.0), comparing:

- **cuda-oxide**: hand-written Rust GPU kernels (`kernels-oxide`, `kernels-oxide-block`).
- **Burn 0.21 (CUDA backend)**: a Rust ML framework (`burn-baseline`).
- **PyTorch eager**: a Python reference (`python-baseline`).

A CPU reference crate (`crates/`) checks correctness. Initial cuda-oxide checks on the T4 passed: softmax max error 1.49e-8, layernorm max error 2.38e-7.

## Results (ms per iteration, lower is better)

| Implementation | Softmax | LayerNorm |
|---|---|---|
| cuda-oxide (Rust kernels) | 0.163 | 0.153 |
| Burn 0.21 CUDA, pipelined (median) | 0.280 | 0.674 |
| Burn 0.21 CUDA, per-call sync (median) | 0.384 | 0.586 |
| PyTorch eager, pipelined (median) | not run yet | not run yet |
| PyTorch eager, per-call sync (median) | not run yet | not run yet |

Pipelined Burn vs cuda-oxide: about 1.7x slower on softmax and about 4.4x slower on LayerNorm.

## Methodology

- **Pipelined**: 20 back-to-back launches, one sync, divided by 20. This matches how `kernels-oxide-block/src/main.rs` measures.
- **Per-call**: sync after every call, reporting min / median / max over 100 iterations after 50 warm-ups.
- Burn's first call costs about 2.1 s (softmax) and 0.4 s (LayerNorm) of JIT and autotune. It is excluded from the medians.

## Caveats

- Burn's `LayerNorm` applies a learnable scale and shift. The cuda-oxide LayerNorm does not, so the LayerNorm gap is slightly overstated. `python-baseline` reports PyTorch both with and without affine.
- The cuda-oxide bench prints naive and block-per-row kernels. Confirm which variant the 0.163 / 0.153 figures came from before quoting them.
- A T4 moves roughly 300 GB/s, so reading and writing 16 MB takes about 0.1 ms. That is the memory-bound floor for these ops.
- Single GPU, single session. Numbers vary a little between Colab sessions.

## Reproduce

- `colab_block.ipynb`: cuda-oxide block kernels.
- `colab_burn.ipynb`: Burn baseline.
- `colab_python.ipynb`: PyTorch baseline.

Use a Colab runtime with a T4 GPU for all three.
