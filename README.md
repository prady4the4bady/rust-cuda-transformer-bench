# rust-cuda-transformer-bench

Softmax and LayerNorm on a `[4096, 1024]` f32 tensor, on a Colab Tesla T4 (CUDA 13.0), comparing:

- **cuda-oxide**: hand-written Rust GPU kernels (`kernels-oxide`, `kernels-oxide-block`), naive and block-per-row.
- **Burn 0.21 (CUDA backend)**: a Rust ML framework (`burn-baseline`).
- **PyTorch eager 2.14.1 (cu130)**: a Python reference (`python-baseline`).

Every cuda-oxide kernel is checked against a CPU reference (`crates/`) and passes.

## Results (ms per iteration, lower is better)

| Implementation | Softmax | LayerNorm |
|---|---|---|
| cuda-oxide block-per-row (256 threads/row) | 0.163 | 0.153 |
| PyTorch eager, pipelined (median) | 0.156 | 0.149 (no affine) / 0.146 (affine) |
| PyTorch eager, per-call sync (median) | 0.167 | 0.164 (no affine) / 0.185 (affine) |
| Burn 0.21 CUDA, pipelined (median) | 0.280 | 0.674 (affine) |
| Burn 0.21 CUDA, per-call sync (median) | 0.384 | 0.586 (affine) |
| cuda-oxide naive (1 thread/element) | 37.395 | 29.452 |

Cuda-oxide max error vs the CPU reference: block softmax 8.38e-9, block LayerNorm 2.98e-6, naive softmax 1.40e-9, naive LayerNorm 3.58e-7.

## Findings

- The block-per-row cuda-oxide kernels are within about 5% of PyTorch eager (pipelined) on both ops: 0.163 vs 0.156 ms for softmax, 0.153 vs 0.149 ms for LayerNorm.
- They are about 229x (softmax) and 192x (LayerNorm) faster than the naive one-thread-per-element cuda-oxide kernels, which re-scan the whole row in every thread.
- Burn 0.21 is about 1.8x slower than PyTorch on softmax and about 4.6x slower on LayerNorm (0.674 vs 0.146 ms, both with scale and shift).
- A T4 moves roughly 300 GB/s, so reading and writing 16 MB takes about 0.1 ms. The block kernels and PyTorch sit within about 1.5x of that floor; Burn's LayerNorm is the outlier.

## Methodology

- **Pipelined**: 20 back-to-back launches, one sync, divided by 20. This matches how `kernels-oxide-block/src/main.rs` measures.
- **Per-call**: sync after every call, reporting min / median / max over 100 iterations after 50 warm-ups.
- First-call costs, excluded from the medians: Burn about 2.1 s (softmax) and 0.4 s (LayerNorm) of JIT and autotune; PyTorch about 30 ms and 16 ms.

## Caveats

- Burn's `LayerNorm` applies a learnable scale and shift. The cuda-oxide LayerNorm does not. PyTorch is reported both ways; compare Burn to the affine row.
- The cuda-oxide bench uses one warm-up launch and a 20-iteration average, and a single session per framework. Numbers vary a little between Colab sessions.

## Reproduce

- `colab_block.ipynb`: cuda-oxide naive and block kernels.
- `colab_burn.ipynb`: Burn baseline.
- `colab_python.ipynb`: PyTorch baseline.

Use a Colab runtime with a T4 GPU for all three.
