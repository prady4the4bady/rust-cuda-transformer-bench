# rust-cuda-transformer-bench

Softmax and LayerNorm on `[4096, cols]` f32 tensors, cols swept from 256 to 4096, on a Colab Tesla T4 (CUDA 13.0), comparing:

- **cuda-oxide**: hand-written Rust GPU kernels (`kernels-oxide`, `kernels-oxide-block`, `kernels-oxide-sweep`).
- **Burn 0.21 (CUDA backend)**: a Rust ML framework (`burn-baseline`).
- **PyTorch eager 2.14.1 (cu130)**: a Python reference (`python-baseline`).

Every cuda-oxide kernel is checked against a CPU reference (`crates/`) and passes (max error 7e-6 or lower).

## Softmax, pipelined median (ms, lower is better)

| cols | cuda-oxide block | PyTorch | Burn |
|---|---|---|---|
| 256 | 0.069 | 0.038 | 0.822 |
| 512 | 0.103 | 0.077 | 0.172 |
| 1024 | 0.188 | 0.157 | 0.278 |
| 2048 | 0.414 | 0.313 | 0.491 |
| 4096 | 0.852 | 0.559 | 0.915 |

## LayerNorm with scale and shift, pipelined median (ms)

| cols | cuda-oxide block | PyTorch | Burn |
|---|---|---|---|
| 256 | 0.074 | 0.071 | 0.552 |
| 512 | 0.107 | 0.091 | 0.556 |
| 1024 | 0.188 | 0.147 | 0.762 |
| 2048 | 0.345 | 0.381 | 1.198 |
| 4096 | 0.721 | 0.817 | 2.300 |

## Findings

- LayerNorm: cuda-oxide is 1.04x to 1.28x PyTorch's time for 256 to 1024 columns, and faster than PyTorch at 2048 (0.91x) and 4096 (0.88x).
- Softmax: cuda-oxide is 1.2x to 1.8x slower than PyTorch at every width. The shared-memory variants in `kernels-oxide-opt` target this gap.
- cuda-oxide peaks near 194 GB/s effective bandwidth, about 60% of the T4's 320 GB/s spec. PyTorch softmax reaches about 240 GB/s at 4096 columns.
- Burn 0.21 is about 1.6x to 2.2x slower than PyTorch on softmax from 512 columns up, and 2.8x to 7.8x slower on LayerNorm. Its pipelined softmax at 256 columns (0.822 ms, against 0.259 ms per-call) looks like a measurement artifact.

## Methodology

- **Pipelined**: 20 back-to-back launches, one sync, divided by 20, median of 5 repeats. The cuda-oxide sweep uses 10 warm-up launches; Burn and PyTorch use 50 warm-ups.
- Burn and PyTorch also report a per-call median (sync after every call) in their output.
- LayerNorm rows include the learnable scale and shift in all three frameworks.

## Caveats

- Run-to-run variation is real: at 1024 columns an earlier session measured cuda-oxide block at 0.163 ms (softmax) and 0.153 ms (LayerNorm, no scale and shift), against 0.188 and 0.175 ms here. Treat differences under about 15% as noise.
- In that earlier session the naive one-thread-per-element cuda-oxide kernels took 37.395 ms (softmax) and 29.452 ms (LayerNorm) at 1024 columns, about 200x slower than the block kernels.
- Single GPU, one session per framework.

## Reproduce

- `colab_block.ipynb`: cuda-oxide naive and block kernels at 1024 columns.
- `colab_sweep.ipynb`: cuda-oxide width sweep.
- `colab_opt.ipynb`: cuda-oxide block vs shared-memory kernels.
- `colab_burn.ipynb`: Burn baseline.
- `colab_python.ipynb`: PyTorch baseline.

Use a Colab runtime with a T4 GPU for all of them.
