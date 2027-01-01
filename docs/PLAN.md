# Plan

Goal: train a small transformer in Rust, compare Burn's CUDA backend with hand-written kernels.

1. Run `cargo oxide doctor` and `cargo oxide run vecadd` (Colab notebook cell 4).
2. Write matmul, softmax and layernorm kernels in cuda-oxide, behind a feature flag.
3. Test each kernel against `crates/reference-cpu`.
4. Benchmark against Burn's CUDA backend (`Device::cuda(0)`); keep a kernel only where it wins.

Notes:
- cuda-oxide needs Linux, CUDA Toolkit 13.0+, a CUDA 13.x driver (R580+), clang-21 and LLVM 21+.
- Colab's T4 is sm_75; the dev laptop (RTX 4060) is sm_89. Colab results check correctness, not final speed.
- cuda-oxide and cutile-rs are alpha; expect API breaks.
