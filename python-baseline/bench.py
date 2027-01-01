"""PyTorch eager baseline: softmax and LayerNorm on [4096, cols] f32 CUDA tensors, cols swept.

Reports per-call median (sync after each call) and pipelined median (20 launches, one sync).
"""

import statistics
import time

import torch
import torch.nn.functional as F

ROWS = 4096
COLS_LIST = [256, 512, 1024, 2048, 4096]
WARMUP, ITERS = 50, 100
PIPE_ITERS, PIPE_REPEATS = 20, 5

assert torch.cuda.is_available(), "CUDA GPU required (Runtime > Change runtime type > T4 GPU)"
dev = torch.device("cuda")
print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")


def bench(name, f):
    for _ in range(WARMUP):
        f()
    torch.cuda.synchronize()

    per_call = []
    for _ in range(ITERS):
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        per_call.append((time.perf_counter() - t) * 1000.0)

    pipe = []
    for _ in range(PIPE_REPEATS):
        t = time.perf_counter()
        for _ in range(PIPE_ITERS):
            f()
        torch.cuda.synchronize()
        pipe.append((time.perf_counter() - t) * 1000.0 / PIPE_ITERS)

    print(
        f"{name:<34} per-call median {statistics.median(per_call):7.3f} ms | "
        f"pipelined median {statistics.median(pipe):7.3f} ms"
    )


print(f"rows={ROWS} warmup={WARMUP} iters={ITERS}")
for cols in COLS_LIST:
    x = torch.rand(ROWS, cols, device=dev, dtype=torch.float32)
    weight = torch.ones(cols, device=dev)
    bias = torch.zeros(cols, device=dev)
    bench(f"cols={cols} torch softmax", lambda: torch.softmax(x, dim=1))
    bench(f"cols={cols} torch layernorm", lambda: F.layer_norm(x, (cols,)))
    bench(f"cols={cols} torch layernorm affine", lambda: F.layer_norm(x, (cols,), weight, bias))
