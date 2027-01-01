"""PyTorch eager baseline: softmax and LayerNorm on a [4096, 1024] f32 CUDA tensor.

Same timing modes as burn-baseline: per-call (sync after each call) and pipelined
(20 launches, one sync, divided by 20).
"""

import statistics
import time

import torch
import torch.nn.functional as F

ROWS, COLS = 4096, 1024
WARMUP, ITERS = 50, 100
PIPE_ITERS, PIPE_REPEATS = 20, 5

assert torch.cuda.is_available(), "CUDA GPU required (Runtime > Change runtime type > T4 GPU)"
dev = torch.device("cuda")
print(f"torch {torch.__version__} on {torch.cuda.get_device_name(0)}")

x = torch.rand(ROWS, COLS, device=dev, dtype=torch.float32)
weight = torch.ones(COLS, device=dev)
bias = torch.zeros(COLS, device=dev)


def bench(name, f):
    t0 = time.perf_counter()
    f()
    torch.cuda.synchronize()
    first = (time.perf_counter() - t0) * 1000.0

    for _ in range(WARMUP):
        f()
    torch.cuda.synchronize()

    per_call = []
    for _ in range(ITERS):
        t = time.perf_counter()
        f()
        torch.cuda.synchronize()
        per_call.append((time.perf_counter() - t) * 1000.0)
    per_call.sort()
    print(
        f"{name:<22} per-call first {first:9.3f} | min {per_call[0]:8.3f} | "
        f"median {statistics.median(per_call):8.3f} | max {per_call[-1]:8.3f} ms"
    )

    pipe = []
    for _ in range(PIPE_REPEATS):
        t = time.perf_counter()
        for _ in range(PIPE_ITERS):
            f()
        torch.cuda.synchronize()
        pipe.append((time.perf_counter() - t) * 1000.0 / PIPE_ITERS)
    pipe.sort()
    print(
        f"{name:<22} pipelined ({PIPE_ITERS} launches, 1 sync) "
        f"best {pipe[0]:8.3f} | median {statistics.median(pipe):8.3f} ms/iter"
    )


print(f"rows={ROWS} cols={COLS} warmup={WARMUP} iters={ITERS}")
bench("torch softmax", lambda: torch.softmax(x, dim=1))
bench("torch layernorm", lambda: F.layer_norm(x, (COLS,)))
bench("torch layernorm affine", lambda: F.layer_norm(x, (COLS,), weight, bias))
