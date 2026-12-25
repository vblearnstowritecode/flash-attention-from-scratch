"""
Day 18: Live GPU Benchmark — Standard Attention O(N^2) vs. FlashAttention O(N).

Llama-3-8B attention geometry:
  batch = 2, num_heads = 32, head_dim = 128, dtype = bfloat16, causal = True

Sweeps prompt lengths N = 1,024 -> 2,048 -> 4,096 -> 8,192 -> 16,384 -> 32,768
and measures:
  1. Peak GPU VRAM (GB) — watch Standard Attention explode O(N^2) and OOM-crash!
  2. Latency (ms) & Speedup — watch FlashAttention run 3x-6x faster!
  3. Exact numerical match (max diff) when both fit in VRAM.
"""

import gc
import json
import math
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

BATCH = 2
HEADS = 32
HEAD_DIM = 128
DTYPE = torch.bfloat16
SEQ_LENS = [1024, 2048, 4096, 8192, 16384, 32768]


def standard_attention_gpu(Q, K, V):
    """Explicit Standard Attention: builds the full (B, H, N, N) grid in VRAM."""
    N = Q.shape[2]
    scale = 1.0 / math.sqrt(Q.shape[-1])
    scores = torch.matmul(Q, K.transpose(-2, -1)) * scale
    mask = torch.triu(torch.ones((N, N), device=Q.device, dtype=torch.bool), diagonal=1)
    scores.masked_fill_(mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, V)


def flash_attention_gpu(Q, K, V):
    """PyTorch built-in FlashAttention-2 kernel (zero N x N scratch grid in VRAM)."""
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


def measure_fn(fn, Q, K, V, warmup=2, iters=5):
    """Measure peak VRAM (GB) and average latency (ms); return OOM if it crashes."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    try:
        with torch.no_grad():
            for _ in range(warmup):
                out = fn(Q, K, V)
                del out
            torch.cuda.synchronize()

            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(iters):
                out = fn(Q, K, V)
                del out
            end.record()
            torch.cuda.synchronize()

            ms = start.elapsed_time(end) / iters
            peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
            return {"status": "OK", "ms": round(ms, 2), "peak_gb": round(peak_gb, 3)}
    except torch.OutOfMemoryError:
        gc.collect()
        torch.cuda.empty_cache()
        return {"status": "OOM", "ms": None, "peak_gb": None}


def main():
    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU: {gpu_name} ({total_vram:.1f} GB VRAM) | PyTorch {torch.__version__}")
    print(f"Shape: batch={BATCH}, heads={HEADS}, head_dim={HEAD_DIM}, dtype=bfloat16, causal=True\n")

    # Quick exactness check at N=1024
    torch.manual_seed(42)
    Q0 = torch.randn(1, 4, 1024, HEAD_DIM, device="cuda", dtype=DTYPE)
    K0 = torch.randn(1, 4, 1024, HEAD_DIM, device="cuda", dtype=DTYPE)
    V0 = torch.randn(1, 4, 1024, HEAD_DIM, device="cuda", dtype=DTYPE)
    with torch.no_grad():
        diff = (standard_attention_gpu(Q0, K0, V0) - flash_attention_gpu(Q0, K0, V0)).abs().max().item()
    print(f"Exactness check (N=1024, bf16): max_abs_diff = {diff:.5f} (bf16 rounding noise)\n")
    del Q0, K0, V0
    torch.cuda.empty_cache()

    results = []
    header = f"{'Seq Len':>8} | {'Std VRAM':>10} | {'Flash VRAM':>10} | {'Std ms':>9} | {'Flash ms':>9} | {'Speedup':>8}"
    print(header)
    print("-" * len(header))

    for N in SEQ_LENS:
        Q = torch.randn(BATCH, HEADS, N, HEAD_DIM, device="cuda", dtype=DTYPE)
        K = torch.randn(BATCH, HEADS, N, HEAD_DIM, device="cuda", dtype=DTYPE)
        V = torch.randn(BATCH, HEADS, N, HEAD_DIM, device="cuda", dtype=DTYPE)

        std = measure_fn(standard_attention_gpu, Q, K, V)
        fl = measure_fn(flash_attention_gpu, Q, K, V)

        std_v = f"{std['peak_gb']:.2f} GB" if std["status"] == "OK" else "OOM CRASH"
        fl_v = f"{fl['peak_gb']:.2f} GB" if fl["status"] == "OK" else "OOM CRASH"
        std_m = f"{std['ms']:.2f} ms" if std["status"] == "OK" else "—"
        fl_m = f"{fl['ms']:.2f} ms" if fl["status"] == "OK" else "—"
        spd = f"{std['ms']/fl['ms']:.2f}x" if (std["status"] == "OK" and fl["status"] == "OK") else "∞ (OOM)"
        print(f"{N:>8,} | {std_v:>10} | {fl_v:>10} | {std_m:>9} | {fl_m:>9} | {spd:>8}")

        results.append({
            "seq_len": N,
            "standard": std,
            "flash": fl,
            "speedup": round(std["ms"] / fl["ms"], 2) if (std["status"] == "OK" and fl["status"] == "OK") else None,
        })
        del Q, K, V
        gc.collect()
        torch.cuda.empty_cache()

    summary = {
        "gpu": gpu_name,
        "total_vram_gb": round(total_vram, 1),
        "batch": BATCH,
        "heads": HEADS,
        "head_dim": HEAD_DIM,
        "bf16_max_diff_1024": round(diff, 5),
        "results": results,
    }
    print("\n=== FINAL JSON SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
