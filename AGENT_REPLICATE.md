# Agent Replication Guide: `flash-attention-from-scratch`

Exact instructions to verify tiled online-softmax FlashAttention in pure Python and reproduce the live A100-40GB `1K → 128K` benchmark.

## Prerequisites & Hardware
- **Local correctness proof:** Python 3.10+, zero external libraries, zero GPU.
- **GPU benchmark:** NVIDIA Ampere, Ada, or Hopper GPU (`L4`, `A100`, or `H100`) for PyTorch `SDPBackend.FLASH_ATTENTION` with `bfloat16`. Originally benchmarked on **NVIDIA A100-40GB** (`PyTorch 2.14.1+cu130`).

## Environment Setup
```bash
# Only needed for benchmark_flash_gpu.py (local scripts use stdlib only)
pip install torch
```

## 1. Local Verification (CPU, Pure Python)
```bash
python flash_attention_from_scratch.py
python test_flash_attention.py
```
Runs `6/6` unit tests covering tile sizes `1×1` to `8×8`, non-divisible sequence lengths (`N=7`, `tile=3×3`), large logits (`scale=20`), and causal vs. non-causal masks (expected max abs error ≤ `1e-12`, observed `2.22e-16`).

## 2. Live GPU Benchmark (CUDA)
```bash
python benchmark_flash_gpu.py
```
Benchmarks `batch=2`, `32` heads, `head_dim=128`, `bfloat16`:
- **Experiment A:** Standard Attention (`O(N²)`) vs. FlashAttention-2 (`O(N)`) across `N = 1,024` to `131,072` (`128K`).
- **Experiment B:** Encoder (non-causal) vs. Decoder (causal) at `8K` and `16K`.

## Key File Map
- `flash_attention_from_scratch.py` — Pure-Python Standard Attention and Tiled Online-Softmax FlashAttention.
- `test_flash_attention.py` — `6/6` exactness unit tests.
- `benchmark_flash_gpu.py` — Live CUDA VRAM and latency benchmark using PyTorch SDPA backends.
- `flash_attention_tiling.html` — Interactive browser visualizer for `2×2` SRAM tiling.
- `images/flashattention_desk_trick.jpg` & `images/flash_a100_benchmark.png` — Architecture intuition and A100 benchmark charts.
