# Day 18: FlashAttention From Scratch & Live NVIDIA A100 Race (`1K → 128K`)

Why Standard Attention crashes on long prompts (`O(N²)` memory), how **FlashAttention** (invented by **Tri Dao** at Stanford, 2022) fixes it with the **Desk Trick (Tiling + Running-Max)**, and a live **NVIDIA A100-40GB** benchmark proving **`32.5×` less VRAM**, **`15.2×` faster speed**, and **`128K` tokens in just `8.03 GB`**.

---

## 1. The Core Intuition (Zero Scary Math)

Every GPU has two memories:
- **VRAM (HBM):** Huge warehouse (**40 GB** on an A100), slow highway (`~1.5 TB/s`).
- **SRAM:** Tiny workbench right next to the math cores (`~20 MB` total), blazing fast (`~19 TB/s` — **12× faster**).

**Standard Attention** builds the entire **`N × N`** score table in slow **VRAM** across all 32 heads in parallel, making **3 slow round-trips** (Scores → Softmax → Mix `V`) before throwing the giant table away. Doubling prompt length makes that table **4× bigger** (`O(N²)`) → instant **OOM crash**!

**FlashAttention (The Desk Trick)** refuses to ever write the `N × N` grid to VRAM:
1. Slice the sentence into tiny chunks (`2 × 2` tiles) that fit on the fast **SRAM workbench**.
2. Compute Scores → Running-Max Softmax → Mix `V` right inside SRAM, update a tiny **running total**, and **throw the tile away**.
3. If a later chunk has a bigger max score, simply **shrink** the old running total by one factor (exact same math — zero approximation!).
4. In **Decoder (Causal)** mode, skip the entire future triangle (`❌`) completely for a free **`~2×` speedup**.

![FlashAttention Desk Trick](images/flashattention_desk_trick.jpg)

> **Interactive walkthrough:** Open [`flash_attention_tiling.html`](flash_attention_tiling.html) locally in any browser to step through the `2 × 2` SRAM tiles one click at a time.

---

## 2. Local Correctness Proof (Pure Python, `6/6` Tests)

[`flash_attention_from_scratch.py`](flash_attention_from_scratch.py) implements both **Standard Attention** and **Tiled Online-Softmax FlashAttention** in plain Python with zero external libraries.

- Across tile sizes (`1×1` to `8×8`), non-divisible lengths (`N=7`, `tile=3×3`), large scores (`scale=20`), causal & non-causal modes:
  **Max absolute difference = `2.22e-16`** (exact to machine precision!).

---

## 3. Live NVIDIA A100-40GB Benchmark (Llama-3-8B Geometry)

Shape: `batch = 2`, `32` attention heads, `head_dim = 128`, `bfloat16`, Causal ON (`PyTorch 2.14.1+cu130`).

![Live A100 FlashAttention Benchmark](images/flash_a100_benchmark.png)

### Experiment A: Standard Attention (`O(N²)`) vs. FlashAttention-2 (`O(N)`)

| Prompt Length (`N`) | Standard VRAM | Flash VRAM | VRAM Savings | Standard Time | Flash Time | **Speedup** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1,024`** | `0.32 GB` | **`0.07 GB`** | `4.5×` | `1.32 ms` | **`0.22 ms`** | **`6.0×`** |
| **`2,048`** | `1.14 GB` | **`0.13 GB`** | `8.5×` | `5.28 ms` | **`0.60 ms`** | **`8.8×`** |
| **`4,096`** | `4.27 GB` | **`0.26 GB`** | **`16.5×`** | `23.53 ms` | **`1.55 ms`** | **`15.2×`** |
| **`8,192`** | `16.57 GB` | **`0.51 GB`** | **`32.5×`** | `83.16 ms` | **`5.65 ms`** | **`14.7×`** |
| **`16,384`** | **💥 OOM** *(asked 32+ GB)* | **`1.01 GB`** | **∞** | — | **`22.31 ms`** | **∞** |
| **`32,768`** | **💥 OOM** *(asked 128+ GB)* | **`2.02 GB`** | **∞** | — | **`88.81 ms`** | **∞** |
| **`65,536` (`64K`)** | **💥 OOM** *(needs ~512 GB)* | **`4.02 GB`** | **∞** | — | **`360.40 ms`** | **∞** |
| **`131,072` (`128K`)** | **💥 OOM** *(needs >2,000 GB)* | **`8.03 GB`** | **∞** | — | **`1,476.69 ms`** | **∞** |

Look at the memory scaling every time we doubled `N`:
- **Standard Attention:** jumped **`4×`** (`0.32 → 1.14 → 4.27 → 16.57 GB → 💥 CRASH`)!
- **FlashAttention-2:** doubled cleanly **`2×`** (`0.07 → 0.13 → 0.26 → 0.51 → 1.01 → 2.02 → 4.02 → 8.03 GB`)!

### Experiment B: Decoder (Causal) vs. Encoder (Non-Causal)

| Prompt Length (`N`) | Encoder (Non-Causal, 100% tiles) | Decoder (Causal, skips 50% tiles) | **Causal Speedup** |
| :---: | :---: | :---: | :---: |
| **`8,192` (`8K`)** | `12.23 ms` | **`6.85 ms`** | **`1.79×`** |
| **`16,384` (`16K`)** | `41.66 ms` | **`22.27 ms`** | **`1.87×`** |

### Key PM & Systems Takeaways
- **Prefill & Training (`N × N` grid):** FlashAttention is massive (`32×+` less VRAM, `6×–15×` faster).
- **1-Token Decode (`1 × N` grid):** There is no `N × N` grid (just 1 row), so regular FlashAttention doesn't parallelize across cores — **FlashDecoding** solves that by splitting the `N` columns across GPU cores.

---

## Try It

Run the pure-Python tiled verifier & all 6 unit tests locally (zero GPU needed):
```bash
python flash_attention_from_scratch.py
python test_flash_attention.py
```

Run the live GPU benchmark (requires NVIDIA Ampere/Ada/Hopper GPU — `L4`, `A100`, or `H100`):
```bash
python benchmark_flash_gpu.py
```
