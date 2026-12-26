# Day 18: FlashAttention From Scratch & Live A100 Race

## For Humans

Pure-Python **FlashAttention** (Tri Dao, 2022) and a live **NVIDIA A100-40GB** benchmark (`1K → 128K` tokens) proving **`32.5×` less VRAM** and **`15.2×` faster speed** with zero approximation.

### Core Intuition
- **The bottleneck:** Standard Attention writes the full `N × N` score table to slow **VRAM** (`O(N²)` memory). Doubling prompt length makes the table `4×` bigger until the GPU crashes.
- **The Desk Trick (Tiling + Running-Max):** FlashAttention slices queries and keys into tiny tiles on fast **SRAM**, updates a running softmax total, and throws each tile away—never materializing `N × N` in VRAM (`O(N)` memory).
- **Free causal speedup:** In decoder mode, skipping the future triangle cuts work in half (**`1.87×` faster** at `16K`).

![FlashAttention Desk Trick](images/flashattention_desk_trick.jpg)

![Live A100 FlashAttention Benchmark](images/flash_a100_benchmark.png)

> Interactive tile-by-tile walkthrough: open [`flash_attention_tiling.html`](flash_attention_tiling.html) in any browser.

### Headline A100-40GB Results (`Llama-3-8B` Geometry, `bf16`, Causal)

| Prompt (`N`) | Standard VRAM | Flash VRAM | VRAM Savings | Standard Time | Flash Time | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`4,096`** | `4.27 GB` | **`0.26 GB`** | **`16.5×`** | `23.53 ms` | **`1.55 ms`** | **`15.2×`** |
| **`8,192`** | `16.57 GB` | **`0.51 GB`** | **`32.5×`** | `83.16 ms` | **`5.65 ms`** | **`14.7×`** |
| **`16,384`** | 💥 OOM | **`1.01 GB`** | **∞** | — | **`22.31 ms`** | **∞** |
| **`131,072` (`128K`)** | 💥 OOM | **`8.03 GB`** | **∞** | — | **`1,476.69 ms`** | **∞** |

- Pure-Python tiled FlashAttention matched Standard Attention across all `6/6` tests to **`2.22e-16`** (machine precision).

---

## For Agents

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)** for exact hardware prerequisites, install commands, local tests, GPU scripts, and file layout.
