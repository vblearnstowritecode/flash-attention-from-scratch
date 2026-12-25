"""
Day 18: FlashAttention (Tiled Online Softmax) From Scratch — Pure Python.

Proves with zero heavy libraries that:
1. Standard Attention builds the full N x N score table in memory first.
2. FlashAttention processes tiny tiles (block_q x block_k) one at a time,
   keeps only a running max + running sum + running output, and throws every tile away.
3. Both return the EXACT same numbers (max diff < 1e-12) — zero approximation!
"""

import math
import random


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def standard_attention(Q, K, V, causal=True):
    """Standard Attention: builds the ENTIRE N x N score matrix in memory."""
    N = len(Q)
    d = len(Q[0])
    scale = 1.0 / math.sqrt(d)

    # Step 1 (Trip 1): Build full N x N score grid
    scores = [[0.0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            if causal and j > i:
                scores[i][j] = float("-inf")
            else:
                scores[i][j] = dot(Q[i], K[j]) * scale

    # Step 2 (Trip 2): Softmax across each row (needs entire row in memory)
    probs = [[0.0] * N for _ in range(N)]
    for i in range(N):
        row_max = max(scores[i])
        exps = [0.0 if s == float("-inf") else math.exp(s - row_max) for s in scores[i]]
        row_sum = sum(exps)
        probs[i] = [e / row_sum for e in exps]

    # Step 3 (Trip 3): Multiply N x N probabilities by V
    out = [[0.0] * d for _ in range(N)]
    for i in range(N):
        for j in range(N):
            w = probs[i][j]
            if w != 0.0:
                for k in range(d):
                    out[i][k] += w * V[j][k]
    return out


def flash_attention_tiled(Q, K, V, tile_q=2, tile_k=2, causal=True):
    """
    FlashAttention (The Desk Trick):
    - Never builds the N x N matrix!
    - Processes one tiny (tile_q x tile_k) tile at a time on the 'SRAM workbench'.
    - Keeps only 3 tiny running trackers per row:
        m[i] : biggest score seen so far (running max)
        l[i] : running sum of weights (rescaled whenever a bigger max arrives!)
        O[i] : running unnormalized output vector
    """
    N = len(Q)
    d = len(Q[0])
    scale = 1.0 / math.sqrt(d)

    # Only O(N) memory — never O(N^2)!
    O = [[0.0] * d for _ in range(N)]
    m = [float("-inf")] * N
    l = [0.0] * N

    # Walk over Q in small chunks of size tile_q
    for q_start in range(0, N, tile_q):
        q_end = min(q_start + tile_q, N)

        # Walk over K, V in small chunks of size tile_k
        for k_start in range(0, N, tile_k):
            k_end = min(k_start + tile_k, N)

            # Causal skip: if every K in this tile is in the future of every Q, skip the whole tile!
            if causal and k_start >= q_end:
                continue

            # Process ONLY this tiny (q_end - q_start) x (k_end - k_start) tile in SRAM
            for i in range(q_start, q_end):
                # 1. Compute scores for row i inside THIS tile only
                tile_scores = []
                for j in range(k_start, k_end):
                    if causal and j > i:
                        tile_scores.append(float("-inf"))
                    else:
                        tile_scores.append(dot(Q[i], K[j]) * scale)

                tile_max = max(tile_scores)
                if tile_max == float("-inf"):
                    continue

                # 2. The Running-Max Trick: if this tile has a bigger max, shrink old running totals!
                m_old = m[i]
                m_new = max(m_old, tile_max)
                shrink_old = 0.0 if m_old == float("-inf") else math.exp(m_old - m_new)

                # Rescale old running sum & old running output to the new ruler
                l_new = l[i] * shrink_old
                for dim in range(d):
                    O[i][dim] *= shrink_old

                # 3. Add this tile's weights and V contributions
                for offset, j in enumerate(range(k_start, k_end)):
                    s = tile_scores[offset]
                    if s == float("-inf"):
                        continue
                    w = math.exp(s - m_new)
                    l_new += w
                    for dim in range(d):
                        O[i][dim] += w * V[j][dim]

                m[i] = m_new
                l[i] = l_new
            # Tile is now thrown away — never saved to VRAM!

    # Final divide by running weight sum l[i]
    return [[O[i][dim] / l[i] for dim in range(d)] for i in range(N)]


def max_abs_diff(A, B):
    return max(abs(a - b) for row_a, row_b in zip(A, B) for a, b in zip(row_a, row_b))


def demo():
    rng = random.Random(42)
    N, d = 8, 4
    Q = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(N)]
    K = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(N)]
    V = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(N)]

    std_out = standard_attention(Q, K, V, causal=True)
    flash_out = flash_attention_tiled(Q, K, V, tile_q=2, tile_k=2, causal=True)

    print(f"Sequence length N={N}, head_dim d={d}, tile=2x2 (causal=True)")
    print(f"Standard row 0 : {[round(x, 6) for x in std_out[0]]}")
    print(f"Flash    row 0 : {[round(x, 6) for x in flash_out[0]]}")
    print(f"Standard row 7 : {[round(x, 6) for x in std_out[7]]}")
    print(f"Flash    row 7 : {[round(x, 6) for x in flash_out[7]]}")
    print(f"Max absolute difference across entire output: {max_abs_diff(std_out, flash_out):.2e}")


if __name__ == "__main__":
    demo()
