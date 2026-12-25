"""Unit tests for flash_attention_from_scratch.py (each prints PASS or FAIL)."""

import random
from flash_attention_from_scratch import (
    standard_attention,
    flash_attention_tiled,
    max_abs_diff,
)


def make_qkv(N, d, seed=0, scale=1.0):
    rng = random.Random(seed)
    Q = [[rng.gauss(0, scale) for _ in range(d)] for _ in range(N)]
    K = [[rng.gauss(0, scale) for _ in range(d)] for _ in range(N)]
    V = [[rng.gauss(0, scale) for _ in range(d)] for _ in range(N)]
    return Q, K, V


def run_test(name, fn):
    try:
        fn()
        print(f"PASS: {name}")
        return True
    except AssertionError as e:
        print(f"FAIL: {name} -> {e}")
        return False


def test_causal_multiple_tile_sizes():
    Q, K, V = make_qkv(N=8, d=4, seed=1)
    ref = standard_attention(Q, K, V, causal=True)
    for tq, tk in [(1, 1), (2, 2), (4, 2), (2, 4), (8, 8)]:
        got = flash_attention_tiled(Q, K, V, tile_q=tq, tile_k=tk, causal=True)
        diff = max_abs_diff(ref, got)
        assert diff < 1e-12, f"tile=({tq},{tk}) diff={diff}"


def test_non_causal_matches():
    Q, K, V = make_qkv(N=6, d=4, seed=2)
    ref = standard_attention(Q, K, V, causal=False)
    got = flash_attention_tiled(Q, K, V, tile_q=2, tile_k=3, causal=False)
    assert max_abs_diff(ref, got) < 1e-12


def test_non_divisible_sequence_length():
    """N=7 with tile=3x3 (last tile is partial size 1)."""
    Q, K, V = make_qkv(N=7, d=5, seed=3)
    ref = standard_attention(Q, K, V, causal=True)
    got = flash_attention_tiled(Q, K, V, tile_q=3, tile_k=3, causal=True)
    assert max_abs_diff(ref, got) < 1e-12


def test_large_scores_no_overflow():
    """Large scores would overflow naive exp(x); running-max keeps it exact."""
    Q, K, V = make_qkv(N=6, d=4, seed=4, scale=20.0)
    ref = standard_attention(Q, K, V, causal=True)
    got = flash_attention_tiled(Q, K, V, tile_q=2, tile_k=2, causal=True)
    assert max_abs_diff(ref, got) < 1e-12


def test_all_zero_inputs():
    Q = [[0.0] * 4 for _ in range(4)]
    K = [[0.0] * 4 for _ in range(4)]
    V = [[1.0, 2.0, 3.0, 4.0] for _ in range(4)]
    ref = standard_attention(Q, K, V, causal=True)
    got = flash_attention_tiled(Q, K, V, tile_q=2, tile_k=2, causal=True)
    assert max_abs_diff(ref, got) < 1e-12


def test_all_negative_inputs():
    Q = [[-1.0, -2.0], [-3.0, -0.5], [-0.2, -4.0], [-2.5, -1.5]]
    K = [[-0.5, -1.0], [-2.0, -3.0], [-1.5, -0.2], [-4.0, -2.0]]
    V = [[-1.0, 2.0], [3.0, -4.0], [-5.0, -6.0], [7.0, 8.0]]
    ref = standard_attention(Q, K, V, causal=True)
    got = flash_attention_tiled(Q, K, V, tile_q=2, tile_k=2, causal=True)
    assert max_abs_diff(ref, got) < 1e-12


def main():
    tests = [
        ("Causal attention matches across tile sizes (1x1 to 8x8)", test_causal_multiple_tile_sizes),
        ("Non-causal attention matches exact reference", test_non_causal_matches),
        ("Non-divisible sequence length (N=7, tile=3x3)", test_non_divisible_sequence_length),
        ("Large scores (scale=20) avoid overflow & stay exact", test_large_scores_no_overflow),
        ("All-zero Q/K edge case", test_all_zero_inputs),
        ("All-negative Q/K/V edge case", test_all_negative_inputs),
    ]
    passed = sum(run_test(name, fn) for name, fn in tests)
    print(f"\nSummary: {passed}/{len(tests)} tests passed.")
    assert passed == len(tests)


if __name__ == "__main__":
    main()
