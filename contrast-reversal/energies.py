"""Recompute signed analytic samples from quantized continuum trial fields."""
from fractions import Fraction as F
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

from compact import pair
from sign_proof import ROOTS, TABLE, SCALE
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'all-contrast-deck'))
from nodes import energy_oracle, exponent

if not __debug__:
    raise RuntimeError("assertions required")


def evaluate(tag, b, upper):
    intervals = []
    for spin in pair(tag):
        grid = (np.array(spin, dtype=np.int64)+1)//2
        assert grid.sum()*2 == grid.size
        assert np.array_equal(grid, grid.T[:, (-np.arange(len(grid))) % len(grid)])
        u, v = upper(grid), upper(1-grid)
        assert u*v >= 1
        intervals.append(((1-v)/(1+v), (u-1)/(u+1)))
    (a, d), (h, k) = intervals
    return (a-k)/b**7, (d-h)/b**7


def main():
    for n, beta, boxes in TABLE:
        b = F(n, 100)
        params = (5, 11, 2e-7) if n <= 92 else (4, 12, 1e-5)
        with exponent(F(beta, 10**6)):
            upper = energy_oracle(b, *params)
            out = []
            for tag, (l, r) in zip('PQS', boxes):
                a, d = evaluate(tag, b, upper)
                out.append((a*SCALE//1, -(-d*SCALE//1)))
                assert l <= a*SCALE <= d*SCALE <= r, (n, tag, out[-1])
            print(n, out, flush=True)
    for tag, endpoints, betas in ROOTS:
        for i, (n, beta) in enumerate(zip(endpoints, betas)):
            b = F(n, 10**6)
            with exponent(F(beta, 10**6)):
                a, d = evaluate(tag, b, energy_oracle(b, 6, 16, 1e-8))
                assert a <= d and (d < 0 if i == 0 else a > 0)
                print(tag, n, 'F x 10^10, outward', a*10**10//1, -(-d*10**10//1), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
