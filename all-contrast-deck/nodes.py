"""Rational enclosures of the three oriented Cayley differences at 14 nodes."""
from contextlib import contextmanager
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import sys

import numpy as np
from scipy.fft import rfft2, irfft2
from scipy.linalg import solve
from scipy.sparse.linalg import LinearOperator, cg
from threadpoolctl import threadpool_limits

from interpolate import TABLE, SCALE, profile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'five-deck-conductivity'), str(ROOT/'conductivity-window-bounds')]
from samples import images
import finite_conductivity as fc

if not __debug__:
    raise RuntimeError("assertions required")


def propose(grid, degree, radial, local, tol):
    """Generate a candidate only; unlike the fixed-contrast case allow more CG iterations."""
    n = len(grid)
    m = 4*degree-1
    dim = n*n*m
    nodes, codes, x = fc.tile_geometry(grid, degree)
    groups = [(np.flatnonzero(codes == c), local(c)[0]) for c in range(16)]

    def scatter(v):
        out = np.empty_like(v, dtype=float)
        for cells, block in groups:
            out[cells] = v[cells] @ block
        return np.bincount(nodes.ravel(), weights=out.ravel(), minlength=dim)

    def act(v):
        return scatter(v[nodes])+v.mean()

    freq_inverse = fc.fft_inverse(n, degree, radial)

    def pre(v):
        raw = rfft2(v.reshape(n, n, m), axes=(0, 1))
        sol = np.einsum('...ij,...j->...i', freq_inverse, raw)
        return irfft2(sol, s=(n, n), axes=(0, 1)).ravel()

    rhs = -scatter(np.broadcast_to(x/(2*degree), nodes.shape))
    rhs -= rhs.mean()
    A = LinearOperator((dim, dim), matvec=act, dtype=float)
    M = LinearOperator((dim, dim), matvec=pre, dtype=float)
    sol, info = cg(A, rhs, M=M, rtol=tol, atol=0, maxiter=1600)
    assert info == 0
    return sol.reshape(n, n, m)


@contextmanager
def exponent(beta):
    # The all-low preconditioner is homogeneous; its scalar is immaterial.
    old = fc.BETA

    def change(value):
        fc.BETA = value
        for cached in (fc.sector_kernel, fc.local_trial, fc.fft_inverse):
            cached.cache_clear()

    try:
        change(beta)
        yield
    finally:
        change(old)


def energy_oracle(b, degree, radial, tol):
    ratio = (1+b)/(1-b)
    H, W = ratio.numerator, ratio.denominator
    kernel, denominator = fc.sector_kernel(degree, radial)
    denominator *= H*W
    real = np.asarray(kernel, dtype=float)/float(denominator)
    m = 8*degree

    def coeff(code, bit):
        return H*H if (code >> bit) & 1 else W*W

    trace = np.vstack([np.zeros((1, m-1)), np.eye(m-1)])
    base = np.vstack([trace, np.zeros(((radial-1)*m, m-1))])
    internal = np.zeros((m*radial, 1+(radial-1)*m))
    internal[:m, 0] = -1
    internal[m:, 1:] = np.eye((radial-1)*m)

    @lru_cache(None)
    def local(code):
        K = np.zeros((m*radial, m*radial))
        for indices, bit in fc.sector_ids(degree, radial):
            K[np.ix_(indices, indices)] += coeff(code, bit)*real
        bulk = internal.T @ K @ internal
        coupling = internal.T @ K @ base
        ext = solve(bulk, -coupling, assume_a='pos')
        reduced = K[1:m, 1:m]+coupling.T @ ext
        diff = np.c_[-np.ones(m-1), np.eye(m-1)]
        return diff.T @ ((reduced+reduced.T)/2) @ diff, ext

    scale = fc.EXTENSION_SCALE
    matrices = []
    for code in range(16):
        ext = fc.quantize(local(code)[1], scale)
        node = np.vstack(((trace*scale).astype(np.int64)-ext[0], ext[1:])).astype(object)
        mat = np.zeros((m-1, m-1), dtype=object)
        for ids, bit in fc.sector_ids(degree, radial):
            v = node[ids]
            mat += coeff(code, bit)*(v.T @ (kernel @ v))
        matrices.append(mat)

    def upper(grid):
        sol = propose(grid, degree, radial, local, tol)
        trace_int = fc.quantize(sol, 2*degree*fc.TRACE_FACTOR)
        packed = fc.encode_trace(trace_int)
        assert np.array_equal(fc.decode_trace(packed), trace_int)
        result = fc.exact_energy(grid, degree, packed, matrices, denominator*scale**2)
        assert isinstance(result, F) and result > 0
        return result

    return upper


def evaluate(b, order, tag, upper):
    intervals = []
    for spin in images(tag):
        grid = (np.array(spin, dtype=np.int64)+1)//2
        assert grid.sum()*2 == grid.size
        assert np.array_equal(grid, grid.T[:, (-np.arange(len(grid))) % len(grid)])
        up, inv = upper(grid), upper(1-grid)
        assert up*inv >= 1
        intervals.append(((1-inv)/(1+inv), (up-1)/(up+1)))
    (a, d), (f, g) = intervals
    return (a-g)/b**order, (d-f)/b**order


def main():
    for i, (n, beta, _) in enumerate(TABLE):
        b = F(n, 100)
        params = (5, 11, 2e-7) if n <= 92 else (4, 12, 1e-5)
        with exponent(F(beta, 10**6)):
            upper = energy_oracle(b, *params)
            boxes = []
            for j, tag in enumerate('ABC'):
                a, d = evaluate(b, 5 if j == 2 else 7, tag, upper)
                if j:
                    a, d = -d, -a
                boxes.append((a*SCALE//1, -(-d*SCALE//1)))
                z, bounds = profile(j)
                l, r = bounds[i]
                assert z[i] == b*b and l <= a <= d <= r, (n, tag, boxes[-1])
            print(n, boxes, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
