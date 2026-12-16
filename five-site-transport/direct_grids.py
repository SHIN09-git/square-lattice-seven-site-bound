"""Optional direct construction and exact finite checks. Needs NumPy."""
from itertools import product

import numpy as np

from verify_cycles import CYCLES, gap


def build(L, R, A, B, m):
    n, a, b = 6*m, 8*A, 4*B
    H, e = L//2, 2*((R+1)//2)
    d = b+2*e
    assert L % 2 == 0 and R >= 3 and min(A, B, m) > 0
    assert 34*(a+2*R) <= H and 8*(n+1)*d <= L
    j = np.arange(L)[:, None]
    F = np.broadcast_to(1-2*(j % 2), (L, L)).astype(np.int8)
    W = np.zeros_like(F)
    r = np.arange(a)[None, :]
    h = (r+j % 2) % 4 + 4*(j % 2)
    i = 0
    for mask, fs, gs in CYCLES:
        for _ in range(len(fs)):
            start = i*(a+2*R)+R
            i += 1
            use_f = ((mask >> h) & 1).astype(bool)
            fb = np.broadcast_to(r//4 % 2, use_f.shape).copy()
            wb = np.zeros_like(fb)
            for run, (u, v, c) in enumerate(product(range(2), repeat=3)):
                for t in range(n+1):
                    j0 = (run*(n+1)+t)*d
                    fb[j0:j0+d] = c
                    rows = slice(j0+e, j0+e+b)
                    sign = np.arange(b)[:, None] % 4 // 2
                    fb[rows] = ((fs[t % len(fs)] >> h[rows]) & 1) ^ sign ^ u
                    if t < n:
                        wb[rows] = ((gs[t % len(gs)] >> h[rows]) & 1) ^ sign ^ v
            for alpha in (0, 1):
                cols = slice(start+alpha*H, start+alpha*H+a)
                F[:, cols] = use_f * (1-2*fb)
                W[:, cols] = (~use_f) * (1-2*(wb ^ alpha))
    assert i == 34
    assert np.array_equal(F, np.roll(F, H, axis=1))
    assert np.array_equal(-W, np.roll(W, H, axis=1))
    moved = np.roll(W, d, axis=0)
    assert np.array_equal(abs(moved), abs(W))
    assert np.all(abs(F)+abs(W) == 1)
    assert F.sum() == W.sum() == 0
    # Unskew r=x-y mod L, j=y.
    rx = (np.arange(L)[None, :] - j) % L
    return tuple(((s[j, rx] < 0).astype(np.int8)) for s in (F+W, F+moved))


def direct(g):
    words = np.zeros_like(g, dtype=np.int32)
    for i in range(16):
        words |= np.roll(g, (-(i//4), -(i % 4)), axis=(0, 1)).astype(np.int32) << i
    hist = np.bincount(words.ravel(), minlength=65536)
    for i in range(16):
        t = hist.reshape(-1, 2, 1 << i)
        t[:, 0] += t[:, 1]
    moments = hist[[v for v in range(65536) if v.bit_count() <= 5]]
    degree = sum((g != np.roll(g, step, axis=axis)).astype(np.int8)
                 for step, axis in product((-1, 1), range(2)))
    n = sum(int(((g != np.roll(g, -1, axis=a)) &
                 ((degree + np.roll(degree, -1, axis=a)) >= 6)).sum()) for a in range(2))
    return moments, n


P = 998244353


def spectra(g):
    n = len(g)
    assert all(P % k for k in range(2, int(P**0.5)+1))
    assert n & (n-1) == 0 and n*n < P and (P-1) % n == 0
    w = pow(3, (P-1)//n, P)
    assert pow(w, n, P) == 1 and pow(w, n//2, P) == P-1
    rev = [int(format(i, "0"+str(n.bit_length()-1)+"b")[::-1], 2) for i in range(n)]
    a = g.astype(np.int64)
    for _ in range(2):
        a = np.ascontiguousarray(a.T[:, rev])
        h = 1
        while h < n:
            z = np.array([pow(w, i*(n//(2*h)), P) for i in range(h)], dtype=np.int64)
            block = a.reshape(-1, 2, h)
            u = block[:, 0].copy()
            v = block[:, 1]*z % P
            block[:, 0] = (u+v) % P
            block[:, 1] = (u-v) % P
            h *= 2
    assert int(a[0, 0]) == int(g.sum())
    ix = -np.arange(n) % n
    return a * a[ix[:, None], ix[None, :]] % P


def main():
    for L in (958, 1024):
        x, y = build(L, 3, 1, 2, 1)
        a, p = direct(x)
        b, q = direct(y)
        assert np.array_equal(a, b) and p-q == gap(1, 2, 1)
        print(L, "downhill counts", p, q, "difference", p-q, "local <=5 all matched")
        if L == 1024:
            assert np.array_equal(spectra(x), spectra(y))
            print("NTT: all", L*L, "displacements matched")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    main()
