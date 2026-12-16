#!/usr/bin/env python3
"""Cubic through-phase counterexamples. Check the stored integer certificates.

Python >=3.10, NumPy. Optional --regenerate also needs SciPy; it does not
change the stored files. --write-certs is for explicitly rebuilding them.
"""
import argparse
from base64 import b64decode, b64encode
from collections import deque
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from math import factorial
from pathlib import Path
from textwrap import wrap
from zlib import compress, decompress

import numpy as np

ROOT = Path(__file__).resolve().parent
HALF = F(1, 2)
# n, m, lex cutoff, verified core coordinate bound R
PARAM = {128: (12, 1, (673, 53, 31, 6), 54),
         256: (8, 0, (861, 105, 42, 21), 107)}
CUT = {128: 4287, 256: 17455}
DIGEST = {
    128: ('a9f777a92cef8f78a5c3f1aab294413466b0018a71b4d66584bef96395d7cc49',
          '55159d76b9390705cce17b0daface3e2b4b437550defd80b6d12a912a498668a'),
    256: ('f78df54797facdc74fd3dfe4e2ccd825fc7d5b82be49510d667c8bfed8fb91b7',
          '8ea096ea36e5c8e4f0e6bd70250ccfcaae7f732c43b69c544ad2bd2e912b2086')
}
WITNESS = {
    6: [(0, 0, 3), (1, 1, 2), (2, 4, 4), (3, 5, 5), (4, 3, 1), (5, 2, 0)],
    8: [(0, 0, 2), (1, 2, 7), (2, 3, 1), (3, 7, 6), (4, 1, 3), (5, 4, 4),
        (6, 5, 0), (7, 6, 5)]
}


def geom(L):
    assert L in PARAM
    Z = 3*L//32
    return L//2, L//4, Z, Z+2, L//32, Z+3  # h, P, Z, C, W, r0


def below(L, a, b, j):
    n, m, (t, x, y, z), _ = PARAM[L]
    val = n*j + m*b + a
    return ((val < t) | ((val == t) & ((j < x) | ((j == x) &
            ((b < y) | ((b == y) & (a <= z)))))))


def build(L):
    h, P, Z, C, W, r0 = geom(L)
    R = PARAM[L][3]
    x, y, z = np.indices((h+1,)*3, dtype=np.int16)
    a, b, j = np.sort((x, y, z), axis=0)
    core = (j < C) | ((b > Z) & below(L, a, b, j))
    assert j[core].max() == R
    center = (((b == 0) & (j != C)) | ((a == 0) & (b == 2) & (j == C)) |
              ((a == 0) & (b >= 1) & (b <= 2) & (j == C+1)))
    rails = (a == W) & (b == W)
    # The sorted formula for the rails is only needed outside the core.
    def tube(i, k, l):
        return np.maximum(abs(k-P), abs(l-P)) <= np.minimum(r0, h-i)
    tx = tube(x, y, z)
    tubes = tx | tube(y, x, z) | tube(z, x, y)
    A = core | center | tubes | (rails & (j < h))
    B = core | center | rails | (tubes & (j < h))
    assert np.all(A[tx])
    assert P + r0 <= R and P - r0 > Z and W < Z
    assert np.array_equal(B[x > R],
                          (((tx & (x < h)) | ((y == z) & ((y == 0) | (y == W))))[x > R]))
    axial = (x > C+1) & (np.maximum(y, z) <= Z)
    assert np.array_equal(B[axial], ((y == z) & ((y == 0) | (y == W)))[axial])
    for X in (A, B):
        for perm in ((1, 0, 2), (0, 2, 1)):
            assert np.array_equal(X, X.transpose(perm))
    return A, B


def expand(L, folded):
    i = np.minimum(np.arange(L), L-np.arange(L))
    return folded[np.ix_(i, i, i)].astype(np.uint8)


def connected(mask, start):
    # A path in the closed positive octant lifts by fixed sign flips.
    # Use a plain flood fill on that octant, with no periodic wrap.
    assert mask[start]
    r = np.pad(mask, 1).ravel()
    n = mask.shape[0]+2
    seed = sum((a+1)*n**i for i, a in enumerate(reversed(start)))
    queue = deque([seed])
    r[seed] = False
    step = (1, -1, n, -n, n*n, -n*n)
    while queue:
        v = queue.popleft()
        for d in step:
            if r[v+d]:
                r[v+d] = False
                queue.append(v+d)
    assert not r.any()


def check_shell(L, fixed_hi, fixed_lo):
    h = L//2
    assert not np.any(fixed_hi & fixed_lo)
    connected(fixed_hi, (0, 0, 0))
    connected(fixed_lo, (h, h, h))
    var = ~(fixed_hi | fixed_lo)
    for fixed in (fixed_hi, fixed_lo):
        adj = np.zeros_like(fixed)
        for d in range(3):
            t = np.moveaxis(adj, d, 0)
            m = np.moveaxis(fixed, d, 0)
            t[1:] |= m[:-1]
            t[:-1] |= m[1:]
        assert adj[var].all()


def high_cycles(L, folded, tip):
    h, P, Z, C, W, _ = geom(L)
    assert tip in (W, P)
    # Signed coordinates are retained to check literal edge disjointness.
    u = [(x, 0, 0) for x in range(C)]
    u += [(C-1, 1, 0), (C-1, 2, 0), (C, 2, 0), (C+1, 2, 0), (C+1, 1, 0)]
    u += [(x, 0, 0) for x in range(C+1, h+1)]
    paths = [u] + [[(x, p, q) for x in range(h+1)]
                   for p, q in product((-tip, tip), repeat=2)]
    seen = set()
    for p in paths:
        p = p + [(L-x, y, z) for x, y, z in p[-2::-1]]
        assert tuple(b-a for a, b in zip(p[0], p[-1])) == (L, 0, 0)
        assert all(folded[min(x, L-x), abs(y), abs(z)] for x, y, z in p)
        for a, b in zip(p, p[1:]):
            assert sum(abs(i-j) for i, j in zip(a, b)) == 1
            edge = tuple(sorted(tuple(i % L for i in v) for v in (a, b)))
            assert edge not in seen
            seen.add(edge)
    assert set(map(tuple, np.argwhere(folded[h]))) == {(0, 0), (tip, tip)}


def tv(L, A, B):
    change = np.argwhere(A != B)
    assert len(change) == 24
    for k, offsets in WITNESS.items():
        starts = {tuple((p-u) % L) for p in change for u in offsets}
        assert len(starts) == 24*k
        def words(X):
            return {tuple(int(X[(x+i) % L, (y+j) % L, (z+l) % L])
                          for i, j, l in offsets) for x, y, z in starts}
        assert words(A).isdisjoint(words(B))
        result = F(24*k, L**3)
        assert result < F(1, 10000)
        print('D', k, '=', result)


def half_graph(L, low):
    # 0<=x<=h, 0<=y<=z<=h. Unit edges grouped under signs/swap of y,z.
    h = L//2
    sub = low.copy()
    i, j = np.tril_indices(h+1, -1)
    sub[:, i, j] = False
    x, y, z = (v.astype(np.int32) for v in np.nonzero(sub))
    N = len(x)
    ids = np.zeros(sub.shape, dtype=np.int32)
    ids[sub] = np.arange(1, N+1, dtype=np.int32)
    # Index zero in the map represents an absent voxel. Synthetic source=0,
    # sink=N+1; both attach to every present orbit of their terminal plane.
    parts = []
    def signs(q):
        return 1 + ((0 < q) & (q < h)).astype(np.int32)
    def add(axis, valid, wt):
        pts = [x, y, z]
        pos = np.flatnonzero(valid)
        dest = ids[tuple(a[pos] + int(b == axis) for b, a in enumerate(pts))]
        exists = dest > 0
        pos = pos[exists]
        parts.append((pos+1, dest[exists], wt[pos]))
    add(0, x < h, signs(y)*signs(z)*(1+(y < z)))
    add(1, y < z, 4*signs(z))
    add(2, z < h, 4*signs(y))
    left, right = np.flatnonzero(x == 0)+1, np.flatnonzero(x == h)+1
    parts += [(0*left, left, 100000+0*left),
              (right, N+1+0*right, 100000+0*right)]
    u, v, w = [np.concatenate(t).astype(np.int32) for t in zip(*parts)]
    assert np.all((u < v) & (w > 0))
    return N+2, u, v, w


def solve(graph, want_flow):
    # The solver is only a witness finder, not part of the checker.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, maximum_flow
    n, u, v, w = graph
    a = coo_matrix((w, (u, v)), shape=(n, n)).tocsr()
    assert a.nnz == len(w)
    a = a + a.T
    f = maximum_flow(a, 0, n-1).flow
    if want_flow:
        return np.asarray(f[u, v]).ravel().astype(np.int32)
    residual = a-f
    residual.eliminate_zeros()
    reach = breadth_first_order(residual, 0, directed=True, return_predecessors=False)
    side = np.zeros(n, dtype=np.uint8)
    side[reach] = 1
    return side


def check_flow(graph, flow, target):
    n, u, v, w = graph
    f = flow.astype(np.int64)
    assert f.shape == u.shape and np.all((-w <= f) & (f <= w))
    out = np.zeros(n, dtype=np.int64)
    np.add.at(out, u, f)
    np.add.at(out, v, -f)
    assert out[0] == target and out[-1] == -target
    assert (out[1:-1] == 0).all()


def check_cut(graph, side, target):
    n, u, v, w = graph
    assert side.shape == (n,) and np.all((side == 1) | (side == 0))
    assert side[0] == 1 and side[-1] == 0
    crossing = w[side[u] != side[v]]
    assert crossing.max() <= 8  # No terminal connector was cut.
    assert int(crossing.sum(dtype=np.int64)) == target


def low_certificate(L, least, most, args, stem='flow'):
    assert np.all(~least | most)
    for X in (least, most):
        assert np.array_equal(X, X.swapaxes(1, 2))
    target = CUT[L]
    path = ROOT / f'{stem}{L}.txt'
    g = half_graph(L, least)
    raw = None
    if args.write_certs or args.regenerate:
        f = solve(g, True)
    else:
        raw = decompress(b64decode(path.read_bytes()))
        f = np.frombuffer(raw, dtype='<i4', count=len(g[1]))
    check_flow(g, f, target)
    print('low flow', target, 'quotient edges', len(f))
    del g
    g = half_graph(L, most)
    if raw is None:
        side = solve(g, False)
    else:
        side = np.frombuffer(raw, dtype=np.uint8, offset=f.nbytes)
    check_cut(g, side, target)
    print('low cut', target, 'quotient nodes incl. terminals', len(side))
    if args.write_certs:
        packed = compress(f.astype('<i4').tobytes()+side.tobytes(), level=9)
        path.write_text('\n'.join(wrap(b64encode(packed).decode('ascii'), 88))+'\n')


def log_bound(x, b):
    assert x > 0 and b > 0
    assert sum(b**j/factorial(j) for j in range(25)) > x
    return b


def base(L, collar=0):
    h, P, Z, C, W, r0 = geom(L)
    d = h-PARAM[L][3]-HALF
    D = h-C-1-HALF
    u = W+HALF+collar
    U = Z+HALF
    alpha = (D-d)/(U-u)
    assert P-U-1 >= d and d+1 < P and alpha > 1 and D > d
    a, b = {128: (29445, 16303), 256: (37136, 15898)}[L]
    ln1 = log_bound(2*d, F(a, 10000))
    ln2 = log_bound(D/d, F(b, 10000))
    beta = (L**2/(2*d) + 4*(9+F(16, 3)*(d-HALF+ln1)-2*(d+1)**2/d))/L
    new = 2*u*u/D + 4*(1+alpha**2/3)/alpha**2*((D+alpha*u)*ln2-(D-d))
    return beta + (new-2*U*U/d)/L, D


def bounds(L, contrast):
    h, P, Z, C, W, r0 = geom(L)
    r = r0 + HALF
    H = L*(1+F(5, 6)*(2-1/r)+(L-2*r)/(4*r*r))/4
    beta0, D = base(L)
    c = contrast
    beta = beta0 + 5*(c-1)/(2*D*L)
    p = 1+F(5*(c-1), L**2)
    C0 = F(1+c, 2)
    assert H > 1 and beta > p and C0 > p
    return (H+C0-2)/(H*C0-1), (beta*C0-p*p)/(c*(beta+C0-2*p))


def options():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--regenerate', action='store_true')
    g.add_argument('--write-certs', action='store_true')
    p.add_argument('--raw', type=Path)
    if not __debug__:
        raise SystemExit('Assertions required: please run without -O.')
    return p.parse_args()


def main():
    args = options()
    for L in PARAM:
        print('L', L)
        A, B = build(L)
        raw = [expand(L, X) for X in (A, B)]
        for tag, X, digest in zip('AB', raw, DIGEST[L]):
            assert X.sum() == L**3//2 and sha256(X).hexdigest() == digest
            print(tag, digest)
            if args.raw:
                args.raw.mkdir(parents=True, exist_ok=True)
                (args.raw / f'{tag}{L}.raw').write_bytes(X.tobytes())
        tv(L, *raw)
        del raw, X
        h, P, Z, C, W, r0 = geom(L)
        check_shell(L, A & B, ~(A | B))
        high_cycles(L, A, P)
        high_cycles(L, B, W)
        low_certificate(L, ~(A | B), ~(A & B), args)
        print('beta0, D', *base(L))
        rows = {128: [('2.58', '0.00766'), ('9.05', '0.01041'),
                      ('23.45', '0.01104'), ('27.98', '0.01110')],
                256: [('1.60', '0.00255'), ('6.46', '0.00505'),
                      ('32.21', '0.00562'), ('54.83', '0.00567')]}[L]
        for c, (ratio, gap) in zip((2000, 10000, 100000, 1000000), rows):
            a, b = bounds(L, c)
            assert a > F(ratio)*b and a-b > F(gap)
            print(c, 'lo', a, 'hi', b, 'ratio >', ratio, 'gap >', gap)
    print('PASS')


if __name__ == '__main__':
    main()
