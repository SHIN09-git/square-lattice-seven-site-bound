"""Finite checks for the order witnesses, independent of the continuum limit.

Requires Python 3.10+ and NumPy. No downloads; at most one 210^3 int8 grid
plus temporaries. Fractions are exact; the full grids are checked sitewise.
"""
from fractions import Fraction as F
from functools import cache
from itertools import permutations, product
from math import factorial
import numpy as np


def one_spin(coords, sign, triad, axes_private, star_private):
    """Selector and carrier evaluated directly; no moments used here."""
    support = sum((x % 3 != 0).astype(np.int8) for x in coords)
    total = sum(coords)
    out = np.ones(np.broadcast_shapes(*(x.shape for x in coords)), dtype=np.int8)
    for x in coords:
        carrier = sign * (1 - 2 * ((total - x) % 2)) if triad else 1 - 2 * (x % 2)
        if axes_private:
            t = x % 5
            val = np.where(t == 0, 1, np.where((t == 1) | (t == 4), carrier, -carrier))
        else:
            val = carrier
        np.copyto(out, val.astype(np.int8), where=(support == 1) & (x % 3 != 0))
    if not triad:
        carrier = sign * (1 - 2 * (total % 2))
        if star_private:
            # Sites +/- e_i and +/- 2e_i in F_7^d, represented by their
            # squared distance to zero AND the support-cardinality test.
            count7 = sum((x % 7 != 0).astype(np.int8) for x in coords)
            t = sum(np.minimum(x % 7, (-x) % 7) ** 2 for x in coords)
            val = np.where((count7 == 1) & (t == 1), carrier,
                           np.where((count7 == 1) & (t == 4), -carrier, 1))
        else:
            val = carrier
        np.copyto(out, val.astype(np.int8), where=(support == 0))
    return out


def audit(d, triad, a, p, expected):
    n = 6 * (5 if a else 1) * (7 if p else 1)
    eye = np.eye(d, dtype=int)
    shifts = [tuple(s * v) for v in eye for s in ((10, 16) if a else (10,))]
    if not triad:
        shifts += [tuple(s * eye[0]) for s in ((0, 30) if p else (0,))]
    m = len(shifts)
    assert len({tuple(int(x % n) for x in u) for u in shifts}) == m
    axes = tuple(range(d))
    slab = np.ogrid[tuple(slice(0, n) if i else slice(0, 1) for i in axes)]
    totals, means = [], []
    for sign in (1, -1):
        f = np.empty((n,) * d, dtype=np.int8)
        for x in range(n):
            f[x:x+1] = one_spin([slab[0] + x, *slab[1:]], sign, triad, a, p)
        assert np.all(np.abs(f) == 1)
        for j in axes:
            assert np.array_equal(f, np.take(f, (-np.arange(n)) % n, axis=j))
            assert np.array_equal(f, np.swapaxes(f, j, 0))
        means.append(int(f.sum(dtype=np.int64)))
        z = np.ones_like(f)
        for u in shifts:
            z *= np.roll(f, tuple(-z0 for z0 in u), axis=axes)
        totals.append(int(z.sum(dtype=np.int64)))
    assert means[0] == means[1]
    diff = F(totals[0] - totals[1], n ** d)
    assert diff == expected
    print(f"d={d} m={m} n={n:3d} sums={totals} delta={diff} symmetry=OK")


def triangular():
    """Hexagonal Voronoi-cell labels on the triangular lattice."""
    n = 6
    def rot(x, y):
        return (-y % n, (x + y) % n)
    def orb(z):
        o = set()
        for _ in range(6):
            o.update([z, z[::-1]])
            z = rot(*z)
        return o
    sites = set(product(range(n), repeat=2))
    bg = orb((1, 0)) | orb((2, 0)) | orb((1, 1))
    assert len(bg) * 2 == n * n
    w = [(1, 0), (0, 1), (1, -1)]
    def label(x, y, s):
        for a, b in w:
            if any((x - j*a) % 3 == (y - j*b) % 3 == 0 for j in (-1, 1)):
                return s * (-1) ** ((a*y-b*x) % 2)
        return 1
    sums = []
    for s in (1, -1):
        assert all(label(x, y, s) == label(*rot(x, y), s) == label(y, x, s)
                   for x, y in sites)
        sums.append(sum(np.prod([label(x + 4*a, y + 4*b, s) for a, b in w])
                        for x, y in sites))
    assert F(int(sums[0]-sums[1]), n*n) == F(2, 9)
    print('D6 triangular: 6x6, sums', [int(x) for x in sums], 'delta=2/9; background 18/36')


def check_chains(d, m):
    """Sum via Hamilton-path DP and via all permutations independently."""
    @cache
    def extend(u, mask):
        if not mask:
            return F(1)
        return sum(extend(v, mask ^ (1 << v)) / abs(v-u)**d
                   for v in range(m) if mask & (1 << v))
    full = (1 << m) - 1
    dpsum = sum(extend(v, full ^ (1 << v)) for v in range(m))
    den = factorial(m-1)**d
    # Use an over-common denominator; there are exactly m-1 edges.
    denominator = den**(m-1)
    val = 0
    for perm in permutations(range(m)):
        p = 1
        for a, b in zip(perm, perm[1:]):
            p *= abs(a-b)
        val += denominator // (p**d)
    assert F(val, denominator) == dpsum >= 2
    parallel = (1 - d) ** (m - 1)
    trace = parallel + d - 1
    assert (trace == 0) == (m == 2 or (d == 2 and m % 2 == 0))
    print(f"chain d={d} m={m} sum={dpsum} longitudinal={parallel} trace={trace}")


if __name__ == '__main__':
    for x in [
        (2, False, False, False, F(2, 9)),
        (2, False, False, True,  F(-4, 441)),
        (2, False, True,  False, F(8, 225)),
        (2, False, True,  True,  F(-16, 11025)),
        (3, True,  False, False, F(2, 27)),
        (3, False, False, False, F(2, 27)),
        (3, False, False, True,  F(-4, 9261)),
        (3, True,  True,  False, F(16, 3375)),
        (3, False, True,  False, F(16, 3375)),
        (3, False, True,  True,  F(-32, 1157625)),
    ]:
        audit(*x)
    triangular()
    for dim in (2, 3):
        for length in range(2, 9):
            check_chains(dim, length)
