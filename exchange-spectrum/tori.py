"""Generate and audit explicit periodic tori with multiple independent switches."""
from itertools import product
from math import prod
import argparse
import numpy as np
from spectrum import positions, delta


def make(sectors, R, a, b, H=None):
    """Return fixed and movable layers. Arrays are indexed by row y and column x."""
    assert a > 0 and b > 0 and R >= 3
    nslot = 1 << len(sectors)
    span = 4*b + 2*R
    lanes = [(s, bits) for s in sectors for bits in
             product((1, -1), repeat=len(positions(s))-2)]
    width = 8*a + 2*R
    C = width*len(lanes)
    if H is None:
        H = max(2*C, span*nslot) + 1
    assert H >= max(2*C, span*nslot)
    L = 2*H
    F = np.empty((L, L), dtype=np.int8)
    W = np.zeros_like(F)
    for alpha, beta in product(range(2), repeat=2):
        x0, y0 = alpha*H, beta*H
        f = F[y0:y0+H, x0:x0+H]
        w = W[y0:y0+H, x0:x0+H]
        f[:] = (-1)**alpha
        f[:, :C] = 1
        f[:, C:2*C] = -1
        for i, (s, other) in enumerate(lanes):
            z = ((-1)**alpha, (-1)**beta, *other)
            bit = sectors.index(s)
            trace = np.ones(H, dtype=np.int8)
            for j in range(nslot):
                if (j >> bit) & 1:
                    trace[span*j:span*(j+1)] = -1
            for col in range(a):
                u = i*width+R+8*col
                w[:, u] = prod(z)*trace
                f[:, u] = 0
                f[:, u+C] = z[0]
                for (dx, dy), value in zip(positions(s), z):
                    rows = slice(R+1+dy, R+4*b, 4)
                    f[rows, u+dx] = value
                    f[rows, u+dx+C] = z[0]
    assert F.sum() == W.sum() == 0
    assert np.all(abs(F)+abs(W) == 1)
    assert (W[:, :H] == -W[:, H:]).all() and (W[:H] == -W[H:]).all()
    # The mixed half-period difference detects the (-,-) component of F.
    assert not np.any(F[:H, :H]-F[:H, H:]-F[H:, :H]+F[H:, H:])
    return F, W


def bins(x):
    d = sum((np.roll(x, s, axis) != x).astype(np.int8)
            for axis, s in product(range(2), (-1, 1)))
    h = np.zeros(7, dtype=np.int64)
    for axis in (0, 1):
        changed = np.roll(x, -1, axis) != x
        j = d + np.roll(d, -1, axis) - 2
        h += np.bincount(j[changed], minlength=7)
    return h


def deck(x, k):
    # Every all-plus mask in a translated 4-by-4 square. Inclusion-exclusion
    # gives every labelled marginal, including placements crossing a seam.
    codes = np.zeros_like(x, dtype=np.uint16)
    for i in range(16):
        codes <<= 1
        codes |= (np.roll(x, (i//4, i % 4), (0, 1)) > 0)
    hist = np.bincount(codes.ravel(), minlength=65536)
    for i in range(16):
        a = hist.reshape(-1, 2, 1 << i)
        a[:, 0] += a[:, 1]
    return hist[[m for m in range(65536) if m.bit_count() <= k]]


def all_pairs(x):
    L = len(x)
    rows = [int.from_bytes(row.tobytes(), "little")
            for row in np.packbits(x > 0, axis=1, bitorder="little")]
    out = []
    for a in range(L):
        shift = [((r << a) | (r >> (L-a))) & ((1 << L)-1) for r in rows]
        two = shift+shift
        for b in range(L):
            out.append(sum((r ^ two[j+b]).bit_count() for j, r in enumerate(rows)))
    return out


def audit(sectors, a=1, b=1, all_codes=True, compare_all_pairs=False):
    F, W = make(sectors, 3, a, b)
    k = 2*(min(sectors)//2)+1
    spectra = set()
    n = 1 << len(sectors)
    js = list(range(n)) if all_codes else sorted({0, n-1, *(1 << i for i in range(len(sectors)))})
    for j in js:
        x = F + np.roll(W, -(4*b+6)*j, axis=0)
        assert (abs(x) == 1).all() and x.sum() == 0
        y = bins(x)
        obs = deck(x, k)
        if not j:
            ref, base = obs, y
        assert np.array_equal(obs, ref)
        expected = base.copy()
        for i, s in enumerate(sectors):
            if (j >> i) & 1:
                expected -= a*b*np.array(delta(s))
        assert np.array_equal(y, expected), (sectors, j, y, expected)
        spectra.add(tuple(y))
        if compare_all_pairs:
            pairs = all_pairs(x)
            if not j:
                ref_pairs = pairs
            assert ref_pairs == pairs
    assert len(spectra) == len(js)
    print("L", len(F), "sectors", sectors, "spectra", len(js), "masks", len(ref),
          "base bins", base.tolist(), "all shifts explicitly checked", compare_all_pairs,
          flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true", help="Check every joint switch setting.")
    args = p.parse_args()
    audit([2, 3], compare_all_pairs=True)
    audit([2], a=2, b=3, compare_all_pairs=True)
    for first in (6, 4, 2):
        audit(list(range(first, 7)), all_codes=args.full)
