#!/usr/bin/env python3
"""Certified intervals from registered partial voxel labels. Python 3.10+, stdlib.

    python3 -B probes.py
    python3 -B probes.py --raw 128 sample.raw

The demo loads complete old fixtures to emulate a point oracle; certify()
receives only a callback. Consult probes.md for the continuum proof and costs.
"""
from argparse import ArgumentParser
from collections import deque
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import sys


class Abstain(Exception):
    """A sharp certificate was not obtained; do not infer a negative result."""


def access():
    """Energy in one 8x8 transverse patch: constant + inverse/c."""
    grid = [0, F(1, 2), 1, 2, 4]
    deficit = [[0, 0, 0, 0, 0],
               [246, 163, 54, 18, 0],
               [91, 74, 49, 18, 0],
               [25, 24, 22, 13, 0],
               [0, 0, 0, 0, 0]]
    V = [[min(p, F(1, 2))-F(d, 1000) for d in row]
         for p, row in zip(grid, deficit)]
    cost = [F(0), F(0)]
    for i, (a, b) in enumerate(zip(grid, grid[1:])):
        for j, (u, v) in enumerate(zip(grid, grid[1:])):
            h, k = F(b-a), F(v-u)
            A, B = ((V[i+1][m]-V[i][m])/h for m in (j, j+1))
            C, D = ((V[m][j+1]-V[m][j])/k for m in (i, i+1))
            axial = u*(A*A+A*B+B*B)/3 + k*(A*A+2*A*B+3*B*B)/12
            radial = (u+k/2)*(C*C+C*D+D*D)/3
            cost[int(i == 0 and j != 0)] += 16*h*k*(axial+radial)
    return tuple(cost)


PATCH, PATCH_LOW = access()


def J(width):
    return F((width-1)**2, 12*width)


def tubeR(L, w):
    return 1+F(5, 3)*(1-F(1, w))+F(L-w, w*w)


def tube_size(L, w):
    if w == 1:
        return L
    r = (w-1)//2
    return (L-2*r+1)*w*w + sum((2*abs(x)+1)**2 for x in range(1-r, r))


def endpoints(L, c, g, z, w, ell, t, d, b, G):
    """Seven integers + one rational G, given the common L and contrast."""
    old = F(1, c)
    if g:
        if not (t == 1 and w % 2 and w >= 3 and 64*g+9*z <= L*L):
            raise ValueError("inconsistent aperture summary")
        energy = g*(PATCH+PATCH_LOW/c) + (L*L-64*g-9*z)*old
    else:
        if not (9*z <= d <= d+b <= L*L and t % 2 and t > 0):
            raise ValueError("inconsistent shoulder summary")
        energy = old*(d-9*z+b*(1+J(t))+F(L*L-d-b, t))
    energy += z*(F(1, ell)+8*(1+J(ell))*old)
    seam = g+z+(L*L-g-z)*old
    low = max(old, (g/tubeR(L, w)+G)/L)
    high = min(F(1), energy/L, seam/L)
    assert isinstance(low, F) and isinstance(high, F) and low <= high
    return low, high


def certify(L, c, read):
    """Inspect only named labels. No fraction, prior family or isotropy needed."""
    if L < 64 or L % 16 or c < 1 or type(c) is not int:
        raise ValueError("use L a multiple of 16 >= 64 and integer contrast >= 1")
    h = L//2
    budget = (3*L**3-1)//100
    cache = {}

    def get(i, p):
        key = ((h+i) % L, p[0] % L, p[1] % L)
        if key not in cache:
            if len(cache) >= budget:
                raise Abstain("point budget")
            value = read(*key)
            if value not in (0, 1):
                raise Abstain("uncertain label")
            cache[key] = int(value)
        return cache[key]

    def off(p, y, z):
        return (p[0]+y) % L, (p[1]+z) % L

    def near(p, r):
        return (off(p, y, z) for y, z in product(range(-r, r+1), repeat=2))

    def dist(p, q):
        return max(abs((u-v+h) % L-h) for u, v in zip(p, q))

    centres = [p for p in product(range(L), repeat=2) if get(0, p)]
    if len(centres)*9 > L*L or 18*len(centres)+L*L > budget:
        raise Abstain("too many apertures")
    flares, wires = [], []
    for p in centres:
        if not all(get(i, p) for i in (-1, 1)):
            raise Abstain("unclassified seam site")
        ring = sum(get(i, q) for i in (-1, 1) for q in near(p, 1) if q != p)
        if ring == 16:
            flares.append(p)
        elif ring == 0:
            wires.append(p)
        else:
            raise Abstain("mixed shoulder")
    g, z = len(flares), len(wires)
    if any(dist(p, q) < 8 for p, q in combinations(flares, 2)):
        raise Abstain("access patches overlap")
    if any(dist(p, q) < 3 for p, q in combinations(wires, 2)):
        raise Abstain("sleeves overlap")
    if any(dist(p, q) < 6 for p in flares for q in wires):
        raise Abstain("access patch touches sleeve")

    ell = 3*L//4-1 if z else 1
    for p in wires:
        for i in range(1, (ell+1)//2):
            if any(get(sign*i, q) for sign in (-1, 1)
                   for q in near(p, 1) if q != p):
                ell = 2*i-1
                break

    # A winding path search restricted to explicitly read pixels. At a gap
    # inspect the nearest two cells sideways and one layer before/after.
    used, lengths = set(), []
    G = F(0)
    for p in wires:
        missing = {i for i in range(1, L) if not get(i, p)}
        extra = {j for i in missing for j in (i-1, i, i+1) if 1 <= j < L}
        good = {(i, 0, 0) for i in range(1, L) if i not in missing}
        good |= {(i, y, z0) for i in sorted(extra)
                 for y, z0 in product(range(-2, 3), repeat=2)
                 if get(i, off(p, y, z0))}
        good = {v for v in good if (v[0], off(p, *v[1:])) not in used}
        source, sink = (1, 0, 0), (L-1, 0, 0)
        if source not in good or sink not in good or (0, p) in used:
            continue
        seen = {source: None}
        queue = deque([source])
        while queue and sink not in seen:
            i, y, z0 = queue.popleft()
            for v in ((i+1, y, z0), (i-1, y, z0), (i, y+1, z0),
                      (i, y-1, z0), (i, y, z0+1), (i, y, z0-1)):
                if v in good and v not in seen:
                    seen[v] = (i, y, z0)
                    queue.append(v)
        if sink not in seen:
            continue
        path = [(0, p)]
        v = sink
        while v is not None:
            path.append((v[0], off(p, *v[1:])))
            v = seen[v]
        assert len(path) == len(set(path)) and not used.intersection(path)
        used.update(path)
        lengths.append(len(path))
        G += F(1, len(path))

    t = 1
    w, d, b = 1, 0, 0
    if g:
        # Additional volume is a conservative estimate (two layers already read).
        for trial in range(3, L, 2):
            if len(cache)+g*(tube_size(L, trial)-1) > budget:
                break
            if any(dist(p, q) < trial for p, q in combinations(flares, 2)):
                break
            if any(dist(p, q) < (trial+5)//2 for p in flares for q in wires):
                break
            w = trial
        if w < 3:
            raise Abstain("no tube fits")
        for p in flares:
            for i in range(-h, h):
                for q in near(p, min(abs(i), (w-1)//2)):
                    if not get(i, q):
                        raise Abstain("interrupted tube")
                    assert (i % L, q) not in used
    else:
        # Largest affordable odd uniform window, conservatively ignoring
        # overlap with pre-read wire labels outside the central layer.
        t = 1+2*((budget-len(cache))//(2*L*L))
        D = {q for p in wires for q in near(p, 1)}
        for p in product(range(L), repeat=2):
            # Read all selected layers even if an earlier one was high.
            if sum(get(i, p) for i in range(-(t//2), t//2+1)):
                D.add(p)
        B = {q for p in D for q in near(p, 1)}-D
        d, b = len(D), len(B)
    summary = g, z, w, ell, t, d, b, G
    interval = endpoints(L, c, *summary)
    assert len(cache)*100 < 3*L**3
    return interval, summary, len(cache), lengths


def raw_run(L, c, data, title):
    if len(data) != L**3:
        raise ValueError("wrong number of voxel bytes")
    q = 0

    def read(x, y, z):
        nonlocal q
        q += 1
        return data[(x*L+y)*L+z]

    interval, summary, count, lengths = certify(L, c, read)
    assert count == q
    lo, hi = interval
    print(title, L, "c", c, "reads", q, f"({100*q/L**3:.5f}%)",
          "summary", *summary, "paths", lengths)
    print("  interval", lo, hi, "width", f"{float(hi/lo):.8g}")
    return interval


def main():
    if not __debug__:
        raise SystemExit("Run without -O; assertions are checks.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs=2, metavar=("L", "FILE"))
    parser.add_argument("--contrast", type=int, default=10**6)
    opt = parser.parse_args()
    c = opt.contrast
    print("access", PATCH, PATCH_LOW)
    assert PATCH+PATCH_LOW/10**6 < F(619, 1000)
    if opt.raw:
        L, filename = opt.raw
        raw_run(int(L), c, Path(filename).read_bytes(), Path(filename).name)
        return
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent/"finite-voxel-gates"))
    import verify
    import bipercolating as bi
    for L in (128, 256):
        for kind in ("M1", "M2"):
            if kind == "M1":
                a, b, edits = verify.geometry(L)
            else:
                masks, edits = bi.build(L)
                a, b = bi.expand(L, masks)
            assert len(edits) == 6*{128: 4, 256: 32}[L]
            print(kind, "fixture SHA256", sha256(a).hexdigest(), sha256(b).hexdigest())
            A = raw_run(L, c, a, kind+"-A")
            B = raw_run(L, c, b, kind+"-B")
            print("  A.lower/B.upper", float(A[0]/B[1]))
            if c == 10**6 and kind == "M2":
                assert max(A[1]/A[0], B[1]/B[0]) < 5
                assert A[0] > B[1]*{128: 60, 256: 240}[L]
    print("PASS")


if __name__ == "__main__":
    main()
