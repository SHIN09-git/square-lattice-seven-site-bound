"""Recompute the 21-site certificate without a solver. Python 3.10+, NumPy."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, product
from pathlib import Path

import numpy as np

P = [(x, y) for y in range(-2, 3) for x in range(-2, 3) if abs(x)+abs(y) <= 3]
CENTRE = [p for p in P if max(map(abs, p)) <= 1]
DIRECTIONS = [(1, 0), (1, 1)]
KEYS = [(a, b) for a in range(1, 5) for b in range(min(a, 6-a)+1)]
GROUP = [(i, j, k) for i in (1, -1) for j in (1, -1) for k in (0, 1)]
EDGES = [(a, b) for a, b in combinations(CENTRE, 2)
         if abs(a[0]-b[0])+abs(a[1]-b[1]) == 1]
TOTAL = 66866118


def act(g, p):
    a, b, swap = g
    return a*p[swap], b*p[1-swap]


def offset(p, d):
    return p[0]+d[0], p[1]+d[1]


def region(d):
    return [p for p in P if offset(p, d) in P]


def read():
    text = Path(__file__).with_suffix(".txt").read_text(encoding="ascii")
    groups = [s.splitlines()[1:] for s in text.split("#")[1:]]
    assert len(groups) == 8
    scale = int(groups[0][0])
    denom, hi, lo, *coef = map(int, groups[1][0].split())
    assert 0 < scale <= 2*10**12 and 0 < denom <= 10**8
    assert scale % denom == scale % 12 == 0
    assert max(map(abs, [hi, lo, *coef])) <= denom and len(coef) == 12

    def items(lines, exp):
        t = {}
        for line in lines:
            row = line.split()
            unit = 10**int(row.pop(0)) if exp else 1
            for entry in row:
                k, v = map(int, entry.split(":"))
                assert k not in t and 0 < abs(unit*v) <= scale
                t[k] = int(unit*v)
        return t
    return (scale, denom, hi, lo, coef,
            [items(g, True) for g in groups[2:6]], [items(g, False) for g in groups[6:]])


def table(d, params):
    # Symbolic lookup by actual site permutations, independent of the search.
    a = region(d)
    n = len(a)
    assert n in (14, 16)
    x = np.arange(1 << n, dtype=np.int64)
    full = len(x)-1
    mirror = [(v, u) if d[1] else (u, -v) for u, v in a]
    reverse = [(-u-d[0], -v-d[1]) for u, v in a]

    def perm(shape):
        return sum(((x >> a.index(p)) & 1) << j for j, p in enumerate(shape))

    y = perm(mirror)
    m = np.minimum.reduce((x, y, full-x, full-y))
    z = perm(reverse)
    r = m[z]
    out = np.zeros(len(x), dtype=np.int64)
    for code, value in params.items():
        assert 0 <= code < len(x) and code == m[code] and code < r[code]
        out[code] = value
    result = out[m] - out[r]
    assert np.array_equal(result, result[y]) and np.array_equal(result[z], -result)
    assert np.array_equal(result, result[::-1])
    return result


def key(a, b):
    x, y = abs(a[0]-b[0]), abs(a[1]-b[1])
    return max(x, y), min(x, y)


def dual(cert, tight=None):
    scale, denom, hi, lo, coef, potentials, _ = cert
    tables = [np.stack([table(d, potentials[i+2*j]) for j in (0, 1)])
              for i, d in enumerate(DIRECTIONS)]
    mult = scale//denom
    pairs = list(combinations(P, 2))
    counts = Counter(key(a, b) for a, b in pairs)
    assert list(sorted(counts)) == KEYS
    price = {}
    for k, c in zip(KEYS, coef):
        price[k], rem = divmod(mult*c, counts[k])
        assert rem == 0
    # Encode each translated subregion directly as a column of binary weights.
    masks = []
    for d in DIRECTIONS:
        for g in GROUP:
            for shift in ((0, 0), d):
                col = [0]*21
                for j, p in enumerate(region(d)):
                    col[P.index(act(g, offset(p, shift)))] = 1 << j
                masks.append(col)
    masks = np.array(masks, dtype=np.int32).T.copy()
    assert masks.shape == (21, 32)
    maximum = [-(10**17), -(10**17)]
    # Complementing every site keeps the score, products and potential unchanged.
    size = 1 << 15
    for start in range(0, 1 << 20, size):
        words = np.arange(start, start+size, dtype=np.int32)
        x = (words[:, None] >> np.arange(21, dtype=np.int32)) & 1
        cols = dict(zip(P, x.T.copy()))
        degree = {p: sum(cols[p] ^ cols[offset(p, d)] for d in
                         ((1, 0), (0, 1), (-1, 0), (0, -1))) for p in CENTRE}
        score = sum((cols[a] ^ cols[b]) * (degree[a]+degree[b] >= 6) for a, b in EDGES)
        base = score.astype(np.int64)*(scale//12)
        for a, b in pairs:
            base += price[key(a, b)] * (1-2*(cols[a] ^ cols[b])).astype(np.int64)
        # Twice the dual left side. Use both sides of every overlap explicitly.
        value = np.stack((2*base, -2*base))
        positions = (x @ masks).T.reshape(2, 8, 2, size)
        for t, which in zip(tables, positions):
            for left, right in which:
                value += t[:, left] - t[:, right]
        for i, bound in enumerate((hi, lo)):
            maximum[i] = max(maximum[i], int(value[i].max()))
            assert maximum[i] <= 2*mult*bound
            if tight is not None:
                same = words[value[i] == 2*mult*bound]
                tight[i].update(map(int, same))
    assert maximum == [2*mult*hi, 2*mult*lo]
    print("Covered 2097152 words by complement symmetry. Integer maxima:", maximum)
    return Q(hi+lo, denom)


def primal(masses):
    # Expand every orbit into all labelled, oriented patches. Verify the full
    # overlap histograms and every pair placement, without quotienting either.
    assert min(masses.values()) > 0 and sum(masses.values()) == TOTAL
    total = 16*TOTAL
    score = 0
    drift = [Counter(), Counter()]
    corr = Counter()
    for code, weight in masses.items():
        assert 0 <= code < (1 << 21)
        for g, flip in product(GROUP, (0, 1)):
            w = {p: ((code >> P.index(act(g, p))) & 1) ^ flip for p in P}
            assert sum(w[p] << j for j, p in enumerate(P)) >= code
            for i, d in enumerate(DIRECTIONS):
                a = region(d)
                drift[i][tuple(w[p] for p in a)] += weight
                drift[i][tuple(w[offset(p, d)] for p in a)] -= weight
            for p, q in combinations(P, 2):
                corr[p, q] += weight*(1 if w[p] == w[q] else -1)
            for p, q in EDGES:
                if w[p] == w[q]:
                    continue
                # Compare incident energies directly, omitting the exchanged bond.
                others = [w[t] != w[s] for t in (p, q) for s in P
                          if s not in (p, q) and key(t, s) == (1, 0)]
                assert len(others) == 6
                if sum(others) > 3:
                    score += weight
    assert not any(v for h in drift for v in h.values())
    params = {}
    for (a, b), val in corr.items():
        assert params.setdefault(key(a, b), val) == val
    assert len(corr) == 210
    return Q(score, total*12), [Q(params[k], total) for k in KEYS]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    cert = read()
    gap = dual(cert)
    high, c = primal(cert[-1][0])
    low, e = primal(cert[-1][1])
    assert high-low == gap == Q(1321765, 3110052) and c == e
    assert gap < Q(17, 40)
    print("Primal scores:", high, low)
    print("Exact gap:", gap, "half-gap:", gap/2)
    print("Shortfall from 17/80:", Q(17, 80)-gap/2)


if __name__ == "__main__":
    main()
