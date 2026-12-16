"""Exact corner-contact graph for periodic square pixels. Standard library only."""
from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'five-deck-conductivity'))
from samples import images

if not __debug__:
    raise RuntimeError("assertions required")

ZERO = (F(0), F(0))


def shift(a, b):
    return a[0]+b[0], a[1]+b[1]


def sub(a, b):
    return a[0]-b[0], a[1]-b[1]


def graph(g, sign):
    """Periods have value 1, not L, so the graph energy requires no area factor."""
    L = len(g)
    labels = {}
    clusters = []

    def high(i, j):
        return g[i % L][j % L] == sign

    for r, c in product(range(L), repeat=2):
        if not high(r, c) or (r, c) in labels:
            continue
        k = len(clusters)
        stack = [(r, c)]
        labels[r, c] = (k, (0, 0))
        for i, j in stack:
            for a, b in ((i+1, j), (i-1, j), (i, j+1), (i, j-1)):
                if not high(a, b):
                    continue
                loc = a % L, b % L
                data = k, (-(b//L), -(a//L))
                if loc in labels:
                    if labels[loc] != data:
                        raise ValueError("edge-connected cluster winds")
                else:
                    labels[loc] = data
                    stack.append((a, b))
        clusters.append(stack)

    def at(i, j):
        k, a = labels[i % L, j % L]
        return k, shift(a, (j//L, i//L))

    edges = []
    for i, j in product(range(L), repeat=2):
        if high(i, j) == high(i+1, j+1) != high(i+1, j) == high(i, j+1):
            (a, u), (b, v) = ((at(i, j), at(i+1, j+1)) if high(i, j) else
                              (at(i, j+1), at(i+1, j)))
            edges.append((a, b, sub(u, v)))
    return clusters, labels, edges


def solve(count, edges):
    """Exact symmetric Schur elimination, two simultaneous fields and a stationarity check."""
    M = {k: defaultdict(F) for k in range(count+2)}
    for a, b, (p, q) in edges:
        row = ((a, 1), (b, -1), (count, p), (count+1, q))
        for i, x in row:
            for j, y in row:
                if x*y:
                    M[i][j] += x*y
    stack = []
    while len(M) > 2:
        k = min((i for i in M if i < count), key=lambda i: (len(M[i]), i))
        row = M.pop(k)
        diag = row.pop(k, 0)
        rem = {i: c for i, c in row.items() if c}
        assert diag > 0 or (diag == 0 and not rem)
        weights = {i: -c/diag for i, c in rem.items()}
        stack.append((k, weights))
        for i in row:
            M[i].pop(k, None)
        for i, x in weights.items():
            for j, y in rem.items():
                M[i][j] += x*y
    values = {count: (F(1), F(0)), count+1: (F(0), F(1))}
    for k, weights in reversed(stack):
        values[k] = tuple(sum((w*values[i][j] for i, w in weights.items()), F(0))
                          for j in (0, 1))
    currents = [ZERO]*count
    mat = [[F(0), F(0)], [F(0), F(0)]]
    for a, b, v in edges:
        drop = shift(sub(values[a], values[b]), v)
        currents[a] = shift(currents[a], drop)
        currents[b] = sub(currents[b], drop)
        for i, j in product((0, 1), repeat=2):
            mat[i][j] += drop[i]*drop[j]
    assert all(t == ZERO for t in currents)
    assert all(mat[i][j] == M[count+i][count+j] for i, j in product((0, 1), repeat=2))
    return mat, values


def evaluate(g, sign):
    clusters, labels, edges = graph(g, sign)
    mat, values = solve(len(clusters), edges)
    return mat, len(clusters), len(edges), values, labels


def bound(g, sign):
    L = len(g)
    clusters, labels, edges = graph(g, sign)
    mat, values = solve(len(clusters), edges)
    # Set the otherwise free gauge of each contact component near the affine field.
    links = [set() for _ in clusters]
    for a, b, _ in edges:
        links[a].add(b)
        links[b].add(a)
    seen = set()
    for k in range(len(clusters)):
        if k in seen:
            continue
        comp = [k]
        seen.add(k)
        for a in comp:
            for b in links[a]:
                if b not in seen:
                    comp.append(b)
                    seen.add(b)
        errors = [F(j, L)-values[a][0] for a in comp for i, j in clusters[a]]
        adjust = sum(errors)/len(errors)
        for a in comp:
            values[a] = shift(values[a], (adjust, 0))

    def high(i, j):
        return (i % L, j % L) in labels

    low = {(i, j): F(j, L) for i, j in product(range(L), repeat=2) if not high(i, j)}

    def value(i, j):
        if high(i, j):
            label, jump = labels[i % L, j % L]
            return values[label][0]+jump[0]+(j//L)
        return low[i % L, j % L]+(j//L)

    for _ in range(12):
        for i, j in low:
            near = [value(i+1, j), value(i-1, j), value(i, j+1), value(i, j-1)]
            v = sum(near)/4
            low[i, j] = F(round(v*10**6), 10**6)

    def mid(a, b):
        if high(*a):
            return value(*a)
        if high(*b):
            return value(*b)
        return (value(*a)+value(*b))/2

    G, R = F(0), F(0)
    for i, j in product(range(L), repeat=2):
        sites = [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]
        flags = [high(*u) for u in sites]
        c = [value(*u) for u in sites]
        m = [mid(sites[q], sites[(q+1) % 4]) for q in range(4)]
        for q, h in enumerate(flags):
            if h:
                assert c[q] == m[q-1] == m[q]
        if flags[0] == flags[2] != flags[1] == flags[3]:
            a, b = [v for h, v in zip(flags, c) if h]
            G += (a-b)**2
            R += 4*(a-b)**2+6*sum((z-(a+b)/2)**2 for h, z in zip(flags, c) if not h)
        else:
            v = c[flags.index(True)] if any(flags) else sum(c)/4
            for k, h in enumerate(flags):
                if h:
                    assert c[k] == v
                else:
                    for z in (m[k-1], m[k]):
                        R += ((v-z)**2+(c[k]-z)**2)/2
    assert G == mat[0][0]
    return G, R+G/6


def main():
    expected = {'A': (F(30518003, 17480504), F(16275587, 14841742)),
                'B': (F(2670337, 2092852), F(79329, 43235)),
                'C': (F(351, 296), F(19, 14))}
    for tag in 'ABC':
        pairs = []
        for i, g in enumerate(images(tag)):
            G, c = bound(g, 1)
            H, d = bound(g, -1)
            assert G == expected[tag][i] and G*H == 1
            for sign, scalar in [(1, G), (-1, H)]:
                M, n, m, _, _ = evaluate(g, sign)
                assert M == [[scalar, 0], [0, scalar]]
                print(tag, i, sign, 'clusters/contacts', n, m, 'G', scalar)
            assert 0 < c < 97 and 0 < d*G*G < 97
            pairs.append((1/(H+d/10000), G+c/10000))
        large, small = pairs if tag == 'A' else pairs[::-1]
        lo, hi = large[0]/small[1], large[1]/small[0]
        bounds = lo*10**3//1, -(-hi*10**3//1)
        assert bounds == {'A': (1583, 1599), 'B': (1428, 1443), 'C': (1141, 1148)}[tag]
        print(tag, 'larger/smaller x 1000 for eta <= 10^-8:', bounds)

    # An anisotropic example, then an isolated high pixel and a winding exception.
    filled = {0, 1, 2, 3, 5, 6, 7, 8, 10, 12, 18, 24}
    g = [[1 if 5*i+j in filled else -1 for j in range(5)] for i in range(5)]
    M = [[3, 1], [1, 2]]
    assert evaluate(g, 1)[0] == [[F(x, 5) for x in row] for row in M]
    assert evaluate(g, -1)[0] == M
    spot = [[1, -1], [-1, -1]]
    assert evaluate(spot, 1)[0] == [[0, 0], [0, 0]]
    try:
        graph(spot, -1)
    except ValueError as exc:
        assert str(exc) == 'edge-connected cluster winds'
    else:
        raise AssertionError("missed winding")
    print("anisotropic, zero-contact and winding checks passed")


if __name__ == '__main__':
    main()
