"""Independent exact checks on the 60 x 60 pair. Standard library only."""
from collections import Counter
from fractions import Fraction
from itertools import product

if not __debug__:
    raise RuntimeError("assertions must be enabled")

L = 60
POINTS = tuple(product(range(L), repeat=2))
# Class 1/2/3 = X/Y/XY. Columns: class, A, B.
TABLE = (
    (1, (1, 0, -1), (0, 1, 0)),
    (2, (0, 0, 1, 0, -1), (1, -1, 0, 1, 0)),
    (3, (1, -1, 0), (0, 0, -1)),
    (2, (1, 0, -1, 1, -1), (0, -1, 0, 0, 0)),
)


def coordinates(x, y):
    return x % 4, y % 4, (x+y) % 3, (4*x+2*y) % 5, (2*x+y) % 3


def spin(x, y, reflected):
    a, b, p, q, r = coordinates(x, y)
    t, wave, filler = TABLE[a % 2 + 2*(b % 2)]
    index = (None, p, q, r)[t]
    exponent = (a//2)*(t & 1) + (b//2)*(t >> 1) + int(t == 1 and reflected)
    v = (-1)**exponent * wave[index] + filler[index]
    assert abs(v) == 1
    return v


def compressed():
    freq = Counter(coordinates(x, y) for x, y in POINTS)
    assert len(freq) == 16*3*5*3 and set(freq.values()) == {5}
    for group, f, b in TABLE:
        assert sum(f) == 0 and len(f) == len(b) == (0, 3, 5, 3)[group]
        assert all(abs(v) + abs(w) == 1 for v, w in zip(f, b))
    # (A1,A2,A3,B1,B2,B3) multiplicities in one expanded, shifted product.
    # Any term not forced to vanish must have even A1 multiplicity.
    n = useful = 0
    for counts in product(range(6), repeat=6):
        if sum(counts) > 5:
            continue
        n += 1
        x, y, z = counts[:3]
        if not x % 2 or (x+z) % 2 or (y+z) % 2:
            continue
        useful += 1
        assert any(counts[i] == 1 and counts[i+3] == 0 for i in range(3))
    assert n == 462
    print("CRT cells", len(freq), "multiplicity", 5, "term types", n, "critical", useful)


def energy_counts(g):
    adj = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def e(a, b):
        return tuple(sorted((a, b)))

    def nbr(v, d):
        return (v[0]+d[0]) % L, (v[1]+d[1]) % L

    out = [0, 0]
    for u in POINTS:
        for o, shift in enumerate(adj[:2]):
            v = nbr(u, shift)
            incident = {e(a, nbr(a, d)) for a in (u, v) for d in adj}
            assert len(incident) == 7
            before = sum(g[i] != g[j] for i, j in incident)
            g[u], g[v] = g[v], g[u]
            after = sum(g[i] != g[j] for i, j in incident)
            g[u], g[v] = g[v], g[u]
            out[o] += (after < before)
    return tuple(out)


def all_b(g, sites):
    return sum(all(g[(x+i) % L, (y+j) % L] < 0 for i, j in sites) for x, y in POINTS)


def terms(g):
    # Exact unnormalized DFT in Z[z]/Phi_60. Coefficients of z^k in Phi_60.
    phi = {16: 1, 14: 1, 10: -1, 8: -1, 6: -1, 2: 1, 0: 1}
    occupied = [u for u in POINTS if g[u] < 0]
    out = {}
    for a, b in POINTS:
        p = [0]*60
        for x, y in occupied:
            p[(a*x+b*y) % 60] += 1
        for k in range(59, 15, -1):
            if p[k]:
                c = p[k]
                for j, d in phi.items():
                    p[k-16+j] -= c*d
        if any(p):
            out[a, b] = tuple(p[:16])
    return out


def spectral(f, g):
    a, b = terms(f), terms(g)
    assert a.keys() == b.keys()
    plus, minus = set(), set()
    for t in a:
        if a[t] == b[t]:
            plus.add(t)
        else:
            assert a[t] == tuple(-v for v in b[t])
            minus.add(t)
    assert (len(plus), len(minus)) == (59, 8)
    print("Fourier signs", len(plus), len(minus))
    graph = {}
    for x, y in a:
        left, right = (4, x % 4, y % 4), (15, x % 15, y % 15)
        graph.setdefault(left, set()).add(right)
        graph.setdefault(right, set()).add(left)
    frontier = [(4, 0, 0)]
    found = set(frontier)
    while frontier:
        for v in graph[frontier.pop()] - found:
            found.add(v)
            frontier.append(v)
    assert found == set(graph) and len(found) == 25
    # Every length k zero-sum relation splits into lengths floor(k/2), ceil(k/2).
    # Keep the parity of the number of negative ratios as a third coordinate.
    signs = [(x, y, int((x, y) in minus)) for x, y in a]
    paths = [{(0, 0, 0)}]
    for _ in range(3):
        paths.append({((x+u) % L, (y+v) % L, s ^ t)
                      for x, y, s in paths[-1] for u, v, t in signs})
    bad = [sum((-x % L, -y % L, 1-s) in paths[k-k//2]
               for x, y, s in paths[k//2]) for k in range(1, 7)]
    assert bad[:5] == [0]*5 and bad[5] == 640
    print("incompatible half-sums at lengths one to six", bad)


def main():
    compressed()
    f, g = [{p: spin(*p, rev) for p in POINTS} for rev in (False, True)]
    assert sum(f.values()) == sum(g.values()) == 0
    fk, gk = energy_counts(f), energy_counts(g)
    assert fk == (900, 870) and gk == (830, 790)
    print("horizontal, vertical", fk, gk)
    err = Fraction(sum(fk)-sum(gk), 4*L*L)
    assert err == Fraction(1, 96)
    print("error floor", err)
    six = [(0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0)]
    assert (all_b(f, six), all_b(g, six)) == (5, 10)
    print("six sites, all B", all_b(f, six), all_b(g, six))
    spectral(f, g)


if __name__ == "__main__":
    main()
