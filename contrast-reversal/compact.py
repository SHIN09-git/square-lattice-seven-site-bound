"""Three compact pairs: exact windows and Fourier supports, plus admissible continuum fluxes."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'five-deck-conductivity'), str(ROOT/'corner-network')]
from samples import REP, sign, spectral, shortest, patterns, exchange
from contacts import solve

if not __debug__:
    raise RuntimeError("assertions required")

RULES = {
    'P': (1, (('X', (1, -2, -1)), ('Y', (2, 1, -1)),
              ('D', (1, -1, 1, -1, -2)), ('D', (-1, 2, -2, 2, 1)))),
    'Q': (1, (('X', (-1, -2, 1)), ('X', (-1, 2, 1)),
              ('D', (-2, -1, 1, 1, -1)), ('D', (-1, -1, 1, 1, 2)))),
    'S': (-1, (('Y', (-1, 2, 1)), ('Y', (1, -1, -2)),
               ('D', (-1, 1, -1, 2, 1)), ('D', (1, 2, -2, -2, -1)))),
}


def pair(tag):
    base, rules = RULES[tag]

    def spin(x, y, side):
        t = (x+2*y) % 5
        if not t:
            return base*sign(x+y)
        while (x % 2, y % 2, t) not in REP:
            x, y, t = -y, x, 2*t % 5
        lab, data = rules[REP.index((x % 2, y % 2, t))]
        if lab == 'D':
            z, p = data[(2*x+y) % 5], sign(x//2+y//2+side)
        else:
            i = x if lab == 'X' else y
            z, p = data[i % 3], sign(i//2)
        return z//2 if abs(z) == 2 else z*p

    return [[[spin(x, y, side) for y in range(60)] for x in range(60)] for side in (0, 1)]


def flux(g, s):
    """A graph optimizer proposes the current; the independent checks below suffice."""
    L = len(g)
    ids, edges, locations = {}, [], []
    for i, j in product(range(L), repeat=2):
        if g[i][j] != s:
            continue
        for p, q in [(i+1, j), (i, j+1)]:
            if g[p % L][q % L] != s:
                continue
            a = ids.setdefault((i, j), len(ids))
            b = ids.setdefault((p % L, q % L), len(ids))
            edges.append((a, b, (-(q//L), -(p//L))))
            locations.append((i, j, p, q))
    _, vals = solve(len(ids), edges)
    J = defaultdict(F)
    for (a, b, w), (i, j, p, q) in zip(edges, locations):
        J[i, j, int(p != i)] = vals[b][0]-vals[a][0]-w[0]
    E, total = F(0), F(0)
    for i, j in product(range(L), repeat=2):
        a, b = J[i, (j-1) % L, 0], J[i, j, 0]
        c, d = J[(i-1) % L, j, 1], J[i, j, 1]
        assert b-a+d-c == 0
        if g[i][j] != s:
            assert a == b == c == d == 0
        total += b
        E += (a*a+a*b+b*b+c*c+c*d+d*d)/3
    assert E > 0 and total != 0
    return (total/L)**2/E


def main():
    expected = {'P': (252, 864, 180, 21150, 11390, 240),
                'Q': (176, 576, 500, 15590, 38519, 600),
                'S': (244, 388, 1044, 28475, 30497, 868)}
    for tag in RULES:
        f, g = pair(tag)
        n, downhill, mismatch, h, j, p = expected[tag]
        assert exchange(f) == exchange(g) == downhill  # also C4, balance, binary
        sets = [{(x, y) for x, y in product(range(60), repeat=2) if grid[x][y] == 1}
                for grid in (f, g)]
        phases = spectral(*sets, 2, 60, 2)
        assert Counter(v for _, v in phases) == {0: n, 1: 80}
        assert shortest(phases, 2, 60, 2, 6) == 6
        for size, diff in ((4, 0), (5, mismatch)):
            offsets = list(product(range(size), repeat=2))
            a, b = patterns(f, offsets), patterns(g, offsets)
            assert sum((a-b).values()) == sum((b-a).values()) == diff
        A, B = flux(f, 1), flux(g, -1)
        assert all(isinstance(q, F) for q in (A, B))
        assert [v*10**6//1 for v in (A, B, A*B)] == [h, j, p]
        assert A*B*10**6 > p and A-F(1, 99**2)/B > F(1, 1000)
        if tag == 'S':
            assert A-F(1, 10**6)/B > F(284, 10000)
        print(tag, 'windows 4/5 unmatched', 0, mismatch, 'first deck difference 6',
              'flux bounds x 10^6 (floor)', h, j, p)


if __name__ == '__main__':
    main()
