"""Full cells, exact limiting controls and finite sample enclosure checks."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

from bridge import certificate, bin16, factors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'contrast-reversal'))
from compact import pair
from samples import images


def small():
    checker = [[1, -1], [-1, 1]]
    along = [[1, 1], [-1, -1]]
    across = [[1, -1], [1, -1]]
    for x in [F(1, 1000), F(1, 3), F(1, 2), F(999, 1000)]:
        a = x*x
        res = {}
        for data in product((-1, 1), repeat=4):
            g = [list(data[:2]), list(data[2:])]
            lo, hi, l, h = certificate(g, x)
            _, lb, ub = bin16(lo, hi, x)
            assert lb <= l <= h <= ub
            res[data] = (l, h)
            if g == checker:
                w = factors(x)[3]
                assert lo <= 2*a/(1+a)+w <= hi and l <= x <= h
            if g == along:
                assert l <= (1+a)/2 <= h
            if g == across:
                assert l <= 2*a/(1+a) <= h
            if len(set(data)) == 1:
                assert l <= (1 if data[0] == 1 else a) <= h
        # All 2x2 patterns are reflection symmetric by periodicity.
        for (p, q, r, s), (l, h) in res.items():
            u, v = res[-p, -r, -q, -s]
            assert l*u <= a <= h*v
    assert F(16, 15)**217 <= 1250000 < F(16, 15)**218
    assert F(11, 6)*F(16, 15)*F(51, 50) < 2
    print("2x2 cells: 64 exact graph/continuum brackets and reflection-duality checks")


def run(tag, x):
    grids = images(tag) if tag == 'A' else pair(tag)
    C, D = factors(x)[:2]
    res = [certificate(g, x) for g in grids]
    bins = [bin16(lo, hi, x) for lo, hi, _, _ in res]
    for i, ((lo, hi, l, h), (j, lb, ub)) in enumerate(zip(res, bins)):
        assert F(1) <= hi/lo <= F(1)+F(1, 10**8)
        assert lb <= l <= h <= ub
        print(tag, i, "x", x, "byte", j, "g *1e10", int(lo*10**10),
              int(hi*10**10)+1, "k *1e9", int(l*10**9), int(h*10**9)+1)
    a, b = res
    byte_ratio = bins[0][1]/bins[1][2]
    single_ratio = a[0]/(C*D*b[1])
    trial_ratio = a[2]/b[3]
    print(tag, "k0/k1 lower bounds (byte, graph, fields) *1e3 floors",
          [int(q*1000) for q in (byte_ratio, single_ratio, trial_ratio)])
    return res, [v[0] for v in bins], (byte_ratio, single_ratio, trial_ratio)


def main():
    small()
    (_, _), z, (p, q, r) = run('S', F(1, 1000))
    assert z == [156, 49] and p > 500 and q > 538 and r > 857
    (_, _), z, (p, q, r) = run('A', F(1, 1000))
    assert z == [109, 102] and p < 1 and q < 1 and r > F(1157, 1000)
    (u, v), z, (_, _, r) = run('Q', F(7, 25))
    assert z == [17, 17] and u[1] < v[0] and r < 1 and v[2] < u[3]
    # Actual continuum sign is imported from the previous all-contrast proof,
    # NOT inferred here from those two overlapping trial intervals.
    assert F(7, 25)**2 < F(83254990, 10**9)


if __name__ == '__main__':
    main()
