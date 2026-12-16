"""Data behind the two-page S/Q diagram. First page uses only the standard library."""
from collections import deque
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'contrast-reversal'), str(ROOT/'all-contrast-deck')]
from compact import pair, patterns, flux

if not __debug__:
    raise RuntimeError("assertions required")


def horizontal(f, sign):
    """A simple non-self-intersecting route with matched endpoints across one periodic seam."""
    L = len(f)
    best = None
    for y in range(L):
        if f[y][0] != sign or f[y][-1] != sign:
            continue
        q = deque([(y, 0)])
        prev = {(y, 0): None}
        while q:
            r, c = q.popleft()
            if (r, c) == (y, L-1):
                p = []
                k = r, c
                while k:
                    p.append(k)
                    k = prev[k]
                if best is None or len(p) < len(best):
                    best = p[::-1]
                break
            for a, b in ((r, c+1), (r+1, c), (r-1, c), (r, c-1)):
                if 0 <= a < L and 0 <= b < L and (a, b) not in prev and f[a][b] == sign:
                    prev[a, b] = r, c
                    q.append((a, b))
    assert best and len(set(best)) == len(best)
    assert best[0][0] == best[-1][0]
    assert all(abs(i-k)+abs(j-l) == 1 for (i, j), (k, l) in zip(best, best[1:]))
    return best


def views():
    a, b = pair('S')

    def move(f):
        return [[f[(i+21) % 60][(j+51) % 60] for j in range(60)] for i in range(60)]

    a, b = move(a), move(b)
    p = horizontal(a, 1)
    q = [(j, i) for i, j in horizontal(list(zip(*b)), -1)]
    assert (len(p), len(q)) == (110, 100)
    assert all(a[i][j] == 1 for i, j in p) and all(b[i][j] == -1 for i, j in q)
    u, v = flux(a, 1), flux(b, -1)
    assert u > F(28475, 10**6) and F(1, 10**6)/v < F(3279, 10**8)
    assert 10**6*u*v > 868
    examples = []
    for m, expected in ((4, 2186), (5, 3450)):
        offsets = list(product(range(m), repeat=2))
        x, y = [patterns(f, offsets) for f in [a, b]]
        assert len(x) == len(y) == expected
        if m == 4:
            assert x == y
            z = max(x, key=lambda t: (x[t], t))
            assert x[z] == y[z] == 4
        else:
            assert sum((x-y).values()) == 1044
            z = max((t for t in x if not y[t]), key=lambda t: (x[t], t))
            assert x[z] == 1 and y[z] == 0
        examples.append([z[k:k+m] for k in range(0, m*m, m)])
    print("S: stitched path lengths 110 / 100; 4x4 kinds 2186; 5x5 per-side unmatched 1044")
    return (a, b), (p, q), examples


def energies():
    import numpy as np
    from threadpoolctl import threadpool_limits
    from nodes import energy_oracle, exponent

    with threadpool_limits(limits=1):
        for H, beta in [(3, 409666), (4, 311917)]:
            b = F(H-1, H+1)
            with exponent(F(beta, 10**6)):
                upper = energy_oracle(b, 6, 12, 1e-9)
                z = []
                for spin in pair('Q'):
                    grid = (np.asarray(spin, dtype=np.int64)+1)//2
                    u, v = upper(grid), upper(1-grid)
                    assert 1 <= u*v
                    z.append((1/(H*v), u/H))
                (a, h), (c, d) = z
                target = {3: ((3220700, 3220701), (3220756, 3220757), (-5607, -5604)),
                          4: ((2346683, 2346684), (2346443, 2346444), (24015, 24018))}[H]
                for (lo, hi), k, (l, r) in zip(z+[(a-d, h-c)], (7, 7, 9), target):
                    assert l <= lo*10**k <= hi*10**k <= r
                print('Q', H*H, 'phase ratio', target, '(powers 7, 7, 9)')
    assert F(12010, 1000) < F(10**9, 83259781) < F(10**9, 83254990) < F(12012, 1000)


if __name__ == '__main__':
    views()
    if '--windows-only' not in sys.argv:
        energies()
