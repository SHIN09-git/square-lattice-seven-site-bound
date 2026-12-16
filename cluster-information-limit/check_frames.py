"""Numerical assertions use exact integers or rational bounds, not PDE grids."""
from collections import Counter, deque
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

if not __debug__:
    raise RuntimeError("assertions required")

root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / 'contrast-reversal'))
from compact import pair, exchange, flux, patterns

A = F(28475, 10**6)
B = F(30497, 10**6)


def sizes(t):
    assert t >= 5 and t % 2 == 1
    n, a, c = t*t + 1, 2*t, t*t - 1
    assert a*a + c*c == n*n
    assert not any(v % 2 for v in (n, a, c))
    assert a < c == n - 2 and 4*t < n
    return n, a, c


def flood_test(coarse, t):
    n, a, c = sizes(t)
    L = n * 60
    # 0 high, 1 low, 2 visited; row i, column j.
    grid = bytearray(L * L)
    for i, j in product(range(60), repeat=2):
        w = a if coarse[i][j] == 1 else c
        y, x = i*n + (n-w)//2, j*n + (n-w)//2
        for r in range(y, y + w):
            start = r * L + x
            grid[start:start+w] = bytes([1]) * w
    assert sum(grid) * 2 == L * L
    assert not any(grid[:L]) and not any(grid[::L])
    counts = Counter()
    for seed in range(L*L):
        v = grid[seed]
        if v == 2:
            continue
        stack = deque([seed])
        grid[seed] = 2
        size = 0
        while stack:
            p = stack.popleft()
            size += 1
            i, j = divmod(p, L)
            for q in (((i-1) % L)*L+j, ((i+1) % L)*L+j,
                      i*L+(j-1) % L, i*L+(j+1) % L):
                if grid[q] == v:
                    grid[q] = 2
                    stack.append(q)
        counts[v, size] += 1
    assert counts == Counter({(0, L*L//2): 1, (1, a*a): 1800, (1, c*c): 1800})
    print(f"{L} x {L} full flood:", sorted(counts.items()))


def main():
    u, v = pair('S')
    assert exchange(u) == exchange(v) == 388
    offsets = list(product(range(4), repeat=2))
    assert patterns(u, offsets) == patterns(v, offsets)
    assert flux(u, 1) > A and flux(v, -1) > B
    print('S: flux bounds, C4, balance and full oriented 4x4 windows passed')
    for t, ratio, gap in [(201, '2.13', '0.01475'), (1001, '51.12', '0.02788'),
                          (200001, '868.054', '0.02844')]:
        n, a, c = sizes(t)
        lo = A / (1 + F(1024,n))
        hi = (F(1,10**6) + F(16,n)) / B
        assert lo / hi > F(ratio) and lo - hi > F(gap)
        print(f"t={t} N={n} side={60*n}: ratio>{ratio} gap>{gap}")
    for f in (u, v):
        flood_test(f, 5)


if __name__ == '__main__':
    main()
