"""A paired continuum obstruction, standard library. Run without -O."""
from array import array
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'contrast-reversal'))
from compact import pair, flux

if not __debug__:
    raise RuntimeError("assertions required")


def params(n):
    d = n*n+1
    s = (d-2*n+3)//4
    assert n % 2 == 0 and n >= 4
    assert s >= 2 and d-2*s-2*n >= 1
    assert Q(1, 4) <= Q(s, d-2*n) < Q(1, 2)
    assert 4*n*n == d*d-(d-2)**2
    return d, s


def render(g, n):
    d, s = params(n)
    b = set(range(s, s+n)) | set(range(d-s-n, d-s))
    tile = {
        1: [bytes(not (i in b and j in b) for j in range(d)) for i in range(d)],
        -1: [bytes(min(i, j, d-1-i, d-1-j) == 0 for j in range(d)) for i in range(d)]
    }
    for t in tile.values():
        assert all(t[i][j] == t[d-1-j][i] for i in range(d) for j in range(d))
    grid = [b''.join(tile[v][i] for v in row) for row in g for i in range(d)]
    N = len(grid)
    assert sum(map(sum, grid))*2 == N*N
    assert all(all(grid[i]) and all(r[i] for r in grid) for i in range(0, N, d))
    assert all(grid[i][j] == grid[(d-1-j) % N][i] for i in range(N) for j in range(N))
    return grid


def components(grid, diag):
    N = len(grid)
    seen = bytearray(N*N)
    todo = array('I')
    sizes = Counter()
    for u in range(N*N):
        if seen[u]:
            continue
        i, j = divmod(u, N)
        color = grid[i][j]
        seen[u] = 1
        todo.append(u)
        count = 0
        xmin = ymin = N
        xmax = ymax = -1
        while todo:
            i, j = divmod(todo.pop(), N)
            count += 1
            if not color:
                xmin, ymin = min(xmin, i), min(ymin, j)
                xmax, ymax = max(xmax, i), max(ymax, j)
            a, b, c, d = (i-1) % N, (i+1) % N, (j-1) % N, (j+1) % N
            near = ((i, c), (i, d), (a, j), (b, j))
            if diag:
                near += ((a, c), (a, d), (b, c), (b, d))
            for x, y in near:
                v = x*N+y
                if not seen[v] and grid[x][y] == color:
                    seen[v] = 1
                    todo.append(v)
        if not color:
            assert xmax-xmin == ymax-ymin and count == (xmax-xmin+1)**2
        sizes[color, count] += 1
    return sizes


def direct_integrals(n):
    """Integrate flat-band pullbacks on a spanning set of affine profiles."""
    d, s = params(n)
    for width, start in [(n, s), (1, 0)]:
        delta = Q(2*width, d)
        bands = [(Q(start, d), Q(start+width, d)),
                 (1-Q(start+width, d), 1-Q(start, d))]
        pts = sorted({Q(0), Q(1), *[x for pair in bands for x in pair]})
        for a, b in [(1, 0), (0, 1), (1, 1), (7, -5)]:
            I = a*a+Q(b*b, 12)
            f = avg = outer = inner = Q()
            for l, r in zip(pts, pts[1:]):
                flat = (l, r) in bands
                h = f+(0 if flat else (r-l)/(1-delta))
                x, y = a+b*(f-Q(1, 2)), a+b*(h-Q(1, 2))
                avg += (r-l)*(x+y)/2
                integ = (r-l)*(x*x+x*y+y*y)/3
                if flat:
                    inner += integ
                else:
                    outer += integ
                f = h
            assert f == 1 and avg == a and outer == (1-delta)*I
            assert inner <= (1 if start else 3)*delta*I


def main():
    f, g = pair('S')
    n = 4
    d, _ = params(n)
    L = len(g)
    expected = Counter({(1, (d*L)**2//2): 1, (0, n*n): 2*L*L,
                        (0, (d-2)**2): L*L//2})
    for i, coarse in enumerate((f, g)):
        grid = render(coarse, n)
        for diag in (False, True):
            assert components(grid, diag) == expected
        print("S", i, "side", d*L, "4/8 connected-component counts", sorted(expected.items()))
    A, B = flux(f, 1), flux(g, -1)
    assert A > Q(28475, 10**6) and B > Q(30497, 10**6) and A*B > Q(868, 10**6)
    for n in (4, 6, 8, 10, 100, 1024):
        direct_integrals(n)
    n = 1024
    d, _ = params(n)
    eta = Q(1, 10**6)
    L0 = A*(1-Q(2*n, d))
    U1 = (eta+Q(6, d-2))/B
    ratio = Q(868, 10**6)*(1-Q(2*n, d))/(eta+Q(6, d-2))
    assert L0/U1 > ratio > 128 and L0-U1 > Q(28, 1000)
    print("n", n, "side", d*L, "window", 3*d+1, "floor ratio*1000", int(ratio*1000),
          "floor gap*10^6", int((L0-U1)*10**6))


if __name__ == '__main__':
    main()
