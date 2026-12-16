"""Check every pixel, every window-offset class, and explicit disjoint conducting routes."""
from collections import Counter
from fractions import Fraction as F
import sys
import numpy as np

from gates import LANES, fields, lane_start, offset, pattern, rotate

if not __debug__:
    raise RuntimeError("assertions required")


def rasters(K):
    P, n = 2*K, 60*K
    fixed, gates = pattern(K)
    cell = np.zeros((P, P), dtype=np.int8)
    for x, y in fixed:
        cell[x, y] = 1
    a = np.tile(cell, (30, 30))
    b = a.copy()
    roles = np.zeros((P, P), dtype=np.int8)
    i, j = np.indices((30, 30))
    for key, (x, y, r, g, p, want, k, carrier) in gates.items():
        ii, jj = rotate(i, j, -r)
        t = (ii % 3, jj % 3, (ii+2*jj) % 5)[g]
        phase = 1-2*((ii, jj, ii+jj)[g] % 2)
        pos = ((P*i+x) % n, (P*j+y) % n)
        if carrier:
            roles[key] = 4 if g == 2 else 1 << ((g+r) % 2)
        for side, grid in enumerate((a, b)):
            phase_here = -phase if side and g == 2 else phase
            grid[pos] = (((t == k) & (phase_here == want)) |
                         ((t == (k+1) % p) & (phase_here == -want))) if carrier else t == k
    return a, b, roles


def verify_windows(K, a, b, roles):
    P, L = 2*K, 60*K
    for f in (a, b):
        assert 2*int(f.sum()) == L**2
        assert np.array_equal(f, f.T[:, (-np.arange(L)) % L])
    # For a missing carrier, the indicated shift matches EVERY site of the other roles.
    for bit, shift in ((1, (15*P, 0)), (2, (0, 15*P)), (4, (0, 0))):
        matches = (a == np.roll(b, shift, axis=(0, 1)))
        all_tiles = matches.reshape(30, P, 30, P).all(axis=(0, 2))
        assert all_tiles[roles != bit].all()
    acc = roles.copy()
    for axis in (0, 1):
        merged = np.zeros_like(acc)
        for j in range(K-22):
            merged |= np.roll(acc, -j, axis=axis)
        acc = merged
    assert (acc != 7).all()
    def six(f):
        out = f.copy()
        for d in (1, 3, 4, K-23, K-22):
            out &= np.roll(f, -d, axis=0)
        return int(out.sum())

    ca, cb = six(a), six(b)
    assert ca-cb == 60
    print("six specified sites all high:", ca, cb)
    print("L, ones per sample, window side, offset classes:", L, int(a.sum()), K-22, P*P)


def walk(route, x, y):
    if not route:
        route.append((x, y))
    a, b = route[-1]
    assert a == x or b == y
    while (a, b) != (x, y):
        a += (x > a)-(x < a)
        b += (y > b)-(y < b)
        route.append((a, b))


def open_half(K, i, j, turn):
    """Centrifugal path in local coordinates to the shared rail."""
    t, signs = fields(*rotate(i, j, -turn), 0)
    y = [lane_start(LANES.index(signs))+2*u for u in t]
    route = []
    for x, z in ((0, 0), (20, 0), (20, y[0]), (23, y[0]), (23, y[1]),
                 (26, y[1]), (26, y[2]), (K, y[2])):
        walk(route, x, z)
    return [(2*K*i+a, 2*K*j+b) for a, b in (rotate(x, y, turn) for x, y in route)]


def open_row(K, j):
    path = []
    for i in range(30):
        for part in (open_half(K, i, j, 0), open_half(K, i+1, j, 2)[::-1]):
            if path:
                walk(path, *part[0])
            path.extend(part[int(bool(path)):])
    return path


def closed_lane(K, i, j, turn, h, route):
    """Choose a low gate in each row of a failed stage. Inactive rows are low too."""
    t, s = fields(*rotate(i, j, -turn), 1)
    g = next(g for g in range(3) if s[g] != LANES[h][g])
    for k in range(5):
        # At k=t the carrier gate fails. Otherwise the mask always fails.
        x = offset(K, g, k == t[g])
        y = lane_start(h)+2*k
        walk(route, route[-1][0], y-1)
        walk(route, x, y-1)
        walk(route, x, y)


def low_column(K, i, turn):
    path = []
    for j in range(30):
        # For the half turned by pi, build locally downwards then reverse.
        route = [(21, -20)]
        for h in range(4):
            closed_lane(K, i, j, turn, h, route)
        walk(route, route[-1][0], 20)
        walk(route, 21, 20)
        if turn:
            route.reverse()
        part = [(2*K*i+a, 2*K*j+b) for a, b in (rotate(x, y, turn) for x, y in route)]
        if path:
            walk(path, *part[0])
        path.extend(part[int(bool(path)):])
    walk(path, path[0][0], path[0][1]+60*K)
    return path


def verify_paths(grid, paths, jump, phase, cap):
    L = len(grid)
    seen = np.zeros_like(grid, dtype=bool)
    sizes = []
    for path in paths:
        x, y = path[0]
        assert path[-1] == (x+jump[0], y+jump[1])
        assert all(abs(p-u)+abs(q-v) == 1 for (p, q), (u, v) in zip(path, path[1:]))
        for p, q in path[:-1]:
            loc = p % L, q % L
            assert not seen[loc] and grid[loc] == phase
            seen[loc] = True
        sizes.append(len(path)-1)
    assert max(sizes) <= cap
    print("phase, period lengths:", phase, Counter(sizes))
    return sizes


def main(K):
    a, b, roles = rasters(K)
    verify_windows(K, a, b, roles)
    high = (open_row(K, j) for j in range(30))
    low = (low_column(K, i, turn) for i in range(30) for turn in (0, 2))
    A = verify_paths(a, high, (60*K, 0), 1, 30*(2*K+100))
    B = verify_paths(b, low, (0, 60*K), 0, 30*(7*K-94))
    assert Counter(A) == Counter({60*K+1156: 20, 60*K+1260: 10})
    assert Counter(B) == Counter({120*K-1150: 50, 120*K-1210: 10})
    u = sum(F(1, n) for n in A)
    v = sum(F(1, n) for n in B)
    print("lower bounds on k_A and eta/k_B:", u, v)
    if K == 38:
        assert (u, v) == (F(2629, 304086), F(2016, 114235))
        assert u*v*10**6 > 152 and u-F(1, 10**6)/v > F(8588, 10**6)


def length_check():
    # D columns lie strictly to the right of all other local gate columns.
    # Thus all path lengths are affine in K for K >= 38.
    def offsets(K):
        return ([len(open_row(K, j))-1-60*K for j in range(30)],
                [len(low_column(K, i, r))-1-120*K for i in range(30) for r in (0, 2)])
    A, B = offsets(38)
    assert (A, B) == offsets(40)
    assert Counter(A) == {1156: 20, 1260: 10}
    assert Counter(B) == {-1150: 50, -1210: 10}


if __name__ == '__main__':
    length_check()
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 38)
