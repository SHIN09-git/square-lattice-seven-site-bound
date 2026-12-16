"""Three C4 pairs and exact all-distance correlation tests (standard library)."""
from collections import Counter
from functools import lru_cache
from itertools import product

if not __debug__:
    raise RuntimeError("assertions required")

REP = ((0, 0, 1), (0, 1, 1), (0, 1, 2), (1, 1, 1))
TABLES = {
    'A': (('D', (-1, -1, 1, 2, 1)), ('D', (-1, 1, 1, -1, -2)),
          ('X', (-1, 2, 1)), ('Y', (1, -2, -1))),
    'B': (('Y', (-1, -2, 1)), ('X', (2, 1, -1)),
          ('D', (1, 2, -1, -1, 1)), ('D', (1, -1, -1, -2, 1))),
}


def sign(j):
    return 1-2*(j % 2)


def eighteen(side):
    def spin(x, y):
        if x % 3 == y % 3 == 0:
            return sign(x+y+side)
        while (x % 3, y % 3) not in ((0, 1), (1, 1)):
            x, y = -y, x
        h = -x if x % 3 == 0 else -y
        v = h//3 % 3
        if v == 0:
            return 1 if x % 3 == 0 else -1
        return sign(h)*(1 if v == 1 else -1)
    return [[spin(x, y) for y in range(18)] for x in range(18)]


def exchange(grid):
    L = len(grid)
    assert sum(map(sum, grid)) == 0
    assert all(grid[x][y] == grid[-y][x] for x, y in product(range(L), repeat=2))
    assert all(z in (-1, 1) for row in grid for z in row)
    d = [[(z != grid[x-1][y])+(z != grid[(x+1) % L][y])+
          (z != row[y-1])+(z != row[(y+1) % L])
          for y, z in enumerate(row)] for x, row in enumerate(grid)]
    a = sum(z != grid[x-1][y] and d[x][y]+d[x-1][y] >= 6
            for x, row in enumerate(grid) for y, z in enumerate(row))
    b = sum(z != row[y-1] and d[x][y]+d[x][y-1] >= 6
            for x, row in enumerate(grid) for y, z in enumerate(row))
    assert a == b
    return a+b


def sixty(tag, side):
    def spin(x, y):
        t = (x+2*y) % 5
        if not t:
            return sign(x+y)
        while (x % 2, y % 2, t) not in REP:
            x, y, t = -y, x, 2*t % 5
        row = REP.index((x % 2, y % 2, t))
        label, data = TABLES[tag][row]
        if label == 'D':
            z = data[(2*x+y) % 5]
            carrier = sign(x//2+y//2+side)
        else:
            j = x if label == 'X' else y
            z = data[j % 3]
            carrier = sign(j//2)
        return z//2 if abs(z) == 2 else z*carrier
    return [[spin(x, y) for y in range(60)] for x in range(60)]


def images(tag):
    return [eighteen(c) if tag == 'C' else sixty(tag, c) for c in (0, 1)]


def divmod_monic(a, b):
    assert b[-1] == 1
    out = [0]*max(0, len(a)-len(b)+1)
    a = list(a)
    for j in reversed(range(len(out))):
        out[j] = a[j+len(b)-1]
        for i, v in enumerate(b):
            a[i+j] -= out[j]*v
    assert not any(a[len(b)-1:])
    return tuple(out), tuple(a[:len(b)-1])


@lru_cache(None)
def phi(n):
    c = [-1]+[0]*(n-1)+[1]
    for j in range(1, n):
        if n % j == 0:
            c, rem = divmod_monic(c, phi(j))
            assert not any(rem)
    return c


def spectral(f, g, p, L, r):
    poly = phi(L)
    step = L//p

    def coeff(freq, data):
        raw = [0]*L
        if r == 2:
            a, b = freq
            for x, y in data:
                raw[(a*x+b*y) % L] += 1
        else:
            for x in data:
                raw[sum(u*v for u, v in zip(freq, x)) % L] += 1
        return raw

    def reduced(c):
        return divmod_monic(c, poly)[1]
    out = []
    for freq in product(range(L), repeat=r):
        u = coeff(freq, f)
        v = reduced(coeff(freq, g))
        if not any(v):
            assert not any(reduced(u))
            continue
        hits = [i for i in range(p) if reduced(u[step*i:]+u[:step*i]) == v]
        assert len(hits) == 1
        out.append((freq, hits[0]))
    return out


def shortest(phases, p, L, r, limit):
    paths = [{((0,)*r, 0)}]
    for _ in range((limit+1)//2):
        paths.append({(tuple((x+y) % L for x, y in zip(a, b)), (i+j) % p)
                      for a, i in paths[-1] for b, j in phases})
    for k in range(1, limit+1):
        for tag, i in paths[k//2]:
            other = tuple((-x) % L for x in tag)
            if any((other, (s-i) % p) in paths[k-k//2] for s in range(1, p)):
                return k
    return None


def patterns(g, offsets):
    L = len(g)
    return Counter(tuple(g[(x+i) % L][(y+j) % L] for i, j in offsets)
                   for x, y in product(range(L), repeat=2))


if __name__ == "__main__":
    neighbours = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (1, 1), (1, -1)]
    for tag in ('A', 'B', 'C'):
        f, g = pair = images(tag)
        L = len(f)
        nums = [exchange(z) for z in pair]
        assert nums == {'A': [584, 584], 'B': [508, 524], 'C': [132, 120]}[tag]
        sets = [{(x, y) for x in range(L) for y in range(L) if z[x][y] == 1} for z in pair]
        phases = spectral(*sets, 2, L, 2)
        first = shortest(phases, 2, L, 2, 6)
        sign_counts = Counter(v for _, v in phases)
        assert (sign_counts[0], sign_counts[1]) == {'A': (244, 80), 'B': (252, 80), 'C': (81, 9)}[tag]
        print(tag, L, "downhill", nums, "phase counts", Counter(v for _, v in phases),
              "first separation", first)
        assert first == (5 if tag == 'C' else 6)
        if tag == 'A':
            for t in (neighbours, [(y, x) for x, y in neighbours], list(product(range(3), repeat=2))):
                assert patterns(f, t) == patterns(g, t)
            t = list(product(range(4), repeat=2))
            unmatched = sum((patterns(f, t)-patterns(g, t)).values())
            print("all 8-neighbour and 3x3 counts match; 4x4 unmatched starts", unmatched)
            assert unmatched == 712
