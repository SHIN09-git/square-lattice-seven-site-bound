"""No solver, no third-party packages. Recompute the integer certificates."""
import json
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

if not __debug__:
    raise RuntimeError("assertions must be enabled")

BASE = Path(__file__).resolve().parent
S = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))
ST = (S, tuple((v, u) for u, v in S))
TILE = tuple(int(u, 16) for u in "9B985172898A6340")


def downhill(bits):
    x, y, *side = bits
    return int(x != y and sum(b != x for b in side[:3]) + sum(b != y for b in side[3:]) >= 4)


def local(w, x, y, o):
    return downhill([(w >> ((x+u) % 4 + 4*((y+v) % 4))) & 1 for u, v in ST[o]])


def four(w):
    return sum(local(w, x, y, o) for x, y, o in
               [(1, 1, 0), (1, 2, 0), (1, 1, 1), (2, 1, 1)])


def torus32(w):
    return sum(local(w, x, y, o) for x, y, o in product(range(4), range(4), range(2)))


def d4(w):
    for r, a, b in product(range(2), range(2), range(2)):
        v = 0
        for i in range(16):
            x, y = i % 4, i // 4
            if r:
                x, y = y, x
            j = (3-x if a else x) + 4*(3-y if b else y)
            v |= ((w >> i) & 1) << j
        yield v


def orbit(tile):
    for r in d4(tile):
        for dx, dy in product(range(4), repeat=2):
            v = sum(((r >> i) & 1) << (((i % 4 + dx) % 4) + 4*((i // 4 + dy) % 4)) for i in range(16))
            yield v
            yield v ^ 65535


def cut(w, off):
    v = sum(((w >> (4*i+off)) & 7) << (3*i) for i in range(4))
    return min(v, v ^ 4095)


def table(w, masks):
    return sum(p * (-1)**((w & m).bit_count()) for m, p in masks.items())


def drift(w, phi):
    return phi.get(cut(w, 0), 0) - phi.get(cut(w, 1), 0)


def upper():
    du = json.loads((BASE/"dual.json").read_text())
    den = du["den"]
    masks, up, dn = [dict((int(k), v) for k, v in du[label].items())
                     for label in ("M", "T+", "T-")]
    assert den > 0 and type(den) is int
    assert all(type(v) is int for co in (masks, up, dn) for v in co.values())
    assert all(0 <= m < 65536 and m.bit_count() in (0, 2, 4) for m in masks)
    assert all(0 <= j < 2048 for co in (up, dn) for j in co)
    seen, pos, neg = set(), set(), set()
    min_gap = None
    for w in range(65536):
        if w in seen:
            continue
        orbit8 = list(d4(w))
        images = set(orbit8) | {v ^ 65535 for v in orbit8}
        seen.update(images)
        cost = four(w)
        assert all(four(v) == cost for v in images)
        base = sum(table(v, masks) for v in orbit8)
        d1 = base + sum(drift(v, up) for v in orbit8) - den*(8*cost-4)
        d2 = den*(8*cost+4) - base + sum(drift(v, dn) for v in orbit8)
        for gap, opt in ((d1, pos), (d2, neg)):
            if not gap:
                opt.update(images)
            else:
                assert 16*gap >= den
                min_gap = min(gap, min_gap) if min_gap is not None else gap
    assert len(seen) == 65536
    print("all patches:", len(seen), "minimum positive margin:", Fraction(min_gap, den))
    return pos, neg


def parse(s):
    return int(s.replace("/", "")[::-1], 2)


A = list(map(parse, ["0101/1111/1010/0000", "1110/1101/0100/1000",
                     "0111/1101/0010/1000", "0011/1100/0011/1100"]))
B = list(map(parse, ["1111/1111/0000/0000", "0101/1101/1010/1000"]))


def face(pos, neg):
    for seeds, images in ((A, pos), (B, neg)):
        orbits = [set(orbit(w)) for w in seeds]
        assert set().union(*orbits) == images
        assert len(images) == sum(map(len, orbits))
        for mask in (0xfff, 0x7777):
            assert len({m & mask for m in images}) == len(images)
    print("tight patch counts:", len(pos), len(neg))
    for u, v in product(A, B):
        def sums(w):
            return [sum((-1)**((m & z).bit_count()) for z in orbit(w)) for m in (3, 15, 51, 90)]
        assert max(abs(x-y) for x, y in zip(sums(u), sums(v))) >= 256
    # Local-only lower bound: mixtures of tiles, exactly equal <=5 moments.
    assert [torus32(w) for w in A+B] == [8, 8, 14, 24, 0, 6]
    diff = Counter()
    for w, mass in zip(A+B, (2, 4, 8, 3, -1, -16)):
        for v in orbit(w):
            diff[v] += mass
    for m in range(65536):
        if m.bit_count() <= 5:
            assert sum(c*(-1)**((v & m).bit_count()) for v, c in diff.items()) == 0
    assert sum(c*torus32(v) for v, c in diff.items()) == 8*256*17


def bit(q, token):
    return ((q >> (token//2)) ^ token) & 1


@lru_cache(maxsize=None)
def signed_edge(tokens):
    return sum((-1)**q.bit_count()*downhill([bit(q, t) for t in tokens]) for q in range(64))


def rectangle(a, b):
    def spin(x, y):
        return TILE[x % 4 + 4*(y % 4)] if 0 <= x < 4*a and 0 <= y < 4*b else 6
    return sum(signed_edge(tuple(spin(x+u, y+v) for u, v in st))
               for x, y, st in product(range(-2, 4*a+1), range(-2, 4*b+1), ST))


def formula(a, b):
    return 216*a*b - 128*(a+b) + 70


def image(n, r, minus):
    h = n//2
    a, b = (n-10*r)//32, (n-6*r)//16
    assert n % 2 == 0 and min(a, b) > 0 and r >= 3
    grid = [[y//h for x in range(n)] for y in range(n)]
    for alpha, beta, i, j in product(range(2), range(2), range(4), range(2)):
        low = i + 4*alpha + 8*beta + 16*j
        q = low + 32*((minus+low.bit_count()) % 2)
        x0, y0 = h*alpha+r+i*(4*a+r), h*beta+r+j*(4*b+r)
        assert x0+4*a+r <= h*(alpha+1) and y0+4*b+r <= h*(beta+1)
        for u, v in product(range(4*a), range(4*b)):
            grid[y0+v][x0+u] = bit(q, TILE[u % 4 + 4*(v % 4)])
    assert 2*sum(map(sum, grid)) == n*n
    return grid


def autocorr(g):
    n = len(g)
    rows = [sum(v << i for i, v in enumerate(row)) for row in g]
    for dx in range(n):
        shifted = [(w >> dx) | (w << (n-dx)) for w in rows]
        for dy in range(n):
            yield sum((v & shifted[(j+dy) % n]).bit_count() for j, v in enumerate(rows))


def counts(g):
    n = len(g)
    hist = [0]*65536
    for x, y in product(range(n), repeat=2):
        w = sum(g[(y+i//4) % n][(x+i%4) % n] << i for i in range(16))
        hist[w] += 1
    down = sum(four(w)*c for w, c in enumerate(hist) if c)//2
    for k in range(16):
        for w in range(65536):
            if not (w >> k) & 1:
                hist[w] += hist[w | (1 << k)]
    return down, [c for w, c in enumerate(hist) if w.bit_count() <= 5]


def lower():
    coeff = sum(signed_edge(tuple(TILE[(x+u) % 4 + 4*((y+v) % 4)] for u, v in st))
                for x, y, st in product(range(4), range(4), ST))
    assert coeff == 216
    for a, b in product(range(1, 5), repeat=2):
        assert rectangle(a, b) == formula(a, b)
    for n in (64, 96, 130):
        x, y = image(n, 3, 0), image(n, 3, 1)
        assert list(autocorr(x)) == list(autocorr(y))
        p, m = counts(x)
        q, k = counts(y)
        assert m == k and p-q == formula((n-30)//32, (n-18)//16)
        print("L =", n, "all distances and local <=5 matched, counts:", p, q)


if __name__ == "__main__":
    face(*upper())
    lower()
