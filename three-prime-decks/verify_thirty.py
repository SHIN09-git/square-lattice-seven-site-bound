"""Exact 30x30 balanced example, including all-offset DFT and local energy."""
from collections import Counter
from fractions import Fraction
from itertools import product

if not __debug__:
    raise RuntimeError("do not disable assertions")

L = 30
POINTS = tuple(product(range(L), repeat=2))


def bit(x, y, shift):
    t = (x+y) % 5
    a, b = x % 3, (y-x) % 3
    if t == 0:
        return (y % 2) ^ int((a+shift) % 3 == 0)
    if t == 1:
        return ((10, 20, 20)[y % 3] >> (x % 5)) & 1
    if t == 2:
        return ((13, 22, 7)[y % 3] >> (x % 5)) & 1
    k = int(b == 2)
    return ((x+y) % 2) ^ (k if t == 3 else 1-k)


def count(g):
    shifts = ((1, 0), (0, 1), (-1, 0), (0, -1))

    def move(x, e):
        return ((x[0]+e[0]) % L, (x[1]+e[1]) % L)

    nums = [0, 0]
    for x in POINTS:
        for k, e in enumerate(shifts[:2]):
            y = move(x, e)
            bonds = {tuple(sorted((v, move(v, d)))) for v in (x, y) for d in shifts}
            assert len(bonds) == 7
            before = sum(g[u] != g[v] for u, v in bonds)
            g[x], g[y] = g[y], g[x]
            after = sum(g[u] != g[v] for u, v in bonds)
            g[x], g[y] = g[y], g[x]
            nums[k] += int(after < before)
    return tuple(nums)


def reduce(poly):
    c = list(poly)
    for j in range(29, 7, -1):
        if c[j]:
            v = c[j]
            for t, s in ((8, 1), (7, 1), (5, -1), (4, -1), (3, -1),
                         (1, 1), (0, 1)):
                c[j-8+t] -= v*s
    assert not any(c[8:])
    return tuple(c[:8])


def spectrum(f, g):
    # Each nonzero pair must differ by an exact third root of unity.
    sign = {}
    for a, b in POINTS:
        p, q = [0]*L, [0]*L
        for x, y in POINTS:
            e = (x*a+y*b) % L
            p[e] += f[x, y]
            q[e] += g[x, y]
        z = reduce(q)
        if not any(z):
            assert not any(reduce(p))
            continue
        candidates = [i for i in range(3)
                      if reduce(p[-10*i:]+p[:-10*i]) == z]
        assert len(candidates) == 1
        sign[a, b] = candidates[0]
    assert Counter(sign.values()) == {0: 82, 1: 5, 2: 5}
    print("phase counts mod 3", sorted(Counter(sign.values()).items()))
    paths = [{(0, 0, 0)}]
    for _ in range(3):
        paths.append({((a+x) % L, (b+y) % L, (i+j) % 3)
                      for a, b, i in paths[-1] for (x, y), j in sign.items()})
    bad = [sum((-x % L, -y % L, (k-i) % 3) in paths[n-n//2]
               for x, y, i in paths[n//2] for k in (1, 2)) for n in range(1, 7)]
    print("incompatible half-sum states", bad)
    assert bad[:5] == [0]*5 and bad[-1] == 1440


def counts(g, pattern):
    return sum(all(g[(x+i) % L, (y+j) % L] for i, j in pattern) for x, y in POINTS)


def main():
    f, g = [{(x, y): bit(x, y, s) for x, y in POINTS} for s in (0, 1)]
    assert sum(f.values()) == sum(g.values()) == 450
    c, d = count(f), count(g)
    print("horizontal, vertical", c, d)
    assert c == (223, 205) and d == (271, 253)
    print("error floor", Fraction(sum(d)-sum(c), 4*L*L))
    spectrum(f, g)
    pat = [(0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (1, -1)]
    a, b = counts(f, pat), counts(g, pat)
    assert (a, b) == (6, 5)
    print("six sites, all B", a, b)


if __name__ == "__main__":
    main()
