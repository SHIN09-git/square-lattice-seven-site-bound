"""Boundary checks for the proper-period cases, Python 3.10+."""
from itertools import product
from math import gcd
from random import Random


def need(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def lift(a, g, m):
    # x = a mod g, x = 1 mod m
    return (1+m*((a-1)*pow(m, -1, g) % g)) % (g*m)


def orbits():
    rng = Random(27052026)
    total = 0
    for q in [*range(1, 49), 64, 75, 120, 128, 210, 315, 512]:
        length = 8*q
        g = length & -length
        m = length//g
        need(q % (g//4) != 0, ("fiber", q))
        for _ in range(20):
            x, ax, ay = (2*rng.randrange(4*q)+1 for _ in range(3))
            y = 2*rng.randrange(4*q)
            zv = []
            for u0 in range(1, g, 4):
                u = lift(u0, g, m)
                v = lift((y+u*ay)*pow(y+ay, -1, g) % g, g, m)
                need(gcd(u, length) == gcd(v, length) == 1, "unit")
                need(u % 4 == v % 4 == 1, "class")
                need((v*(y+ay)-y-u*ay) % length == 0, "y")
                z = (v*(x+ax)-u*ax) % length
                need(z % g == (v*x+(1-v)*y*ax*pow(ay, -1, g)) % g, "affine")
                zv.append(z)
                total += 1
            fiber = {(x+4*m*i) % length for i in range(g//4)}
            need(set(zv) == fiber and len(set(zv)) == len(zv), ("orbit", q))
    print("affine CRT maps:", total)


def palettes():
    # For two large subsets of Z/p, a sumset of size p/2 forces parity.
    count = 0
    for p in (2, 4, 6, 8, 10):
        full = (1 << p)-1
        big = [a for a in range(1, full+1) if a.bit_count() >= p//2]
        parity = {sum(1 << j for j in range(i, p, 2)) for i in (0, 1)}
        for a, b in product(big, repeat=2):
            mask = 0
            for t in range(p):
                if a >> t & 1:
                    mask |= ((b << t) | (b >> (p-t))) & full
            need(mask.bit_count() > p//2 or (a in parity and b in parity),
                 ("cosets", p, a, b))
            count += 1
    print("large-set sum checks:", count)


def connect():
    tested = 0
    for q in (1, 2, 3, 4, 5, 6):
        length = 8*q
        for r in (0, 2):
            grid = {(x, y) for x in range(length) for y in range(length)
                    if (x+y) % 2}
            parent = {i: i for i in grid}

            def find(i):
                while i != parent[i]:
                    parent[i] = parent[parent[i]]
                    i = parent[i]
                return i

            def rotate(i):
                x, y = i
                return (-y % length, x)

            def color(i):
                x, y = i
                return (y if x % 2 else x) % 4

            left = [i for i in grid if i[0] % 2 and color(i) == r]
            right = [i for i in grid if i[1] % 2 and color(i) != r]
            for i, j in product(left, right):
                a = (-(i[0]+j[0]+r) % length, r)
                b = (r, -(i[1]+j[1]+r) % length)
                group = (i, j, a, b)
                need(all(t in grid for t in group) and
                     sum(color(t) == r for t in group) == 3 and
                     sum(t[0] % 2 for t in group) == 2 and
                     all(sum(t[k] for t in group) % length == 0 for k in (0, 1)),
                     ("sum", q, group))
                for edge in (group, tuple(map(rotate, group))):
                    for v in edge[1:]:
                        parent[find(v)] = find(edge[0])
                tested += 2
            need(len({find(i) for i in grid}) == 1, ("connected", q, r))
    print("zero-sum mixed edges:", tested)


if __name__ == "__main__":
    orbits()
    palettes()
    connect()
    print("PASS")
