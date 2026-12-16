#!/usr/bin/env python3
"""Check query-law.md. Standard Python >=3.10. No PDE solver or random draws."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations, islice, permutations, product
from math import comb, isqrt


def orbit(p, L):
    return {tuple(x*s % L for x, s in zip(v, signs))
            for v in permutations(p) for signs in product((-1, 1), repeat=3)}


def change(n, i, j):
    assert 1 <= i < j <= n
    L = 16*n
    h = L//2
    off = orbit((h-1, i, 4*n+j), L) | orbit((h-1, j, 4*n+i), L)
    on = orbit((h-1, i, j), L) | orbit((h-1, 4*n+i, 4*n+j), L)
    assert not on & off and len(on) == len(off) == 96
    assert all(Counter(p[k] for p in off) == Counter(p[k] for p in on)
               for k in range(3))
    assert all(h not in p for p in off | on)
    return off, on


def base(n):
    L = 16*n
    h = L//2
    band = range(2*n+1, 6*n+1)
    reservoir = set(islice(((a, b, p)
                           for a, b in combinations(range(1, 2*n+1), 2)
                           for p in band), 7*n*n+n))
    assert len(reservoir) == 7*n*n+n

    def label(x, y, z):
        a, b, p = sorted(min(v % L, -v % L) for v in (x, y, z))
        if p == h:
            return int(a in band and b in band)
        if p == h-1:
            return int(1 <= a <= n and 1 <= b-4*n <= n and a != b-4*n)
        return int(sum(v in band for v in (a, b, p)) >= 2 or (a, b, p) in reservoir)
    return label


def intervals(n, c):
    L = 16*n
    assert n >= 4 and c >= L**3
    w = isqrt(L-1)+1
    w += (w % 2 == 0)
    assert w*w >= L and w <= 2*n+1 and (w-2)**2 < L
    assert 3*L**2+4*L*w*w < 10*L**2
    assert 3*L**2+16*(4*n)**2+4*L < 5*L**2
    i0 = (L**2-(14*n-1)**2 + F(5, 4)*((14*n-1)**2-(14*n-3)**2)
          + F(1, 2)*(14*n-3)**2)
    assert i0 == 158*n*n+56*n-F(13, 2) and i0 <= F(3*L**2, 4)
    r_open = 3+F(5, 3)*(1-F(1, w))+F(L-w-2, w*w)
    s = 4*n
    r_closed = F(2*c+1, s*s)+2*(F(1, s)+2+s)+L-7
    assert r_open <= F(17, 3)
    assert r_closed <= F(32*c, L*L)+F(3*L, 2) <= F(67*c, 2*L*L)
    A, B = (F(12, 17*L), F(4, L)+F(3*L, 4*c)), (F(8*L, 67*c), F(3*L, 4*c))
    assert 1 < A[1]/A[0] < 7 and 1 < B[1]/B[0] < 7
    assert A[0]/B[1] == F(16*c, 17*L*L) > 7
    return w, A, B


def inspect(n, c, label):
    """No access beyond registered supports. Raise ValueError on a mismatch."""
    L, h = 16*n, 8*n
    w, A, B = intervals(n, c)
    r = (w-1)//2
    band = range(2*n+1, 6*n+1)
    count = 0

    def read(x, y, z):
        nonlocal count
        v = label(x % L, y % L, z % L)
        count += 1
        if v not in (0, 1):
            raise ValueError("not an exact binary label")
        return v

    support = {(x, y, z) for x in (h-1, h, h+1)
               for y in range(L) for z in range(L) if read(x, y, z)}
    active = [(y-4*n, z-4*n) for x, y, z in support
              if x == h-1 and 4*n < y < z <= 5*n]
    if len(active) > 1:
        raise ValueError("extra active gates")
    goal = {(h, y % L, z % L) for a, b in product(band, repeat=2)
            for y, z in product((a, -a), (b, -b))}
    for i, j in permutations(range(1, n+1), 2):
        goal |= {p for p in orbit((h-1, i, 4*n+j), L) if p[0] in (h-1, h+1)}
    if active:
        off, on = change(n, *active[0])
        goal -= off
        goal |= {p for p in on if p[0] in (h-1, h+1)}
    if support != goal:
        raise ValueError("the three observed layers do not match the witness")
    for a, b in product((-1, 1), repeat=2):
        if active:
            i, j = active[0]
            y, z = a*(4*n+i), b*(4*n+j)
            for x in range(L):
                if abs(x-h) <= 1:
                    continue
                for dy, dz in product(range(-r, r+1), repeat=2):
                    if not read(x, y+dy, z+dz):
                        raise ValueError("interrupted funnel")
        else:
            for t in (-3, -2, 2, 3):
                for y, z in product(band, repeat=2):
                    if not read(h+t, a*y, b*z):
                        raise ValueError("bad transition layer")
            for x in range(L):
                if abs(x-h) > 3 and not read(x, a*4*n, b*4*n):
                    raise ValueError("interrupted shaft")
    assert count < 10*L**2
    return (A if active else B), count


def main():
    if not __debug__:
        raise SystemExit("Assertions must be enabled.")
    for n in (4, 8, 16):
        L = 16*n
        c = L**3
        w, A, B = intervals(n, c)
        label = base(n)
        if n == 4:
            full = bytes(label(*p) for p in product(range(L), repeat=3))
            assert full.count(1) == L**3//2
            print("B64", sha256(full).hexdigest())
        m = L//2
        assert (3*m*m*(L-3)-2*m**3+3*m*m+48*(n*(n-1)+7*n*n+n)) == L**3//2
        result, bcost = inspect(n, c, label)
        assert result == B
        seen = set()
        count = 0
        for i, j in combinations(range(1, n+1), 2):
            off, on = change(n, i, j)
            assert not seen & (off | on)
            seen |= off | on
            assert all(label(*p) for p in off)
            assert not any(label(*p) for p in on)
            assert (L//2-1, 4*n+i, 4*n+j) in on
            if n == 4 or (i, j) in ((1, 2), (1, n), (n-1, n)):
                def switched(x, y, z):
                    return label(x, y, z) ^ int((x, y, z) in off or (x, y, z) in on)
                result, acost = inspect(n, c, switched)
                assert result == A
                count += 1
        assert len(seen) == 192*comb(n, 2)
        if n == 16:
            assert F(192*8, L**3) == F(3, 32768)
        def bad(x, y, z):
            return label(x, y, z) ^ int((x, y, z) == (0, 4*n, 4*n))
        try:
            inspect(n, c, bad)
        except ValueError as e:
            assert str(e) == "interrupted shaft"
        else:
            raise AssertionError("corrupt support was not rejected")
        print("L", L, "family switches", comb(n, 2), "replayed", count,
              "A/B reads", acost, bcost, "guaranteed ratio", A[0]/B[1])
    for n in range(4, 5000):
        intervals(n, (16*n)**3)
    print("PASS")


if __name__ == "__main__":
    main()
