#!/usr/bin/env python3
"""Small exact regressions for the cyclic and two-grid steps, not formal proofs."""
from itertools import combinations
from math import gcd


def req(ok, why):
    if not ok:
        raise ArithmeticError(why)


def abelian():
    tested = 0
    for n in range(2, 19):
        classes = [sum(1 << j for j in range(n) if gcd(j, n) == d)
                   for d in range(1, n) if n % d == 0]
        full = (1 << n)-1
        for bits in range(1, 1 << len(classes)):
            E = 1+sum(v for j, v in enumerate(classes) if bits >> j & 1)
            c = E.bit_count()
            if not n < c*4 < 2*n:
                continue
            if gcd(n, *(j for j in range(n) if E >> j & 1)) != 1:
                continue
            orbit = [((E << j) & full) | (E >> (n-j)) for j in range(n)]
            # Translate the larger set to contain zero.
            for a in range(n//3+1, n-n//4):
                for I in combinations(range(1, n), a-1):
                    R = orbit[0]
                    for i in I:
                        R |= orbit[i]
                    b = n-R.bit_count()
                    req(b*4 <= n or a+b+c <= n, "critical triple")
                    tested += 1
    print("small cyclic cases", tested)


def counts():
    tried = 0
    for n in range(2, 91):
        # The smallest admissible m_x is worst in both strict inequalities.
        m = n//4+1
        for a in range(m, n-m+1):
            for b in range(m, n-m+1):
                large = sum(x+y >= n+m for x in (a, n-a) for y in (b, n-b))
                req(large <= 1 and 3*m > n-m, "two-grid count")
                tried += 1
    print("two-grid capacity cases", tried)


def ranges():
    tried = 0
    for n in range(4, 141):
        for delta in range(n//4+1, (n+2)//3):
            for d in range((n+1)//2, n-delta+1):
                for c in range(n-d, (n+1)//2):
                    H3 = min(3*(c-n+d), 3*d-2*n)
                    if H3 < 0:
                        continue
                    h = 2*(H3//3)
                    m = 2*delta-h
                    req(h < delta and 3*m > n and 2*m+c > n, "cluster range")
                    req(3*(H3//3) < delta, "diameter")
                    tried += 1
    print("cluster ranges", tried)


def six():
    count = 0
    for comb in combinations(range(6), 3):
        sums = [(a+b) % 6 for a in comb for b in (-1, 0, 1)]
        if len(set(sums)) != 5:
            continue
        req(any(set(comb) == {i, (i+1) % 6, (i+2) % 6} for i in comb), "consecutive")
        ends = [b for a in comb for b in (-1, 0, 1) if sums.count((a+b) % 6) == 1]
        req(sorted(ends) == [-1, 1], "unique residues")
        count += 1
    req(count == 6, "six classes")
    print("six-class cases", count)


if __name__ == "__main__":
    abelian()
    six()
    counts()
    ranges()
    print("PASS: finite arithmetic regressions.")
