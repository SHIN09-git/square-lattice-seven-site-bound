"""Finite regressions of the projection cut lemma, not an extrapolation.
Python 3.10+ standard library.
"""
from itertools import combinations
from math import gcd


def require(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def root(h):
    p = h+1
    while any(p % i == 0 for i in range(2, p)):
        p += h
    z = next(x for x in range(2, p) if pow(x, h, p) == 1 and
             all(pow(x, i, p) != 1 for i in range(1, h)))
    return p, z


def rank_le_one(row, h, p, s):
    a = [i for i in range(h) if i in s]
    b = [i for i in range(h) if i not in s]
    pivot = next(((i, j) for i in a for j in b if row[(i-j) % h]), None)
    if pivot is None:
        return True
    k, l = pivot
    return all((row[(i-j) % h]*row[(k-l) % h] -
                row[(i-l) % h]*row[(k-j) % h]) % p == 0
               for i in a for j in b)


def masks(h):
    # Connected convolution kernel iff its binary Fourier mask has no
    # nonzero translation period. Use one cyclic representative.
    for a in combinations(range(h), h//2):
        m = sum(1 << j for j in a)
        if all(sum(1 << ((j+k) % h) for j in a) > m for k in range(1, h)):
            yield a


def cuts(h):
    p, z = root(h)
    r = 3*h//8
    count = survivors = 0
    for a in masks(h):
        row = [sum(pow(z, i*j, p) for j in a) % p for i in range(h)]
        for bits in range(1 << r):
            s = {0}
            for t in range(1, r+1):
                if bits >> (t-1) & 1:
                    s.update([t, h-t])
            count += 1
            if not rank_le_one(row, h, p, s):
                continue
            survivors += 1
            if h >= 10:
                require(s == {0} or (h % 3 == 0 and s == {0, h//3, 2*h//3}),
                        ("cut", h, a, s))
    print("h", h, "prime", p, "tests", count, "passing modular cut", survivors)
    return count


def generators():
    for k in range(2, 1001):
        require(any(6*t >= k and gcd(k, t) == 1 for t in range(1, k//2+1)),
                ("distance", k))
        if k >= 8:
            require(any(gcd(k, t) == 1 for t in range(2, k-1)), ("unit", k))


if __name__ == "__main__":
    generators()
    print("PASS: modular cut tests", sum(cuts(h) for h in range(2, 17, 2)))
