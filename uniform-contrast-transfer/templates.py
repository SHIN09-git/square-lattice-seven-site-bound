"""Exact, finite template examples for (2); no claim about a macro threshold."""
from fractions import Fraction as F
from itertools import combinations, islice, permutations, product
from math import factorial


def check(d, n, a, b, lower, upper):
    """Double coordinates relative to the cell center; a,b are voxel counts."""
    m = 2**d * factorial(d)
    assert n % 2 == a % 2 == b % 2 == 0
    assert a < b < b+4 < n
    rem = n**d - a**d - b**d
    assert rem > 0 and rem % m == 0
    sites = set()
    pool = combinations(range(b//4), d-1)
    for idx in islice(pool, rem//m):
        x = tuple(3 + 4*i for i in idx) + (b+3,)
        assert all(v % 2 == 1 for v in x)
        assert all(v-u >= 4 for u,v in zip(x,x[1:]))
        orbit = {tuple(i*j for i,j in zip(s,p))
                 for s in product((-1,1),repeat=d) for p in permutations(x)}
        assert len(orbit) == m and sites.isdisjoint(orbit)
        sites |= orbit
    assert a**d + b**d + len(sites) == n**d
    nbr = [u for u in product((-2,0,2), repeat=d) if any(u)]
    for x in sites:
        r = max(map(abs,x))
        assert r-1 >= b+2 and r+1 <= b+4 < n
        assert all(tuple(s+t for s,t in zip(x,w)) not in sites for w in nbr)
    u,v,w = F(a,n),F(b,n),F(b+4,n)
    alpha = (v**d-u**d)/(32*d)
    cap = w/u*((1-u)/(1-w))**(d-1)
    assert alpha > lower and cap < ((1+upper)/(1-upper))**2
    print(f"d={d} N={n} A={a} B={b} extra={len(sites)} separated, balanced, symmetric")
    print(f"  {lower} * b < tau < {upper}; exact alpha={alpha}, ratio cap={cap}")


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    check(2,126,88,90,F(35,100000),F(60,1000))
    check(3,266,210,212,F(147,1000000),F(64,1000))
