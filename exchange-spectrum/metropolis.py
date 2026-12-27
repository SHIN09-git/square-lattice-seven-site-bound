"""Exact polynomials for one attempted Metropolis exchange. Python standard library."""
from fractions import Fraction as Q
from itertools import product
from math import prod
from spectrum import CHANGE, EXPECTED


def top():
    coeff = [0]*7
    num = [0]*7
    for x in product((-1, 1), repeat=8):
        if x[0] == x[1]:
            continue
        a, b, *edges = x
        before = sum(t != a for t in edges[:3]) + sum(t != b for t in edges[3:])
        after = sum(t != b for t in edges[:3]) + sum(t != a for t in edges[3:])
        assert after-before == CHANGE[before] and prod(x) == (-1)**before
        coeff[before] += prod(x)
        num[before] += 1
    assert sum(num) == 128 and tuple(coeff) == EXPECTED[6]
    return [c//2 for c in coeff]


def check(r):
    v = top()
    lam = [r**max(0, g//2) for g in CHANGE]
    live = [x*y for x, y in zip(v, lam)]
    assert sum(live) == -(1-r)*(r*r-5*r+10)
    assert -sum(g*t for g, t in zip(CHANGE, live)) == 6*(1-r)**2*(2-r)
    assert sum(g*g*t for g, t in zip(CHANGE, live)) == 12*r*(1-r)*(5-3*r)
    live[3] -= sum(live)  # rejections now go to zero energy increment
    assert sum(live) == 0
    flow = [sum(live[:i]) for i in range(1, 7)]
    assert flow == [r**3, r*r*(r-6), r*(r*r-6*r+15), -10, 5, -1]
    assert sum(abs(t) for t in flow) == sum(max(t, 0) for t in live) == 16+15*r+r**3
    return [sum(v[4:]), -sum(g*t for g, t in zip(CHANGE, live)),
            sum(g*g*t for g, t in zip(CHANGE, live)), 16+15*r+r**3]


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    print("Signed counts over 128:", top())
    # All polynomial identities have degree at most three.
    for r in map(Q, ("0", "1/6", "1/3", "1/2", "2/3", "1")):
        print(r, "strict, released, second moment, TV:", *(x/Q(128) for x in check(r)))


if __name__ == "__main__":
    main()
