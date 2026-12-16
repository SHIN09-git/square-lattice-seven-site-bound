"""Exact continuous interval coverage for the no-shared-even-row case.
Python 3.10+, standard library.
"""
from fractions import Fraction as F
from math import gcd

B = 10_000
G = [min(((B-i)**7+B**6-1)//B**6,
         ((B-i)*B+B+15*i-1)//(B+15*i)) for i in range(B+1)]


def require(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def verify(m, strong, weak):
    divisors = [i for i in range(1, m+1) if m % i == 0]
    n = len(divisors)
    label = [divisors.index(gcd(i, m)) for i in range(m)]
    weights = [label.count(j) for j in range(n)]*2

    def edges(steps):
        row = [set() for _ in range(2*n)]
        for i in range(m):
            for step in steps:
                a, b = label[i], n+label[(i+step) % m]
                row[a].add(b)
                row[b].add(a)
        return row

    fast = edges(strong)
    slow = edges(weak)
    # For each choice of the main parity of A, the other color has
    # opposite main parity. Track the two exceptional masses.
    bad = [[i for i in range(2*n)
            if divisors[i % n] % 2 != (s ^ (i//n))] for s in (0, 1)]
    target = m*B//4
    nodes = 0
    stack = [([0]*(2*n), [B]*(2*n))]
    while stack:
        lo, hi = stack.pop()
        nodes += 1
        while True:
            old = lo+hi
            for i in range(2*n):
                hi[i] = min([hi[i]]+[G[lo[j]] for j in fast[i]]
                            + [B-lo[j] for j in slow[i]])
            if any(a > b for a, b in zip(lo, hi)):
                break
            slack = [sum(hi[i]*weights[i] for i in range(k, k+n))-target
                     for k in (0, n)]
            if min(slack) <= 0:
                break
            if min(sum(hi[i]*weights[i] for i in s) for s in bad) <= 240*m:
                break
            for i in range(2*n):
                lo[i] = max(lo[i], hi[i]-slack[i//n]//weights[i])
            if old != lo+hi:
                continue
            i = max(range(2*n), key=lambda k: ((hi[k]-lo[k])*weights[k], k))
            require(hi[i]-lo[i] >= 2, ("unproved box", lo, hi))
            mid = (hi[i]+lo[i])//2
            v = hi.copy()
            v[i] = mid
            stack.append((lo.copy(), v))
            lo[i] = mid
            stack.append((lo, hi))
            break
    print("modulus", m, "strong", strong, "weak", weak, "boxes", nodes)
    return nodes


if __name__ == "__main__":
    cases = [(2, (0,), (0, 1)), (4, (2,), (0, 1, 3)),
             (6, (-2, 2), (0, 3)), (6, (-2, 2), (0, 1, -1)),
             (12, (-2, 2), (0, 3, -3)), (12, (-2, 2), (0, 1, -1, 5, -5))]
    total = sum(verify(*c) for c in cases)
    t = F(452, 1000)
    ratio = (t/(1-t))**3
    require(ratio > F(1, 2), "Fourier gap")
    print("PASS: boxes", total, "cross-correlation lower ratio", ratio)
