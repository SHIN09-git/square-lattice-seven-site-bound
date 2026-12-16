"""Closed density boxes for the endpoint proof. Python 3.10+, stdlib.
All high-mask orders and translations are included (no symmetry quotient).
"""
from fractions import Fraction as F
from itertools import product
from math import gcd

B = 10000


def ceildiv(a, b):
    return (a+b-1)//b


G = [min(ceildiv((B-a)**7, B**6),
         ceildiv((B-a)*B, B+15*a)) for a in range(B+1)]


def need(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def check(m, kind, strong, weak, a=0, b=0):
    # Variables are either individual labels or their gcd orbits.
    names = [gcd(i, m) if kind == "double" else i for i in range(m)]
    ids = sorted(set(names))
    n = len(ids)
    loc = [ids.index(u) for u in names]
    wt = [loc.count(j) for j in range(n)]*2

    def links(diffs):
        out = [set() for _ in range(2*n)]
        for i, d in product(range(m), diffs):
            j, k = loc[i], n+loc[(i+d) % m]
            out[j].add(k)
            out[k].add(j)
        return out

    hard, soft = links(strong), links(weak)
    rules = []
    if kind == "double":
        high = list(range(2*n))
        lo, hi = [0]*(2*n), [B]*(2*n)
        for r in (0, 1):
            bad = [j for j in high if ids[j % n] % 2 != (r ^ (j//n))]
            rules.append((bad, 240*m))
    else:
        h = a | b << m
        high = [j for j in range(2*m) if (h >> j) & 1]
        lo = [B//5 if j in high else 0 for j in range(2*m)]
        hi = [B if j in high else B//5 for j in range(2*m)]
        parity = {j % 2 for j in high}
        if len(parity) == 1:
            bad = [j for j in range(2*m) if j % 2 not in parity]
            rules.append((bad, 240*m))
        if m == 6 and any(a == (1 << j | 1 << ((j+1) % 6)) and
                          b == (1 << ((j+3) % 6) | 1 << ((j+4) % 6))
                          for j in range(6)):
            bad = [j for j in range(2*m) if j not in high]
            rules.append((bad, 80*m))

    stack = [(lo, hi)]
    nodes = 0
    while stack:
        lo, hi = stack.pop()
        nodes += 1
        while True:
            old = tuple(lo+hi)
            for i in range(2*n):
                hi[i] = min([hi[i]]+[G[lo[j]] for j in hard[i]]
                            +[B-lo[j] for j in soft[i]])
            if any(x > y for x, y in zip(lo, hi)):
                break
            slack = [sum(hi[j]*wt[j] for j in range(k, k+n))-m*B//4
                     for k in (0, n)]
            # Equality can occur: this must be <, not <=.
            if min(slack) < 0:
                break
            if any(sum(hi[j]*wt[j] for j in bad) <= bound
                   for bad, bound in rules):
                break
            for i in range(2*n):
                lo[i] = max(lo[i], hi[i]-slack[i//n]//wt[i])
            if tuple(lo+hi) != old:
                continue
            i = max(high, key=lambda j: ((hi[j]-lo[j])*wt[j], j))
            need(hi[i]-lo[i] >= 2, ("unproved", kind, m, a, b, lo, hi))
            mid = (hi[i]+lo[i])//2
            cap = hi.copy()
            cap[i] = mid
            stack.append((lo.copy(), cap))
            lo[i] = mid
            stack.append((lo, hi))
            break
    return nodes


def unit():
    for m in (2, 6):
        masks = boxes = 0
        for a, b in product(range(1, 1 << m), repeat=2):
            if any((a >> i) & 1 and (b >> ((i+d) % m)) & 1
                   for i, d in product(range(m), (-1, 1))):
                continue
            boxes += check(m, "unit", (-1, 1), (0,), a, b)
            masks += 1
        print("unit: m", m, "ordered masks", masks, "boxes", boxes)


def double():
    for m, weak in [(4, (0, 1, -1)), (12, (0, 3, -3)),
                    (12, (0, 1, -1, 5, -5))]:
        boxes = check(m, "double", (-2, 2), weak)
        print("double: m", m, "weak", weak, "boxes", boxes)


def arithmetic():
    r = F(48, 1000)
    t = F(1, 2)-r
    v = t*(1-t)
    need(t/(1-t)*(1-r/v)**2 > F(1, 2) and v > r, "unit variance")
    need((t/(1-t))**3 > F(1, 2), "double variance")
    need(F(4, 6)+F(8, 1000) < F(3, 4), "A row")
    need(9-F(310, 127) < F(20, 3), "expansion rounding")
    gain = F(11, 64)
    low = min((F(1, 2)-w)*(F(19, 50)+w) for w in (0, gain))
    need(low-gain == F(943, 102400) > 0, "positive gap")
    print("gain gap:", low-gain)


if __name__ == "__main__":
    unit()
    double()
    arithmetic()
    print("PASS: both original density lower bounds are inclusive.")
