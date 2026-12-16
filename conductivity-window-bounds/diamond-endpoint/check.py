"""Integer certificates and rational interval checks. Python 3.10+."""
from fractions import Fraction as F
from itertools import combinations, product
from math import prod
from pathlib import Path


def require(ok, detail):
    if not ok:
        raise ArithmeticError(detail)


def covers():
    choices = (4, *(i for i in range(5, 21) if all(i % j for j in range(2, i))))
    subs = [s for k in range(len(choices)+1) for s in combinations(choices, k)
            if sum(q-2 for q in s) <= 18]
    return {s for s in subs if not any(set(s) < set(t) for t in subs)}


def duals():
    todo = covers()
    n = len(todo)
    for line in Path(__file__).with_name("duals.txt").read_text().splitlines():
        ss, ww = line.split(":")
        factors = tuple(map(int, ss.split()))
        require(factors in todo, ("missing/extra", factors))
        todo.remove(factors)
        m = prod(factors)
        length = (3*m-1)//4
        special = {(m//4-1, 2), (m//2-1, 2)} if m % 4 == 0 else set()
        weights = list(map(int, ww.split()))
        require(len(weights) == 2*length, "size")
        arr = [[0]*m for _ in range(3)]
        for z in range(length):
            for i in range(2):
                x = (z+i+1) % 3
                w = weights[2*z+i]
                require(w == 0 if (z, x) in special else w > 0, ("sign", z, x))
                arr[x][z] = w
                arr[z % 3][z] -= w
        require(all(sum(row[z] for row in arr) == 0 for z in range(m)), "3-lines")
        for q in factors:
            k = m//q
            require(all(sum(row[r::k]) == 0 for row in arr for r in range(k)),
                    ("line", q))
        roots = prod(q-1 for q in factors)
        if m % 4:
            require(roots >= m-length, "short arc")
        else:
            require(roots > m//2, "quarter subtraction")
            quarter = [(3*m*j//4-1) % (3*m) for j in range(4)]
            require(all(v % 3 == 2 and v >= length for v in quarter), "quarter")
            require({(v % m, v % 3) for v in quarter if v % m < length} == special,
                    "exposed two")
        print("m", m, "holes", length, "roots", roots, "exceptions", len(special))
    require(not todo, "missing dual")
    print("integer endpoint duals:", n)


def masks():
    # Each mod-4 slot is empty, one-sided, or the two sides occupy
    # exactly one and the same mod-12 label. Translate to 0 in the first.
    opts = [(0, 0), *((0, i) for i in range(1, 8)), *((i, 0) for i in range(1, 8)),
            *((1 << i, 1 << i) for i in range(3))]
    for z in product(opts, repeat=4):
        if not (z[0][0] & 1):
            continue
        a, b = [{r+4*j for r in range(4) for j in range(3) if z[r][side] >> j & 1}
                for side in range(2)]
        if min(len(a), len(b)) >= 3:
            yield a, b


def possible(a, b, first):
    # alpha in [0,1/3] or [1/3,1/2). In either interval all caps
    # are affine functions c+d*alpha.
    lo, hi = (F(0), F(1, 3)) if first else (F(1, 3), F(1, 2))
    for s, t in ((a, b), (b, a)):
        c = d = 0
        for i in s:
            near = bool({(i-3) % 12, (i+3) % 12} & t)
            far = (i+6) % 12 in t
            if near and (first or not far):
                d += 1
            elif far:
                c += 1
                d -= 2
            else:
                c += 1
        if d > 0:
            lo = max(lo, F(3-c, d))
        elif d < 0:
            hi = min(hi, F(3-c, d))
        elif c < 3:
            return False
    return lo <= hi and lo < F(1, 2)


def missing_coefficients(a):
    # 2 is a primitive 12th root modulo 13.
    require((2**4-2**2+1) % 13 == 0, "Phi_12")
    p = [1]
    for j in range(12):
        if j not in a:
            p = [0]+p
            for k in range(len(p)-1):
                p[k] = (p[k]-p[k+1]*pow(2, j, 13)) % 13
    return p[2] == p[7] == 0


def slices():
    n = capacity = exceptional = 0
    winners = []
    for a, b in masks():
        n += 1
        mass = sum(max(sum(i % 3 == r for i in a), sum(i % 3 == r for i in b))
                   for r in range(3))
        if mass >= 6:
            capacity += 1
            require(not possible(a, b, True) and not possible(a, b, False),
                    ("density", a, b))
        # If no shift 6 mod 12 is present, all shifts 0,+3,-3 mod 12 are present.
        if any((j-i) % 12 in (0, 3, 9) for i in a for j in b):
            continue
        exceptional += 1
        require(len(a) == len(b) == 3, ("size", a, b))
        if missing_coefficients(a) and missing_coefficients(b):
            winners.append((sorted(a), sorted(b)))
    require(winners == [([0, 4, 8], [2, 6, 10])], ("survivors", winners))
    print("normalized masks:", n, "matched mass >= 6:", capacity)
    print("exceptional:", exceptional, "after polynomial check:", winners)


if __name__ == "__main__":
    duals()
    slices()
    print("PASS")
