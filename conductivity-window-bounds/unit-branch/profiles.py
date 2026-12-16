"""Exact interval certificate for slices when all unit shifts are forbidden.
Python 3.10+, standard library. All interval endpoints are scaled by B.
"""
from fractions import Fraction as F
from itertools import product

B = 10_000
# Upward rounding of two necessary bounds on the opposite class density.
G = [min(((B-x)**7+B**6-1)//B**6,
         ((B-x)*B+B+15*x-1)//(B+15*x)) for x in range(B+1)]


def require(ok, info):
    if not ok:
        raise ArithmeticError(info)


def blocks(mask):
    while mask:
        yield mask
        mask = (mask-1) & mask


def verify(m, p, q):
    full = (1 << (2*m))-1
    big = p | (q << m)
    high = [j for j in range(2*m) if big >> j & 1]
    # Indices outside the proposed template. Other mask pairs must be impossible.
    if m == 6 and (p, q) == (3, 24):
        outside, bound = full ^ big, 80*m
    elif (m == 2 and (p, q) == (1, 1)) or (
            m == 6 and (p, q) in ((5, 20), (5, 21), (21, 21))):
        outside, bound = sum(1 << j for j in range(1, 2*m, 2)), 240*m
    else:
        outside, bound = 0, -1
    lo = [B//5 if i in high else 0 for i in range(2*m)]
    hi = [B if i in high else B//5 for i in range(2*m)]
    target = m*B//4
    stack = [(lo, hi)]
    nodes = 0
    while stack:
        l, u = stack.pop()
        nodes += 1
        while True:
            old = l+u
            for i in range(2*m):
                off = m if i < m else 0
                u[i] = min(u[i], B-l[off+i % m],
                           G[l[off+(i-1) % m]], G[l[off+(i+1) % m]])
            slack = (sum(u[:m])-target, sum(u[m:])-target)
            if min(slack) <= 0 or any(x > y for x, y in zip(l, u)):
                break
            if sum(y for i, y in enumerate(u) if outside >> i & 1) <= bound:
                break
            for i in range(2*m):
                l[i] = max(l[i], u[i]-slack[i//m])
            if old != l+u:
                continue
            spread, i = max((u[k]-l[k], k) for k in high)
            require(spread >= 2, (m, p, q, "unproved box", l, u))
            mid = (u[i]+l[i])//2
            v = u.copy()
            v[i] = mid
            stack.append((l.copy(), v))
            l[i] = mid
            stack.append((l, u))
            break
    return nodes


def masks(m):
    full = (1 << m)-1

    def shift(mask, k):
        k %= m
        return ((mask << k) & full) | (mask >> (m-k))

    count = nodes = 0
    for p in range(1, full+1):
        if min(shift(p, k) for k in range(m)) != p:
            continue
        eligible = full ^ (shift(p, 1) | shift(p, -1))
        for q in blocks(eligible):
            if p.bit_count() <= q.bit_count():
                nodes += verify(m, p, q)
                count += 1
    print("classes", m, "mask pairs", count, "interval boxes", nodes)


def algebra():
    # Section 3: positive variance margin and order-two contradiction.
    r = F(48, 1000)
    t = F(1, 2)-r
    var = t*(1-t)
    require(t/(1-t)*(1-r/var)**2 > F(1, 2), "autocorrelation gap")
    require(r < var, "order-two gap")
    # Section 4: capped pair deficits. Affine inequalities for the budget
    # only need endpoint checks; the capacity derivation is in the proof.
    for alpha in (0, 1):
        for z in (0, F(1, 3)):
            require(F(1, 24) > F(16, 1000)*(1+alpha+z), "small z")
        require(F(1+alpha, 24) > F(16, 1000)*(2+alpha), "large z")
    for i, j in product(range(6), repeat=2):
        # x is odd so its label is (x-1)/2, y is even with label y/2.
        require((7*(2*i+1)-1)//2 % 6 == (i+3) % 6, "paired x")
        require(7*(2*j)//2 % 6 == j, "fixed y label")
    print("variance ratio lower bound", t/(1-t)*(1-r/var)**2)
    print("coarse-budget endpoints and 36 label pairs passed")


if __name__ == "__main__":
    masks(2)
    masks(6)
    algebra()
    print("PASS: exact slice exclusions and arithmetic margins.")
