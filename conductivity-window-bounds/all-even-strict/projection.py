"""Integer enclosure for projection to the odd part, §3.
Python 3.10+, standard library. No numerical solver or floating point.
"""
from fractions import Fraction as F

N = 320           # enclosure grid; unrelated to the half-period
R = N*10_000      # density upper-bound scale
D = 20            # common denominator for dual weights
WEIGHTS = (*range(D, 5*D+1), 6*D, 8*D, 12*D, 20*D, 40*D)


def ceiling(a, b):
    return (a+b-1)//b


def g(j):
    """Upper bound on R*g(j/(2N)), g from the strong pair inequalities."""
    d = 2*N
    u = ceiling(R*(d-j)**7, d**7)
    v = ceiling(R*(d-j), d+15*j)
    # Largest integer lo <= R*(j/d)^(1/7).
    lo, hi = 0, R
    while lo < hi:
        mid = (lo+hi+1)//2
        if mid**7*d <= j*R**7:
            lo = mid
        else:
            hi = mid-1
    return min(u, v, R-lo)


def envelope():
    gs = [g(i) for i in range(2*N+1)]
    table = []
    for i in range(N):
        # p in [i/N,(i+1)/N]; include the case of no order-three factor.
        upper = gs[2*i]
        for j in range(i, min(N, 3*i+3)+1):
            lo = max(0, 3*i-j-1)
            u = min(R-j*(R//N), gs[lo])
            upper = max(upper, ceiling(u+2*gs[2*j], 3))
        table.append(upper)
    return table


def check():
    table = envelope()
    worst = None
    boxes = 0
    for v in range(N//4+1, N+1):
        # U[u] bounds D*R*(mu+nu), taking the best dual weight separately
        # for every pair of upper endpoints u/N, v/N.
        U = [2*D*R]*(N+1)
        cap = [min(x, v*(R//N)) for x in table]
        for k in WEIGHTS:
            high = 0
            for u in range(1, N+1):
                high = max(high, D*u*(R//N)+k*cap[u-1])
                U[u] = min(U[u], high-(k-D)*(R//4))
        for u in range(v, N+1):
            boxes += 1
            if 2*U[u] <= D*R:
                continue
            score = 2*U[u]-(u+v-2)*D*(R//N)
            if 100*score > 12*D*R:
                raise ArithmeticError(("uncovered", u, v, F(score, D*R)))
            worst = max(worst, (score, u, v)) if worst else (score, u, v)
    if not worst:
        raise ArithmeticError("unexpected empty table")
    print("PASS: support boxes", boxes, "dual weights", len(WEIGHTS))
    print("upper bound on twice density minus projected support",
          F(worst[0], D*R), "at grid endpoints", worst[1:])


if __name__ == "__main__":
    check()
