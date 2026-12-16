"""Exact arithmetic and orbit-regression checks for THEOREM.md (not the proof)."""
from fractions import Fraction as F
from math import gcd


def require(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def constants():
    t = F(131, 640)
    require((1-t)**7 < t, "strong graph upper chord")
    require(F(1, 2)**7 == F(1, 128), "clipping endpoint")
    require(9-F(310, 127) < F(20, 3), "second objective")
    excess = F(43, 64)-F(1, 2)
    require(F(2, 128)+F(126, 128)*F(2, 3) == F(43, 64), "expansion")
    low = min((F(1, 2)-r)*(F(1, 2)-F(3, 25)+r) for r in (0, excess))
    require(low-excess == F(943, 102400) > 0, "budget endpoints")
    print("exact lower endpoint", low, "upper", excess, "margin", low-excess)


def orbits(n):
    m = n
    while m % 2 == 0:
        m //= 2
    multipliers = [g for g in range(2*n) if gcd(g, 2*n) == 1 and (g-1) % m == 0]
    pairs = 0
    for i in range(n):
        lift = {((g*(2*i+1)-1)//2) % n for g in multipliers}
        require(lift == set(range(i % m, n, m)), (n, i, "odd label orbit"))
        pairs += len(lift)
    for j in range(0, n, 2):
        require(all((g*j-j) % (4*m) == 0 for g in multipliers), (n, j, "even label"))
    for e in range(n):
        if e % 4:
            require(all(gcd(e, n) == gcd(t, n) for t in range(e % (4*m), n, 4*m)),
                    (n, e, "strong and odd shifts"))
    return pairs


if __name__ == "__main__":
    constants()
    sizes = [4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 144, 160, 224, 480, 1120]
    print("PASS: checked ordered odd-label lifts", sum(map(orbits, sizes)),
          "over", len(sizes), "half-periods")
