"""Rational sign and simple-zero certificates for compact periodic samples."""
from fractions import Fraction as F
from functools import lru_cache
from math import prod, comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'all-contrast-deck'))
from interpolate import mul, factor

if not __debug__:
    raise RuntimeError("assertions required")

SCALE = 10**7
# 100*b; 10^6*trial exponent; then boxes for 10^7*(chi0-chi1)/b^7, in P,Q,S order.
TABLE = [
    (20, 374334, ((-15275, -14886), (-21892, -21512), (15869, 16236))),
    (30, 314453, ((-20764, -20705), (-22042, -21984), (29816, 29867))),
    (40, 257762, ((-30944, -30914), (-20062, -20033), (56627, 56653))),
    (50, 409666, ((-48994, -48971), (-11147, -11124), (108936, 108958))),
    (60, 311917, ((-81006, -80990), (18254, 18270), (215408, 215423))),
    (70, 222400, ((-137383, -137367), (116645, 116660), (450173, 450187))),
    (80, 140893, ((-223726, -223690), (498710, 498744), (1048773, 1048805))),
    (85, 103010, ((-244075, -243923), (1056267, 1056418), (1729641, 1729789))),
    (90, 66951, ((-58202, -56813), (2350678, 2352151), (3139678, 3141372))),
    (92, 53021, ((250214, 254766), (3305678, 3310506), (4152502, 4158449))),
    (94, 39366, ((971714, 979773), (4743828, 4752124), (5688696, 5699292))),
    (96, 25981, ((2676397, 2732438), (7018283, 7071118), (8143708, 8210017))),
    (98, 12861, ((6689370, 7504272), (10786971, 11445308), (12104240, 12762944))),
]

# tag, 10^6*b at the two endpoints, 10^6*exponent at the corresponding endpoints
ROOTS = [('P', (905220, 905225), (63288, 63285)), ('Q', (552135, 552145), (357675, 357665))]


def profile(tag):
    i = 'PQS'.index(tag)
    z = tuple(F(n, 100)**2 for n, _, _ in TABLE)
    y = [(F(box[i][0], SCALE), F(box[i][1], SCALE)) for _, _, box in TABLE]
    return z, y


def derivative(p):
    return [i*v for i, v in enumerate(p) if i]


@lru_cache(None)
def weights(z, slope):
    D = factor((1, -u) for u in z)
    N = factor((-u, 1) for u in z)
    E = mul(D, N)
    P = []
    for i, t in enumerate(z):
        a = (1-t*t)*prod((1-t*u)/(t-u) for j, u in enumerate(z) if i != j)
        l = factor((1, -u) for j, u in enumerate(z) if i != j)
        r = factor((-u, 1) for j, u in enumerate(z) if i != j)
        P.append(mul([a, 0, -a], mul(l, r)))
    if not slope:
        return P, [(E, 2)], mul(D, D)

    def op(p):
        return mul([1, 0, -1], derivative(p))

    return list(map(op, P)), [(op(E), 2), (E+[0], 4)], None


def transform(p, a, b):
    # Coefficients of (1+t)^n p((a+bt)/(1+t)).
    n = len(p)-1
    q = [p[-1]]
    for j in range(1, n+1):
        q = mul(q, [a, b])
        q = [y+comb(j, k)*p[n-j] for k, y in enumerate(q)]
    return q


def check(a, b, z, y, sign, slope=False, floor=F(0)):
    assert 0 <= a < b < 1
    pol, errors, denominator = weights(z, slope)
    lower = [0]*len(pol[0])
    for p, (l, r) in zip(pol, y):
        assert len(p) == len(lower)
        for j, x in enumerate(transform(p, a, b)):
            lower[j] += min(l*sign*x, r*sign*x)
    for p, k in errors:
        assert len(p) == len(lower)
        for j, x in enumerate(transform(p, a, b)):
            lower[j] -= k*abs(x)
    if floor:
        assert sign == 1 and not slope
        for j, x in enumerate(transform(denominator, a, b)):
            lower[j] -= floor*x
    assert min(lower) > 0, (a, b, sign, slope)
    return len(lower)


def main():
    for tag, left, right in [('P', 901, 910), ('Q', 545, 565)]:
        z, y = profile(tag)
        a, b = F(left, 1000)**2, F(right, 1000)**2
        knots = sorted({F(0), *z, a, b})
        counts = [0, 0]
        for u, v in zip(knots, knots[1:]):
            slope = a <= u and v <= b
            counts[int(slope)] += check(u, v, z, y, -1 if v <= a else 1, slope)
        lo, hi = [F(n, 10**6) for n in dict((t, r) for t, r, _ in ROOTS)[tag]]
        assert a < lo*lo < hi*hi < b
        eta = [((1-x)/(1+x))**2 for x in (hi, lo)]
        print(tag, 'sign/slope coefficients', counts, 'eta x 10^9, outward',
              eta[0]*10**9//1, -(-eta[1]*10**9//1))
    z, y = profile('S')
    ends = [F(0), F(1, 10), F(15, 100)]+[F(k, 100) for k, _, _ in TABLE]
    count = 0
    for a, b in zip(ends, ends[1:]):
        floor = F(1, 1000)*(1+b**3)**2*(1+b)/(2*(1-b))
        count += check(a*a, b*b, z, y, 1, floor=floor)
    print('S uniform gap coefficients', count)


if __name__ == '__main__':
    main()
