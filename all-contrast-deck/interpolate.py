"""Exact rational certificate for the continuum of contrasts up to b=0.99."""
from fractions import Fraction as F
from math import prod

if not __debug__:
    raise RuntimeError("assertions required")

# 100*b, 10^6*radial trial exponent, then boxes for (A, -B, -C) multiplied by 10^6.
SCALE = 10**6
TABLE = [
    (20, 374334, ((19454, 19496), (14022, 14067), (60562, 60567))),
    (30, 314453, ((21268, 21276), (15867, 15876), (64203, 64207))),
    (40, 257762, ((24298, 24303), (18593, 18598), (69198, 69202))),
    (50, 409666, ((29271, 29275), (22452, 22456), (75271, 75275))),
    (60, 311917, ((37446, 37450), (27955, 27959), (81799, 81803))),
    (70, 222400, ((51092, 51095), (36273, 36276), (87546, 87550))),
    (80, 140893, ((74876, 74883), (50084, 50091), (90241, 90248))),
    (85, 103010, ((93813, 93836), (60695, 60720), (89275, 89298))),
    (90, 66951, ((121322, 121483), (75419, 75600), (85760, 85914))),
    (92, 53021, ((135859, 136299), (82974, 83477), (83329, 83729))),
    (94, 39366, ((153268, 153923), (92259, 93000), (80279, 80853))),
    (96, 25981, ((172953, 176059), (103329, 106616), (75671, 77973))),
    (98, 12861, ((187058, 210964), (113503, 134814), (66321, 77942))),
    (99, 6398, ((172792, 250083), (106640, 173802), (54387, 84301))),
]


def profile(tag):
    z = [F(i, 100)**2 for i, _, _ in TABLE]
    y = [(F(box[tag][0], SCALE), F(box[tag][1], SCALE)) for _, _, box in TABLE]
    return z, y


def mul(p, q):
    d = [0]*(len(p)+len(q)-1)
    for i, x in enumerate(p):
        for j, y in enumerate(q):
            d[i+j] += x*y
    return d


def factor(pairs):
    p = [1]
    for a, b in pairs:
        p = mul(p, [a, b])
    return p


def first(z, y):
    # Exact interpolation at zero, including the residual.
    radius = 2*prod(z)
    a, b = -radius, radius
    for i, t in enumerate(z):
        weight = (1-t*t)*prod(-u*(1-t*u)/(t-u) for j, u in enumerate(z) if j != i)
        left, right = [weight*v for v in y[i]]
        a += min(left, right)
        b += max(left, right)
    return a, b


def bern(lo, hi, z, y, c):
    # Substitute x=(lo+hi*t)/(1+t); clear (1+t)^(2n) and the positive denominator.
    den = factor((1-u*lo, 1-u*hi) for u in z)
    num = [-c*q for q in mul(den, den)]
    for i, u in enumerate(z):
        sign = (1-u*u)*prod((1-u*v)/(u-v) for j, v in enumerate(z) if i != j)
        p = factor((lo-v, hi-v) for j, v in enumerate(z) if i != j)
        p = mul(p, factor((1-v*lo, 1-v*hi) for j, v in enumerate(z) if i != j))
        p = mul(p, mul([1-lo, 1-hi], [1+lo, 1+hi]))
        a, b = y[i]
        assert len(num) == len(p) == 2*len(z)+1
        for j, x in enumerate(p):
            num[j] += min(sign*a*x, sign*b*x)
    error = mul(den, factor((lo-u, hi-u) for u in z))
    assert len(error) == len(num)
    return [v-2*abs(t) for v, t in zip(num, error)]


def main():
    for j, (left, right) in enumerate(((1807, 1837), (1249, 1281), (5757, 5771))):
        z, y = profile(j)
        assert len(z) == len(y) == 14 and z[-1] == F(99, 100)**2
        a, b = first(z, y)
        assert left <= a*10**5 <= b*10**5 <= right
        count = 0
        for lo, hi in zip([F(0)]+z, z):
            assert 0 <= lo < hi < 1
            check = bern(lo, hi, z, y, F(1, 100))
            assert min(check) > 0
            count += len(check)
        print('ABC'[j], 'first positive coefficient x 10^5:', (left, right),
              'strictly positive polynomial coefficients:', count)


if __name__ == '__main__':
    main()
