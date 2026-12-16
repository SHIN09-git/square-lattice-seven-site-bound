"""Exact finite checks for B and C, not a numerical PDE solver. Python >=3.10."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import factorial, prod


def exp_lower(x, n):
    return sum(x**i/factorial(i) for i in range(n+1))


def T(p, x):
    return (x+p)/(1+p*x)


def check_heat():
    # Basic bounds in B.3. pi>3.14 follows e.g. from Machin's formula.
    pi = F("3.14")
    assert 16*(F(1, 5)-F(1, 3*5**3))-4*F(1, 239) > pi
    assert exp_lower(pi, 12) > 23
    assert F("2.83")**2 > 8
    assert F(1, 3)+F("2.83")/3*((1+F(2, 22))**3-1) < F("0.62")
    assert F("0.893")**2 > 5/(2*pi)
    assert F("0.217")**2 > F(3, 64)
    # log(x) <= x-1 applied to the dimensionless ratio in the proof.
    assert ((F("0.893")+F("0.217"))**2+F(3, 8)**2-1)/2 < F("0.187")
    assert F("5.2")**2 >= 27
    h0 = F("5.2")+F("0.62")+F("2.83")*(F(3, 8)-F("0.2")+F("0.187"))
    assert h0 < 7
    assert exp_lower(F("6.91"), 25) > 1000
    assert 7+F("2.83")*F("6.91") < F("26.57")
    # Verify the angular integration and the elementary primitive in B.3.
    for r in (F(3, 2), F(4), F(25)):
        for t in (F(1, 9), F(5, 8), F(6, 7)):
            assert ((r-t)**-4-(r+t)**-4)/(8*r*t) == (r*r+t*t)/(r*r-t*t)**4
            z = t*t/(r*r)
            assert ((1+z/2)/(1-z)**2-1)/z == F(3, 2)/(1-z)**2+1/(1-z)
    print("Heat-kernel estimates: additive constant <", float(h0),
          ", H_1000 < 26.57")


def check_schur():
    a = F(1, 3)
    vals = [F(k, 10) for k in range(-10, 11)]
    for b in [F(i, 16) for i in range(1, 16)]+[F(1, 3), F(999, 1000)]:
        eps = (1-b)/(1+b)
        eta = eps**2
        u = 2*(1+2*eta)/(5+eta)
        v = 2*eta*(2+eta)/(1+5*eta)
        c = b*(b*b-a)/(1-a*b*b)
        assert abs(c) < b
        for x in vals:
            X = b*b*T(a, b*x)
            k = eps*(1+X)/(1-X)
            assert (2*k-u-v)/(u-v) == T(-c, x)
            assert T(-c, T(b, x)) <= b+(1-b*b)/(1-c*c)*(x-c)
            assert T(-c, T(-b, x)) >= -b+(1-b*b)/(1-c*c)*(x-c)
            den = (1-b*c*x)**2-b*b*(x-b*c)**2
            assert den > 0
            assert den-(1-c*c)*(1-x*x) == (1-b*b)*((x-b*c)**2+c*c*(1-x*x))
            half = (T(-c, b*T(b, x))-T(-c, b*T(-b, x)))/2
            assert half == b*b*(1-c*c)*(1-x*x)/den <= b*b
    print("Real Schur identities and tangent directions: 17 contrasts x 21 inputs")


def check_numbers():
    b, a = F(1, 3), F(1, 3)
    c = b*(b*b-a)/(1-a*b*b)
    assert c == -F(1, 13)
    for count, end in ((1, 20), (2, 26), (128, 108)):
        assert end**3 < count*10000 <= (end+2)**3
    for d, p, q in [(F(1, 10000), "0.029", "0.0137"),
                    (F(4, 10000), "0.0442", "0.032"),
                    (F(1, 20000), "0.0264", "0.0108")]:
        u = F("26.57")**2*d/(1-a*a)
        assert 0 < u < 1
        general = (b+u*(1-b*b)/(1-c*c))/14
        # sqrt(1-u^2)>=1-u^2
        comp = (b*b+2*u/(2-u*u))/14
        assert general < F(p) and comp < F(q)
        print("L=1000, d <=", d, "general / complement upper bounds",
              round(float(general), 8), round(float(comp), 8))
    def k_ref(sign):
        x = b*b*T(a, sign*b*b)
        return F(1, 2)*(1+x)/(1-x)
    lo, hi = k_ref(-1), k_ref(1)
    assert (lo, hi) == (F(10, 19), F(11, 20))
    B = (1+2/F("3.14"))**2
    up = 1-lo+8*(F(5, 8)-lo)*B
    down = hi*hi*(4-1/hi+2*(F(5, 2)-1/hi)*B)
    assert up < F("2.59") and down < F("1.77")
    print("Checker reference interval", lo, hi,
          "; upper/lower linear constants <", float(up), float(down))


def check_cubes():
    cube = list(product((0, 1), repeat=3))
    edges = [(a, b) for a in cube for b in cube if a < b and
             sum(x != y for x, y in zip(a, b)) == 1]
    assert len(edges) == 12
    good, counts = [], Counter()
    for word in product((0, 1), repeat=8):
        f = dict(zip(cube, word))
        n = sum(f[a] == f[b] for a, b in edges)
        counts[n] += 1
        if n == 0:
            good.append(f)
        else:
            assert n >= 3
    assert len(good) == 2 and counts[3] == 16
    for k, f, g in product(range(3), good, good):
        pairs = [(a, b) for a, b in edges if b[k]-a[k] == 1]
        # A cell shifted by one unit must use the opposite LOCAL phase
        # to represent the same INFINITE checker phase.
        assert all(f[b] == g[a] for a, b in pairs) == (f != g)
    print("All 256 cubes, equal-edge multiplicities:", sorted(counts.items()))


# An independent polynomial identity check for the longitudinal dual cutoff.
# Polynomial dictionaries use the exponents (x,y,z) as keys.
AX = range(3)
ONE = {(0, 0, 0): 1}


def add(*ps):
    q = Counter()
    for p in ps:
        q.update(p)
    return {k: v for k, v in q.items() if v}


def mul(*ps):
    out = ONE
    for p in ps:
        q = Counter()
        for a, x in out.items():
            for b, y in p.items():
                q[tuple(r+s for r, s in zip(a, b))] += x*y
        out = {k: v for k, v in q.items() if v}
    return out


def neg(p):
    return {k: -v for k, v in p.items()}


def diff(p, k):
    return {tuple(x-int(i == k) for i, x in enumerate(a)): v*a[k]
            for a, v in p.items() if a[k]}


def integral(p):
    return sum(F(v, prod(x+1 for x in a)) for a, v in p.items())


def trace(p, k, val):
    q = Counter()
    for a, v in p.items():
        q[a[:k]+a[k+1:]] += v*val**a[k]
    return {u: c for u, c in q.items() if c}


def check_dual_patch():
    x, y, z = [{tuple(int(k == i) for i in AX): 1} for k in AX]
    xx, yy, zz = [mul(p, add(ONE, neg(p))) for p in (x, y, z)]
    phi = mul(xx, add(ONE, mul(yy,y), mul(zz,z,z)))
    E = [add(diff(phi, k), ONE if k == 0 else {}) for k in AX]
    b12 = mul(add(ONE, x), yy, add(ONE, ONE, neg(z)))
    b13 = mul(add(ONE, ONE, neg(x)), zz, add(ONE, y))
    b23 = mul(add(ONE, neg(x)), yy, zz)
    B = [[{}, b12, b13], [neg(b12), {}, b23], [neg(b13), neg(b23), {}]]
    for k, i, val in product((1, 2), AX, (0, 1)):
        assert not trace(B[i][k], k, val)
    for lam in (x, add(ONE, neg(x)), xx, {}):
        # J-J0 = div((lambda-1)*B)
        d = [add(*(diff(mul(add(lam, neg(ONE)), B[i][k]), k)
                   for k in AX)) for i in AX]
        assert not add(*(diff(d[k], k) for k in AX))
        assert integral(d[0]) == 0
        parts = [integral(mul(E[i], d[i])) for i in AX]
        assert sum(parts) == 0 and any(parts)
    print("Skew-potential patch: four exact polynomial trace / divergence / pairing tests")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    check_heat()
    check_schur()
    check_numbers()
    check_cubes()
    check_dual_patch()
    print("PASS")
