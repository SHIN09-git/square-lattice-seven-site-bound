"""Exact arithmetic checks for the deterministic inequalities, not a huge bitmap.

Run Python 3.10+ without -O.  No data, network or numerical packages required.
"""
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import comb, factorial

if not __debug__:
    raise RuntimeError("run with assertions enabled")


def outward(x, n, up=False):
    scale = 10**n
    i = -((-x * scale) // 1) if up else (x * scale) // 1
    return f"{i // scale}.{i % scale:0{n}d}"


def checks():
    eta = Q(1, 10**6)
    U = (1 + 3 * eta) / (3 + eta)
    V = eta / U
    assert U - V == (1 - eta)**3 / ((3 + eta) * (1 + 3 * eta))
    M, N, K = 10**12, 4096, 6
    m, r, t = comb(K, 2), N**3, Q(1, N**2)
    B = 16 * M
    S = 2 * M * B**(2 * N - 1)
    L = 2 * N * r * S
    assert 10**108181 <= L < 10**108182
    # ln(L) < bit_length(L), ln(2)<1. No floating logarithm needed.
    exponent = t**2 * L**2 / (2 * K**2 * S**2)
    rhs_upper = K + 1 + 2 * (K - 1) * L.bit_length()
    assert exponent > rhs_upper
    D = Q(7 * m**2, N**2) + Q(32 * m * S**2, L**2) + 2**K * t
    assert D == (7 * m**2 + 2**K + Q(8*m, r**2)) / N**2
    assert D < Q(98, 10**6)
    k = 1 / (1 / U + 50 / (eta * M))
    assert k > Q(333328, 10**6) and eta / k < Q(3001, 10**9)
    assert k - eta / k > Q(333325, 10**6) and k*k/eta > 111108
    print("existence: digits(L)=108182; bits(L)=", L.bit_length(),
          "union exponent > ", rhs_upper, sep="")
    print("D6 <=", outward(D, 15, True), "; k+ >=", outward(k, 14),
          "; k- <=", outward(eta/k, 14, True))
    print("gap >=", outward(k-eta/k, 14), "; ratio >=", outward(k*k/eta, 9),
          "; supremum ratio <=", outward(U/V, 9, True))

    def expsum(x, n=24):
        return sum(Q(x)**j / factorial(j) for j in range(n + 1))

    # 3.14 < pi < 22/7.  The bounds below use the less favourable endpoint.
    plo, phi = Q(314, 100), Q(22, 7)
    assert expsum(plo) > 23 and expsum(7) > 1000
    assert 2 * ((1 + Q(2, 22))**2 - 1) < Q(2, 5)
    assert 1 / (2*plo*23) < Q(1, 100)
    for threshold, target in ((2, 28), (100, 20)):
        constant = Q(52, 5) + 8/plo * (Q(101, 100) + phi**2/6 + 1 + 2*phi/threshold)
        assert constant < target
    assert 8/plo < Q(255, 100)
    assert Q(1, 10000) < Q(1, 98**2)
    assert Q(1, 10000) < Q(2, 140**2)
    assert Q(1, 10000) < Q(32, 564**2)
    b, eta = Q(1, 3), Q(1, 4)
    W = (1-eta)**3 / ((3+eta)*(1+3*eta))
    assert W == Q(27, 364)
    H = 20 + Q(255, 100) * 7
    def bound(factor):
        return W * (b**2 + (1-b**4)/(1-b**6) * H**2 * Q(factor, 10000))
    assert bound(1) < Q(19, 1000) and bound(4) < Q(51, 1000)
    print("L=1000 eta=1/4: TV gap <=", outward(bound(1), 10, True),
          "; all-high gap <=", outward(bound(4), 10, True))
    C = (3+1/plo)**2-Q(7, 2)
    assert C < Q(752, 100)
    for q in [Q(1, 10000), Q(4, 10000)]:
        upper = Q(1, 2)+C*q
        lower = eta/upper
        assert lower > Q(1, 2)-Q(752, 100)*q
        print("checker bad-block rate", q, ": [", outward(lower, 8),
              ",", outward(upper, 8, True), "]")


def wave(x, half, shift):
    return 1 if (x+shift) % (2*half) < half else -1


def signs(x, y, a, D, shift):
    return wave(x, a, shift[0]), wave(y, a, shift[1])


def pixel(x, y, a, b, D, shift, phase):
    u, v = signs(x, y, a, D, shift)
    if u == v:
        return u
    return wave(x if u == 1 else y, b, phase)


def flux(M, a, b, eta, shift, transpose=False):
    """Integrate the pointwise bilinear stream construction on a coarse block."""
    A, D = 2*M*a, 2*M*b
    assert a % D == 0 and all(h % D == 0 for h in shift)
    P = (1+eta)/2
    H = eta/P
    U = (1+3*eta)/(3+eta)
    view_shift = shift[::-1] if transpose else shift
    def phase(x, y):
        i, j = (y//D, x//D) if transpose else (x//D, y//D)
        return (7*i + 3*j + 5*i*j + 1) % (2*b)
    def data(x, y):
        u, v = signs(x, y, a, D, view_shift)
        s = pixel(x, y, a, b, D, view_shift, phase(x,y))
        if transpose:
            assert s == pixel(y, x, a, b, D, shift, phase(x,y))
        sigma = Q(1) if s == 1 else eta
        j = Q(2)*(1 if v==1 else H)/(1+H)
        extra = j*(sigma/P-1) if (u,v)==(-1,1) else Q(0)
        return sigma,j,extra

    phi = [Q(0)]
    for y in range(A):
        phi.append(phi[-1] + data(0, y)[1]-1)
    assert phi[-1] == 0 and max(map(abs, phi)) <= a
    streams = {}
    for i, j in product(range(0,A,D), repeat=2):
        psi = [Q(0)]
        for y in range(j, j+D):
            extra = data(i,y)[2]
            assert data(i+D-1,y)[2] == extra
            psi.append(psi[-1]+extra)
        assert psi[-1] == 0 and max(map(abs,psi)) <= 2*b
        for x in range(i,i+D+1):
            lmb = Q(min(a,x,A-x),a)
            gam = Q(min(b,x-i,i+D-x),b)
            for y in range(j,j+D+1):
                val = lmb*phi[y]+gam*psi[y-j]
                assert streams.setdefault((x,y),val) == val
                if x in (0,A) or y in (0,A):
                    assert val == 0

    energy = ideal = mean_x = mean_y = Q(0)
    bad = high = 0
    for x, y in product(range(A),repeat=2):
        sigma, j, extra = data(x,y)
        high += int(sigma == 1)
        J = j+extra
        ideal += J**2/sigma
        l,r = [1+streams[i,y+1]-streams[i,y] for i in (x,x+1)]
        d,u = [streams[x,i]-streams[x+1,i] for i in (y,y+1)]
        assert r-l+u-d == 0
        if x == 0: assert l == 1
        if x == A-1: assert r == 1
        if y == 0: assert d == 0
        if y == A-1: assert u == 0
        assert max(l*l,r*r)+max(u*u,d*d) <= 25
        coarse = min(x,A-x-1) < a
        fine = min(x%D,D-1-x%D) < b
        if coarse or fine:
            bad += 1
        else:
            assert l == r == J and d == u == 0
        mean_x += (l+r)/2
        mean_y += (d+u)/2
        energy += (l*l+l*r+r*r+d*d+d*u+u*u)/(3*sigma)
    assert high*2 == A*A
    assert mean_x == A*A and mean_y == 0
    assert ideal == A*A/U and bad*M <= 2*A*A
    assert energy <= ideal+25*bad/eta
    assert energy/(A*A) <= 1/U+50/(eta*M)
    return energy/(A*A)


def local_law(M, a, b, sites):
    """Enumerate both coarse phases and the fine phases actually queried."""
    A, D = 2*M*a, 2*M*b
    assert a%D == 0 and all(0 <= min(x,y) <= max(x,y) < A for x,y in sites)
    keys = [(x//D,y//D) for x,y in sites]
    ids = sorted(set(keys))
    n = 0
    counts = Counter()
    for shift in product(range(0,2*a,D),repeat=2):
        for offsets in product(range(2*b), repeat=len(ids)):
            phase = dict(zip(ids,offsets))
            w = tuple(pixel(x,y,a,b,D,shift,phase[key]) for (x,y),key in zip(sites,keys))
            counts[w] += 1
            n += 1
    rev = Counter({tuple(-z for z in w):v for w,v in counts.items()})
    tv = Q(sum(abs(counts[w]-rev[w]) for w in set(counts)|set(rev)),2*n)
    ds = [max(abs(x-u),abs(y-v)) for i,(x,y) in enumerate(sites) for u,v in sites[:i]]
    coarse = sum(min(1,Q(2*(d+D),a)) for d in ds if d<A)
    fine = sum(min(1,Q(d,b)) for d in ds if d<D)
    assert tv <= 2*min(coarse, fine)
    return tv


def rotation_check(L):
    # Rotation about a pixel centre: two fixed sites and one orbit of size 2
    # for even L; other sites partition into four-element orbits.
    counts = Counter()
    diff = Counter()
    for x,y in product(range(L),repeat=2):
        orbit = {(x,y)}
        u,v = x,y
        for _ in range(3):
            u,v = (-v)%L,u
            diff[(u-x)%L,(v-y)%L] += 1
            orbit.add((u,v))
        counts[len(orbit)] += 1
    assert counts == {1:2,2:2,4:L**2-4} and max(diff.values()) <= 8
    for T in range(4,L,4):
        pad = L**2-T**2
        required = pad//2
        assert required % 4 in (0,2) and 4*(required//4) <= pad-4


if __name__ == "__main__":
    checks()
    cases = ((1,16,1,Q(1,4),(2,4)),
             (2,8,1,Q(1,10**6),(4,0)),
             (2,16,2,Q(1,4),(8,24)),
             (3,12,1,Q(4,5),(18,12)))
    for M,a,b,eta,shift in cases:
        for transpose in (False,True):
            flux(M,a,b,eta,shift,transpose)
    print("stream: 4 blocks x 2 directions; exact face balance, means, energy PASS")
    laws = [
        local_law(2,8,1,pts)
        for pts in ([(0,0),(1,0),(8,0)], [(0,0),(1,0),(2,0)],
                    [(0,0),(8,0),(0,8)], [(1,3),(4,3),(6,3),(3,1)])
    ]
    assert laws[:3] == [Q(1,2),Q(0),Q(0)]
    print("local complement TV:", ", ".join(map(str,laws)),
          "(both levels; fine only; coarse only; mixed)")
    for L in [8,10,32,66,68]:
        rotation_check(L)
    print("rotation and padding checks PASS")
