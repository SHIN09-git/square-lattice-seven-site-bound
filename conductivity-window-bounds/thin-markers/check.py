"""Independent finite regression for the thin-strip argument, not a proof engine."""
from itertools import product
from math import gcd


def cover(n, s, coords):
    # Largest cyclic gap >= period-(s-1) means at most s lattice sites suffice.
    xs = sorted({x % (2*n) for x in coords})
    return max(b-a for a, b in zip(xs, xs[1:] + [xs[0]+2*n])) > 2*n-s


def geometry():
    count = profiles = 0
    for n in range(2, 33):
        for d in range(n//4+1, (n-1)//3+1):
            for h in range(d):
                # Include every point of the two horizontal strips.
                xs = list(range(h+1)) + list(range(n, n+h+1))
                for t in range(2*n):
                    if d <= t % n <= n-d+h:
                        continue
                    for r in range(2*n):
                        assert cover(n, n+d, xs + [t, r])
                        count += 1
                for k in range(d):
                    if 2*k >= 4*d-n:
                        continue
                    assert 2*(n-2*d+k) < n and 4*(n-2*d+h) < 3*n
                    assert n+k < n+d and n+h < n+d
                for D in range(n-d+1):
                    for i in range(D+1):
                        if (i+h) % n <= D:
                            assert i <= D-h
                            profiles += 1
    print("visible 1D lifts", count, "no-wrap positions", profiles)
    assert count > 100_000 and profiles > 1_000


def odd_projection():
    checks = 0
    for n in range(1, 121):
        m = n
        while m % 2 == 0:
            m //= 2
        for a in range(1, 2*n, 2):
            orbit = {(a*r) % (2*n) for r in range(1, 2*n)
                     if gcd(r, 2*n) == 1 and (r-1) % m == 0}
            fibre = set(range(a % m, 2*n, m))
            assert orbit == {b for b in fibre if b % 2 == 1}
            checks += 1
    print("odd lift orbits", checks)


def quotient():
    for m in range(2, 1202, 2):
        demand = 2*(m//4+1)+m//2
        assert (demand <= m+1) == (m % 4 == 2)
        if m % 4 == 2:
            for q in range(2, m+1):
                if m % q:
                    continue
                h = m//q
                a = ((m+2)//4+h-1)//h
                b = (m//2+h-1)//h
                assert (a, b) == (q//4+1, (q+1)//2)
                if q >= 6:
                    assert a >= 2 and a+b-1 <= q-2
    intervals = []
    for q in range(2, 181):
        if q % 4 == 0:
            continue
        b = (q+1)//2
        units = {i for i in range(q) if gcd(i, q) == 1}
        for start in range(q):
            S = {(start+i) % q for i in range(b)}
            if 0 not in S or S != {-i % q for i in S} or gcd(q, *S) != 1:
                continue
            if all(i*j % q in S for i, j in product(S, units)):
                intervals.append((q, start))
    print("elementary candidate intervals", intervals)
    assert intervals == [(6, 5)]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O")
    geometry()
    odd_projection()
    quotient()
