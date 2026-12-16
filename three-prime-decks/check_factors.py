"""Exact direct separating coefficients on canonical three-prime examples."""
from functools import lru_cache
from itertools import product
from math import prod
from fractions import Fraction

if not __debug__:
    raise RuntimeError("assertions required")


def divmod_monic(a, b):
    assert b[-1] == 1
    out = [0]*max(0, len(a)-len(b)+1)
    a = list(a)
    for j in reversed(range(len(out))):
        out[j] = a[j+len(b)-1]
        for i, v in enumerate(b):
            a[i+j] -= out[j]*v
    assert not any(a[len(b)-1:])
    return tuple(out), tuple(a[:len(b)-1])


@lru_cache(None)
def phi(n):
    c = [-1]+[0]*(n-1)+[1]
    for j in range(1, n):
        if n % j == 0:
            c, rem = divmod_monic(c, phi(j))
            assert not any(rem)
    return c


def label(r, t, size):
    return min(t, r-1) if t < size-2 else r


def frequencies(p, q, s, r):
    n = p*q*s
    for i in range(r+1):
        a, b = [0]*r, [0]*r
        if i < r:
            a[i], b[i] = n//p + n//q, -n//q
        else:
            a = [-n//p]*r
            a[0] += n//s
            b[0] -= n//s
            # Character on x_2 mod s, the least significant selector digit.
            a[1] += n//s
            b[1] -= n//s
        yield tuple(x % n for x in a)
        yield tuple(x % n for x in b)


def direct(p, q, s, r):
    n = p*q*s
    size = s**(r-1)
    assert size >= r+2 and len(phi(n)) == 1+prod(z-1 for z in (p, q, s))
    fs = tuple(frequencies(p, q, s, r))
    assert all(sum(col) % n == 0 for col in zip(*fs))
    polynomials = [[[0]*n for _ in range(2)] for _ in fs]
    total = [0, 0]
    for x in product(range(n), repeat=r):
        t = sum((v % s)*s**i for i, v in enumerate(x[1:]))
        i = label(r, t, size)
        z = x[i] % q if i < r else x[0] % s
        y = (x[i] if i < r else sum(x)) % p
        bits = [int((z == int((y+b*(i == 0)) % p == 0)) ^ (t == size-1))
                for b in (0, 1)]
        total[0] += bits[0]
        total[1] += bits[1]
        if not any(bits):
            continue
        for f, (left, right) in zip(fs, polynomials):
            j = sum(u*v for u, v in zip(f, x)) % n
            left[j] += bits[0]
            right[j] += bits[1]
    density = Fraction((size-2)+q, q*size)
    assert total[0] == total[1] == n**r*density
    for i, (a, b) in enumerate(polynomials):
        # We store positive-exponent sums, so shifting by +1 in
        # the first high coordinate multiplies by zeta_p^(-1).
        _, u = divmod_monic(a, phi(n))
        assert any(u)
        if i == 0:
            assert any(divmod_monic([c-d for c, d in zip(a, b)], phi(n))[1])
            a = a[n//p:]+a[:n//p]
        assert not any(divmod_monic([c-d for c, d in zip(a, b)], phi(n))[1])
    print("primes", (p, q, s), "rank", r, "density", density, "size", total[0],
          "witness length", len(fs))


if __name__ == "__main__":
    for args in ((3, 2, 5, 2), (3, 2, 5, 3), (3, 5, 7, 2),
                 (2, 3, 5, 2), (5, 2, 7, 2)):
        direct(*args)
