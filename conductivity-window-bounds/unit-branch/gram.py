"""Finite-field regression for the signed marker and the Gram identity, §3.
Tests generic real-space arrays (no spectral separation assumed).
"""
import random

N, D, delta, P, W = 12, 8, 4, 97, 6


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def transform(a):
    return [[sum(a[x][y]*pow(W, i*x, P) for x in range(N)) % P
             for y in range(N)] for i in range(N)]


def inner(a, j, i):
    # Negative frequency stands for the real-coefficient conjugate.
    return sum(v*w for v, w in zip(a[j % N], a[-i % N])) % P


def full(u, v, x, y, sign):
    p, i = divmod(x % (2*N), N)
    q, j = divmod(y % (2*N), N)
    if p == q:
        return sign*(-1)**q*u[i][j]
    return (-1)**q*v[i][j]


def check(u, v):
    a, b = transform(u), transform(v)
    tests = markers = 0
    for t in range(1-delta, delta):
        c = [0]*N
        for x in range(N):
            for y in range(N):
                val = u[x][y]*u[(x+t) % N][y]+v[x][y]*v[(x+t) % N][y]
                c[x] += val
                for sign in (-1, 1):
                    for X in (x, x+N):
                        for Y in (y, y+N):
                            pair = sum(full(u, v, X+h, Y, sign)*full(u, v, X+h+t, Y, sign)
                                       for h in (0, N))
                            require(pair == val, ("marker", t, X, Y, sign))
                            markers += 1
        for e in range(N):
            # DFT here uses positive powers of W, hence negative t on RHS.
            lhs = N*sum(cx*pow(W, e*x, P) for x, cx in enumerate(c)) % P
            rhs = sum(pow(W, (-(i+e)*t) % N, P)
                      * (inner(a, i+e, i)+inner(b, i+e, i)) for i in range(N)) % P
            require(lhs == rhs, ("identity", e, t, lhs, rhs))
            tests += 1
    return markers, tests


if __name__ == "__main__":
    require(pow(W, N, P) == 1 and all(pow(W, k, P) != 1 for k in range(1, N)),
            "root of unity")
    rng = random.Random(20261216)

    def generate():
        return [[rng.choice([-1, 0, 1]) if max(x, y) <= D else 0
                 for y in range(N)] for x in range(N)]

    data = [check(generate(), generate()) for _ in range(12)]
    print("PASS: pointwise marker equalities", sum(m for m, _ in data),
          "Fourier identities mod 97", sum(t for _, t in data))
