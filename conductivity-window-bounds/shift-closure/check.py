#!/usr/bin/env python3
"""Integer regression for the endpoint recurrence and the cyclic separation lemma."""
from collections import Counter
from itertools import combinations, combinations_with_replacement, product
from math import gcd, isqrt


def require(ok, label):
    if not ok:
        raise ArithmeticError(label)


def gap(xs, period):
    t = sorted(xs)
    return max(b-a for a, b in zip(t, t[1:] + [period+t[0]]))


def lifts():
    trials = double = 0
    for N in range(1, 25):
        delta = N//3 + 1
        for triple in combinations_with_replacement(range(N), 3):
            z = (0,) + triple
            bad = []
            for bits in product((0, 1), repeat=3):
                xs = [x+N*b for x, b in zip(z, (0,) + bits)]
                if gap(xs, 2*N) <= N-delta:
                    bad.append(sum(bits) % 2)
            require(len(bad) <= 2 and len(set(bad)) <= 1, "lift signs")
            if any(N-gap(a, N) < delta for a in combinations(z, 3)):
                require(not bad, "nearby triple not visible")
            trials += 1
            double += len(bad) == 2
    require(double > 0, "untested double hole")
    print(f"Four-point lift placements: {trials}; two invisible: {double}.")


def coefficients(u, v, weight):
    out = Counter()
    for (i, j), a in u.items():
        for (k, l), b in v.items():
            out[i+k, j+l] += a*b*weight(i)
    return {key: value for key, value in out.items() if value}


def unequal():
    # These are block pairs satisfying the weighted spectral zeros, not
    # complete images with equal decks. The narrower block is inset by b.
    cases = terms = 0
    for p in range(7, 47):
        N = 2*p
        for b in range(1, (p-1)//6+1):
            D = p+2*b
            e = 2*D-N
            delta = N-D
            require(3*delta > N, "invalid model")
            u = {(i, j): 1 for i, j in product((0, 2*b, p, D), repeat=2)}
            v = {(b+p*i, b+p*j): (-1)**(i+j) for i, j in product((0, 1), repeat=2)}
            n = Counter(i for i, j in list(u) + list(v))
            base = coefficients(u, v, lambda i: 1)
            require(min(i for i, j in base) == b, "left degree")
            for h in range(1-delta, delta):
                for a, c in [(u, v), (v, u)]:
                    P = coefficients(a, c, lambda i: n[(i+h) % N])
                    require(P == {((i+N) % (2*N), (j+N) % (2*N)): t
                                  for (i, j), t in P.items()}, "anti-grid")
            for (col, j), c in base.items():
                if col != b:
                    continue
                q = [0]*(e+1)
                for (i, y), a in u.items():
                    q_index = D-i
                    d = v.get((N+b-i, (N+j-y) % (2*N)), 0)
                    if d:
                        q[q_index] += a*d
                require(q == q[::-1] and sum(q) == c, "endpoint coefficients")
                for h in range(1-delta, delta):
                    require(c*n[h % N] == sum(t*n[(i-h) % N] for i, t in enumerate(q)),
                            "u endpoint")
                    require(c*n[(b+h) % N] == sum(t*n[(e-i-b-h) % N]
                                                 for i, t in enumerate(q)), "v endpoint")
                terms += 1
            cases += 1
    print(f"Unequal-width block pairs: {cases}; nonzero endpoint checks: {terms}.")


def recurrences():
    trials = hits = 0
    for N in range(2, 32):
        delta = N//3+1
        for D in range((N+1)//2, N-delta+1):
            e = 2*D-N
            for tail in product((0, 1, 2), repeat=e):
                # Normalize n[0]=1 to keep this test entirely integral.
                n = [0]*N
                for i, j in enumerate((1,) + tail):
                    n[i] = n[D-i] = j
                q = [0]*(e+1)
                for k in range(e, -1, -1):
                    q[k] = n[k] - sum(q[i]*n[i-k] for i in range(k+1, e+1))
                trials += 1
                if q != q[::-1]:
                    continue
                if any(sum(t*n[i+h] for i, t in enumerate(q))
                       for h in range(1, e+1)):
                    continue
                hits += 1
                require(all(sum(t*n[(k-i) % N] for i, t in enumerate(q)) == n[(k-D) % N]
                            for k in range(N)), "cyclic polynomial identity")
    require(hits > 10, "too few surviving recurrences")
    print(f"Weighted column profiles: {trials}; symmetric local recurrences: {hits}.")


def cyclic():
    # For each invariant generating E enumerate only minimal |I| > N/3.
    # A counterexample with larger I would persist on any such subset.
    tests = quotient = 0
    for N in range(2, 21):
        orbits = {}
        for i in range(1, N):
            orbits.setdefault(gcd(i, N), []).append(i)
        P = list(orbits.values())
        k = N//3 + 1
        for bits in product((0, 1), repeat=len(P)):
            E = [0] + [z for flag, orb in zip(bits, P) if flag for z in orb]
            if len(E) < k or gcd(N, *E) != 1:
                continue
            shifts = [sum(1 << ((i+e) % N) for e in E) for i in range(N)]
            for I in combinations(range(1, N), k-1):  # translate to include zero
                S = shifts[0]
                for i in I:
                    S |= shifts[i]
                require(N-S.bit_count() < k, "unexpected separation")
                tests += 1
    for m0 in range(2, 10001):
        k0 = m0//3+1
        require((3*k0-1 <= m0) == (m0 % 3 == 2), "first quotient")
        if m0 % 3 != 2:
            continue
        for i in range(1, isqrt(m0)+1):
            if m0 % i:
                continue
            for m in {i, m0//i} - {1}:
                h = m0//m
                k = (m+2)//3
                require((k0+h-1)//h == k, "second quotient")
                if k >= 3:
                    require(2*k-1 <= m-2 and 2*k < m, "large quotient")
                    if k % 2:
                        r = k//2
                        require(gcd(3, m) == 1 and r < 3*r < m-r, "unit obstruction")
                quotient += 1
    print(f"Cyclic sumset tests: {tests}; quotient pairs surviving size sieve: {quotient}.")


if __name__ == "__main__":
    lifts()
    unequal()
    recurrences()
    cyclic()
    print("PASS: finite regression only; Lev's structure theorem is an external input.")
