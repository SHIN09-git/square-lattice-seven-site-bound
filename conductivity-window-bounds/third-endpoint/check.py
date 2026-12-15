#!/usr/bin/env python3
"""Exact finite-template eliminations and separate small-case regressions."""
from collections import Counter
from itertools import product
from math import gcd


def need(ok, message):
    if not ok:
        raise ArithmeticError(message)


def c4_blocks(radius, sign):
    todo = set(product(range(-radius, radius+1), repeat=2)) - {(0, 0)}
    orbits = []
    while todo:
        i, j = min(todo)
        orbit = []
        for _ in range(4):
            orbit.append((i, j))
            todo.remove((i, j))
            i, j = -j, i
        orbits.append(orbit)
    for values in product((-1, 0, 1), repeat=len(orbits)+(sign == 1)):
        if not any(values):
            continue
        block = {(0, 0): values[-1] if sign == 1 else 0}
        for value, orbit in zip(values, orbits):
            for i, j in orbit:
                block[i, j] = value
                value *= sign
        yield block


def template(q):
    # Reduction of the exact cyclotomic evaluations; only excludes candidates.
    g = 2*q
    prime = 97
    z = next(r for r in range(2, prime) if pow(r, g, prime) == 1
             and all(pow(r, j, prime) != 1 for j in range(1, g)))
    need((z*z-z+1 if g == 6 else z**4-z*z+1) % prime == 0, "cyclotomic root")
    phase = [pow(z, i, prime) for i in range(g)]
    points = list(product(range(g), repeat=2))

    def support(block, parity):
        return sum(1 << (a*g+b) for a, b in points if (a+b) % 2 == parity
                   and sum(value*phase[(a*i+b*j) % g]
                           for (i, j), value in block.items()) % prime)

    def move(mask, x, y):
        return sum(1 << (((a+x) % g)*g+(b+y) % g) for a, b in points
                   if mask >> (a*g+b) & 1)

    pairs = disjoint = remaining = 0
    if q == 3:
        # Adding the same coarse frequency before reducing is necessary,
        # since these are the spectra of the full lifted pair.
        U = [(u, support(u, 1)) for u in c4_blocks(1, 1)]
        V = [(v, support(v, 1)) for v in c4_blocks(1, -1)]
        for (u, I), (v, J) in product(U, V):
            pairs += 1
            if I & J:
                continue
            disjoint += 1
            mark = {(i, j): a*a for (i, j), a in u.items()}
            mark.update({(q+i, j): a*a for (i, j), a in v.items()})
            E = support(mark, 0)
            if not any(move(I, x, y) & J for x, y in points if E >> (x*g+y) & 1):
                remaining += 1
        need((pairs, disjoint, remaining) == (208, 16, 0), "3x3 template")
    else:
        # With the proven horizontal shifts only the two support masks
        # matter; multiplicities are preserved by the Counters.
        U = Counter(support(u, 1) for u in c4_blocks(2, 1))
        V = Counter(support(v, 1) for v in c4_blocks(2, -1))
        for I, u_count in U.items():
            shifted = move(I, 2, 0) | move(I, -2, 0)
            for J, v_count in V.items():
                mult = u_count*v_count
                pairs += mult
                if not I & J:
                    disjoint += mult
                    if not shifted & J:
                        remaining += mult
        need((pairs, disjoint, remaining) == (1591408, 104, 0), "5x5 template")
    print(f"q={q}, root={z}: pairs={pairs}, disjoint={disjoint}, survivors={remaining}")


def geometry():
    # One axis: if t is close to 0 after folding, its lift and the lift of r
    # can be arbitrary. On the other axis choose both in [0,N).
    count = 0
    for N in range(1, 45):
        delta = N//4+1
        for t, r in product(range(2*N), repeat=2):
            if min(t % N, (-t) % N) >= delta:
                continue
            a = sorted([0, N, t, r]) + [2*N]
            need(max(y-x for x, y in zip(a, a[1:])) > N-delta, "marker lift")
            count += 1
    print(f"Marker geometry cases: {count}")


def cyclic():
    # Independent check of the cyclic lemma in small orders. It is enough
    # to test |I|=N/3: it forces its complement outside E+I to have exactly
    # N/3 elements. Translating I lets us include 0. Larger I would have to
    # yield the same forced complement on every such restriction.
    nodes = cases = 0
    for N in range(3, 37, 3):
        k = N//3
        orbits = {}
        for j in range(1, N):
            orbits.setdefault(gcd(j, N), []).append(j)
        for bits in product((0, 1), repeat=len(orbits)):
            E = [0] + [j for flag, orb in zip(bits, orbits.values()) if flag for j in orb]
            if not k <= len(E) <= 2*k or gcd(N, *E) != 1:
                continue
            shifts = [sum(1 << ((i+e) % N) for e in E) for i in range(N)]

            def visit(mask, chosen, start, left):
                nonlocal nodes, cases
                nodes += 1
                if mask.bit_count() > 2*k:
                    return
                if left == 0:
                    cases += 1
                    need(N % 6 == 0 and {x % 6 for x in E} == {0, 1, 5}, "image E")
                    need({x % 6 for x in chosen} in ({0, 1}, {0, 5}), "classes I")
                    need(mask.bit_count() == 2*k, "complement size")
                    J = {x % 6 for x in range(N) if not (mask >> x & 1)}
                    need(any(J == {x, (x+1) % 6} for x in range(6)), "classes J")
                    return
                for i in range(start, N-left+1):
                    visit(mask | shifts[i], chosen+[i], i+1, left-1)

            visit(shifts[0], [0], 1, k-1)
    need(cases > 0, "missing boundary examples")
    print(f"Cyclic regression: {nodes} nodes, {cases} qualifying choices")


if __name__ == "__main__":
    template(3)
    template(6)
    geometry()
    cyclic()
    print("PASS: two finite eliminations; other checks do not replace the group-theoretic proof.")
