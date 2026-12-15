#!/usr/bin/env python3
"""Dyadic endpoint: exact finite steps plus independent small-size regressions."""
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations, combinations_with_replacement, product


def need(ok, message):
    if not ok:
        raise ArithmeticError(message)


def rref(rows):
    a = [list(map(Q, row)) for row in rows if any(row)]
    piv = []
    if not a:
        return a, piv
    for j in range(len(a[0])):
        k = len(piv)
        r = next((i for i in range(k, len(a)) if a[i][j]), None)
        if r is None:
            continue
        a[k], a[r] = a[r], a[k]
        pivot = a[k][j]
        a[k] = [z/pivot for z in a[k]]
        for i, row in enumerate(a):
            if i != k and row[j]:
                a[i] = [v-row[j]*w for v, w in zip(row, a[k])]
        piv.append(j)
    return a[:len(piv)], piv


def eval8(pts, a, b):
    # Coordinates in 1, z, z^2, z^3 with Phi_8(z)=z^4+1=0.
    parts = [[0]*len(pts) for _ in range(4)]
    for j, (x, y) in enumerate(pts):
        e = (a*x+b*y) % 8
        parts[e % 4][j] = 1 if e < 4 else -1
    return parts


def spectrum(arr):
    pts = list(arr)
    values = list(arr.values())
    return {(a, b) for a, b in product(range(8), repeat=2) if (a+b) % 2
            and any(sum(x*y for x, y in zip(row, values)) for row in eval8(pts, a, b))}


def slope_classes():
    pts = list(product(range(4), repeat=2))
    for K, expected in [((0, 1), {0}), ((2, 3), {2}), ((0, 3), {0}), ((1, 2), {2})]:
        A = {(a, 2*a*k % 8) for k in K for a in range(1, 8, 2)}
        A |= {((-b) % 8, a) for a, b in A}
        rows = [row for a, b in product(range(8), repeat=2) if (a+b) % 2 and (a, b) not in A
                for row in eval8(pts, a, b)]
        matrix, piv = rref(rows)
        free = [j for j in range(16) if j not in piv]
        need(len(free) == 2, "coarse kernel dimension")
        classes = set()
        count = 0
        for signs in product((-1, 0, 1), repeat=len(free)):
            values = [0]*16
            for j, v in zip(free, signs):
                values[j] = v
            for row, i in zip(matrix, piv):
                values[i] = -sum(row[j]*values[j] for j in free)
            if not any(values) or any(v not in (-1, 0, 1) for v in values):
                continue
            spec = spectrum(dict(zip(pts, values)))
            need(spec <= A, "forbidden frequency")
            classes |= {(a*(b//2)) % 4 for a, b in spec if a % 2}
            count += 1
        need(classes == expected, "unexpected partition")
        print(f"Allowed slopes {K}: nonzero ternary arrays={count}, actual={sorted(classes)}")


def character(point, subset):
    return (-1)**((point & subset).bit_count())


def mixed_rank():
    # Bits numbered 0..3; bit 3 fixed to 0, modulo global complement.
    X = [0, 1, 3, 7]
    A = [i for i in range(16) if i.bit_count() == 2]
    counts = Counter()
    for Y in combinations(range(8), 5):
        rows = [[(character(x, a)-character(X[0], a)) *
                 (character(y, 15-a)-character(Y[0], 15-a)) for a in A]
                for x, y in product(X[1:], Y[1:])]
        counts[len(rref(rows)[1])] += 1
    need(counts == {6: 56}, "Walsh rank")
    print("Mixed Walsh restrictions: 56/56 full rank.")


def coarse_templates():
    tests = [((0, 0), (0, 0), (0, 1), (1, 0)),
             ((0, 0), (1, 1), (0, 1), (1, 0)),
             ((0, 0), (2, 2), (0, 2), (2, 0))]

    def moments(u, v, sign):
        f = {(x, y): 0 for x, y in product(range(8), repeat=2)}
        for (x, y), val in u.items():
            f[x, y] = sign*val
            f[x+4, y+4] = -sign*val
            f[x+4, y] = v[x, y]
            f[x, y+4] = -v[x, y]
        R = {(x, y): val-f[(x+4) % 8, y] for (x, y), val in f.items()}
        S = {(x, y): val+f[(x+4) % 8, y] for (x, y), val in f.items()}
        def average(t):
            total = 0
            for x, y in f:
                m = 1
                for block, (i, j) in zip([R, R, S, S], t):
                    m *= block[(x+i) % 8, (y+j) % 8]
                total += m
            return total
        return [average(t) for t in tests]

    for d in (3, 4):
        todo = set(product(range(d), repeat=2))
        if d == 3:
            todo.remove((1, 1))
        orbits = []
        while todo:
            x, y = min(todo)
            orbit = []
            for _ in range(4):
                orbit.append((x, y))
                todo.remove((x, y))
                x, y = d-1-y, x
            orbits.append(orbit)
        count = disjoint = survivors = 0
        choices = [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]
        for values in product(choices, repeat=len(orbits)):
            if all(pair == (0, 0) for pair in values):
                continue
            count += 1
            u, v = {}, {}
            for orbit, (a, b) in zip(orbits, values):
                for pos in orbit:
                    u[pos], v[pos] = a, b
                    b = -b
            if spectrum(u) & spectrum(v):
                continue
            disjoint += 1
            if moments(u, v, 1) == moments(u, v, -1):
                survivors += 1
        need((count, disjoint, survivors) == ((24, 4, 0) if d == 3 else (624, 28, 0)),
             "coarse arrays")
        print(f"{d}x{d}: pairs={count}, disjoint={disjoint}, survivors={survivors}")


def geometry_regression():
    count = holes = 0
    for q in (1, 2, 4, 8):
        N = 4*q
        for rest in combinations_with_replacement(range(N), 3):
            z = (0,) + rest
            seen = []
            for bits in range(8):
                t = sorted(x+N*((bits >> i) & 1) for i, x in enumerate(z))
                if max(y-x for x, y in zip(t, t[1:]+[t[0]+2*N])) > 3*q:
                    seen.append(bits)
            if len(seen) < 5:
                need(z == (0, q, 2*q, 3*q) and seen == [0, 1, 3, 7], "uniform cuts")
                holes += 1
            count += 1
    print(f"Folded quadruples: {count}, four visible: {holes}.")


def connectivity_regression():
    count = 0
    for L in (8, 16):
        N = L//2
        for mask in range(1, (1 << N)-1):
            def color(x):
                a, b = x
                if b % 2:
                    a, b = b, -a
                return mask >> ((b//2)*pow(a, -1, N) % N) & 1
            U = [(a, b) for a in range(1, L, 2) for b in range(0, L, 2)]
            edges = {z: set() for z in product(range(L), repeat=2) if sum(z) % 2}
            def rot(z):
                return (-z[1] % L, z[0])
            def mul(k, z):
                return (k*z[0] % L, k*z[1] % L)
            for x in U:
                if not color(x):
                    continue
                a, b = x
                inv = pow(a*a+b*b, -1, L)
                for v in U:
                    if color(v):
                        continue
                    i, j = v
                    s, t = inv*(a*i+b*j) % L, inv*(a*j-b*i) % L
                    group = [v, mul(-s, x), mul(-1, rot(x)), mul(1-t, rot(x))]
                    need(all(sum(row) % L == 0 for row in zip(*group)), "sum")
                    need(sum(map(color, group)) == 3, "sign")
                    for _ in range(2):
                        for z in group:
                            edges[z].update(group)
                        group = list(map(rot, group))
            seen, fringe = set(), {(1, 0)}
            while fringe:
                v = fringe.pop()
                seen.add(v)
                fringe.update(edges[v]-seen)
            need(len(seen) == len(edges), "frequency graph")
            count += 1
    print(f"Connectivity regression: {count} nonconstant slope colorings.")


if __name__ == "__main__":
    slope_classes()
    mixed_rank()
    coarse_templates()
    geometry_regression()
    connectivity_regression()
    print("PASS: finite certificate steps plus small-order regressions.")
