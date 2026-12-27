"""Exclude every optimum of the 21-site local problem from real tori."""
from collections import Counter, defaultdict
from itertools import product, combinations
from fractions import Fraction
from window21 import P, GROUP, KEYS, DIRECTIONS, act, offset, region, key, read, dual, TOTAL


def images(code):
    for g in GROUP:
        c = sum(((code >> P.index(act(g, p))) & 1) << i for i, p in enumerate(P))
        yield c
        yield c ^ ((1 << 21)-1)


def encode(w, shape):
    return tuple((w >> P.index(t)) & 1 for t in shape)


def column(code, side):
    # Full equality columns, using symmetry sums with integer coefficients.
    data = Counter({side: 1})
    for w in images(code):
        for d in DIRECTIONS:
            a = region(d)
            data[side, d, encode(w, a)] += 1
            data[side, d, encode(w, [offset(p, d) for p in a])] -= 1
        for p, q in combinations(P, 2):
            u, v = encode(w, (p, q))
            data[key(p, q)] += 1 if (u ^ v) == side else -1
    assert all(k in data for k in KEYS)
    return {k: v for k, v in data.items() if v}


def independent(equations):
    # Exact sparse row reduction in the space of 96 masses.
    basis = {}
    for row in equations:
        row = {k: Fraction(v) for k, v in row.items()}
        while row:
            i = min(row)
            p = row[i]
            if i not in basis:
                basis[i] = {k: v/p for k, v in row.items()}
                break
            for k, v in basis[i].items():
                u = row.get(k, 0)-p*v
                if u:
                    row[k] = u
                else:
                    row.pop(k, None)
    return len(basis)


def neighbors(words, direction):
    a = region(direction)
    t = [offset(p, direction) for p in a]
    left = defaultdict(list)
    for w in words:
        left[encode(w, a)].append(w)
    return {w: left[encode(w, t)] for w in words}


def excluded(low):
    orbit = {w: code for code in low for w in images(code)}
    right = neighbors(orbit, (1, 0))
    down = neighbors(orbit, (0, 1))
    strips = {(a, b, c) for a in orbit for b in right[a] for c in right[b]}
    upper, lower = set(), set()
    for row in strips:
        for nxt in product(*(down[x] for x in row)):
            if nxt in strips:
                upper.add(row)
                lower.add(nxt)
    centre = upper & lower
    print(len(orbit), "oriented low patches,", len(strips), "strips,", len(centre), "survive")
    return low - {orbit[b] for a, b, c in centre}


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    cert = read()
    tight = [set(), set()]
    dual(cert, tight)
    classes = [{min(images(w)) for w in group} for group in tight]
    assert [len(x) for x in classes] == [19, 77]
    assert all(set(w) <= t for w, t in zip(cert[-1], classes))
    omitted = excluded(classes[1])
    print("Impossible centre codes:", sorted(omitted))
    assert 29729 in omitted
    eq = defaultdict(dict)
    labels = [(side, c) for side, values in enumerate(classes) for c in sorted(values)]
    for j, (side, c) in enumerate(labels):
        for k, v in column(c, side).items():
            eq[k][j] = v
    rank = independent(eq.values())
    extra = {labels.index((1, 29729)): 1}
    assert rank == independent([*eq.values(), extra]) == 94
    print("Rank with and without indicator:", rank)
    mass = Fraction(cert[-1][1][29729], TOTAL)
    assert mass > 0
    print("Required mass of code 29729:", mass)


if __name__ == "__main__":
    main()
