"""Deterministic tests. Only the histograms, L,s,k and mask names/words enter restore."""
from collections import Counter
from itertools import combinations, product
from random import Random

from cuts import admissible, compact, direct, greedy
from decoder import measure, restore


def need(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def orbits(L, a):
    seen = set()
    parts = []
    for x, y in product(range(L), repeat=2):
        if (x, y) in seen:
            continue
        block = set()
        for _ in range(4):
            block.add((x, y))
            x, y = (a[0]-y) % L, (a[1]+x) % L
        seen.update(block)
        parts.append(sorted(y*L+x for x, y in block))
    return parts


def paint(L, parts, colors):
    f = [None]*L**2
    for block, a in zip(parts, colors):
        for i in block:
            f[i] = a
    return tuple(f)


def translated(a, b, L):
    return any(all(a[y*L+x] == b[((y+j) % L)*L+(x+i) % L]
                   for x, y in product(range(L), repeat=2))
               for i, j in product(range(L), repeat=2))


def test(f, L, s, k, rng, family=None):
    decks = measure(f, L, s, k, family)
    # Erase any hint from insertion order, separately for each observation.
    scrambled = []
    for a in decks:
        entries = list(a.items())
        rng.shuffle(entries)
        scrambled.append(Counter(dict(entries)))
    g = restore(scrambled, L, s, k, family)
    need(translated(f, g, L), ("decode", L, s, k, f, g))
    need(measure(g, L, s, k, family) == decks, "re-encode")


def exhaust():
    rng, total = Random(1201), 0
    for L, k in ((2, 4), (4, 4), (6, 2)):
        for a in ((0, 0), (1, 0)):
            parts = orbits(L, a)
            for colors in product(range(k), repeat=len(parts)):
                f = paint(L, parts, colors)
                test(f, L, (5*L+7)//8, k, rng)
                total += 1
    need(total == 6980, total)
    print("all orbit assignments for two center types:", total)


def random_tests():
    rng, total = Random(2013), 0
    for L in (4, 6, 8, 10, 12, 16, 18, 20, 24):
        for k in (2, 3, 5, 8, 16, 31):
            a = (rng.randrange(L), rng.randrange(L))
            parts = orbits(L, a)
            f = paint(L, parts, [rng.randrange(k) for _ in parts])
            for s in sorted({(5*L+7)//8, rng.randint((5*L+7)//8, L)}):
                test(f, L, s, k, rng, compact(k))
                total += 1
            # Lift a smaller pattern to include extra periods.
            b = L//2
            tile = orbits(b, (1, 0))
            h = paint(b, tile, [rng.randrange(k) for _ in tile])
            f = tuple(h[(y % b)*b+x % b] for y in range(L) for x in range(L))
            test(f, L, (5*L+7)//8, k, rng)
            total += 1
    print("seeded random, odd factors and periodic lifts:", total)


def words():
    for k in (2, 3, 4, 7, 11, 16, 23, 32, 64, 127):
        c, names = direct(k)
        b = (k-1).bit_length()
        need(len(names) == b*b and admissible(c), "direct")
    sizes = []
    for i in range(1, 11):
        k = 1 << i
        linear, _ = greedy(k)
        # Linear masks: nonzero words are exactly the edge differences.
        need(len(set(linear)) == k and all(a & b for a, b in combinations(linear[1:], 2)),
             "linear intersection")
        c, names = compact(k)
        need(len({a ^ b for a, b in combinations(c, 2)}) == k*(k-1)//2,
             "cubic differences")
        if k <= 128:
            need(admissible(c), "full compact check")
        sizes.append(len(names))
    need(sizes == [1, 4, 9, 13, 18, 22, 28, 33, 37, 42], sizes)
    print("compact sizes for powers of two 2,...,1024:", sizes)


def cause(c):
    pairs = list(combinations(range(len(c)), 2))
    diffs = [c[i] ^ c[j] for i, j in pairs]
    for i, x in enumerate(diffs):
        for j in range(i+1):
            if not x & diffs[j]:
                return "disjoint", pairs[i]+pairs[j]
    for i, j in combinations(range(len(pairs)), 2):
        if diffs[i] == diffs[j]:
            return "repeat", pairs[i]+pairs[j]
    return "ok", ()


def witness(L, kind, edge):
    n = L//2
    o = {(1, 0), (0, 1), (L-1, 0), (0, L-1)}
    u = {((x+n) % L, (y+n) % L) for x, y in o}
    if kind == "disjoint":
        a, b, c, d = edge
        f = [a]*(L*L)
        f[0], f[n*L+n] = a, b
        for x, y in o:
            f[y*L+x] = c
        for x, y in u:
            f[y*L+x] = d
        g = f.copy()
        g[0], g[n*L+n] = b, a
        return tuple(f), tuple(g)
    need(kind == "repeat" and len(set(edge)) == 4, "four labels needed")
    v = {(n+1, 0), (0, n+1), (n-1, 0), (0, n-1)}
    w = {((x+n) % L, (y+n) % L) for x, y in v}
    need(len(o | u | v | w) == 16, "four orbits")
    return tuple(tuple(edge[int((x, y) in o | v) + 2*int((x, y) in B)]
                       for y in range(L) for x in range(L)) for B in (o | u, v | w))


def all_small():
    rng = Random(403)
    tested = 0
    for k in range(2, 6):
        valid, bad = Counter(), Counter()
        # All independent nonconstant cuts up to complement: fix last label to zero.
        n = (1 << (k-1))-1
        for which in range(1 << n):
            names = tuple(i+1 for i in range(n) if (which >> i) & 1)
            c = tuple(sum(((m >> a) & 1) << i for i, m in enumerate(names))
                      for a in range(k))
            fam = (c, names)
            kind, edge = cause(c)
            need(admissible(c) == (kind == "ok"), "two independent cut tests")
            if kind == "ok":
                valid[len(names)] += 1
                if k == 4:
                    for L in (4, 6, 8, 10):
                        parts = orbits(L, (0, 0))
                        f = paint(L, parts, [rng.randrange(k) for _ in parts])
                        test(f, L, (5*L+7)//8, k, rng, fam)
            else:
                bad[kind] += 1
                if k == 4:
                    for L in (6, 8, 10, 12):
                        f, g = witness(L, kind, edge)
                        for h in (f, g):
                            need(all(len({h[i] for i in b}) == 1
                                     for b in orbits(L, (0, 0))), "rotation")
                        need(not translated(f, g, L), "witness translation")
                        for j in range(len(names)):
                            x = [(c[v] >> j) & 1 for v in f]
                            y = [(c[v] >> j) & 1 for v in g]
                            need(translated(x, y, L), "witness mask shift")
                        need(measure(f, L, L, k, fam) == measure(g, L, L, k, fam),
                             "witness full decks")
                        tested += 1
        need(min(valid) == [0, 0, 1, 3, 4, 6][k], "small minima")
        if k == 4:
            need(valid == {4: 4, 5: 6, 6: 7, 7: 1} and bad == {"disjoint": 109,
                 "repeat": 1}, "four-label split")
        print(k, "phases: valid families by size", dict(sorted(valid.items())),
              "invalid", dict(sorted(bad.items())))
    print("explicit counterexample tests:", tested)


def bad_data():
    L, s, k = 8, 5, 4
    a = measure([0]*64, L, s, k)
    b = measure([3]*64, L, s, k)
    a[0] = b[0]
    try:
        restore(a, L, s, k)
    except ValueError:
        print("inconsistent individually feasible decks: rejected")
    else:
        raise ArithmeticError("accepted conflicting observations")


if __name__ == "__main__":
    words()
    all_small()
    bad_data()
    exhaust()
    random_tests()
    print("PASS")
