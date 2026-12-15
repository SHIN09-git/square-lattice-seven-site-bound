"""Integer density envelopes and ternary microtiles for THEOREM.md."""
from collections import defaultdict
from itertools import product

M = 160


def density_bound(c):
    # If x=floor(Ma), bound Mb in both directions of (3).
    raw = [min(1 + (M-x)**7 // M**6,
               1 + max(b for b in range(M+1) if (M-b)**7 >= x*M**6))
           for x in range(M+1)]
    best = 0
    total = c*M//4 - c + 1
    for m in range(M//4, 3*M//4 + 1):
        f = [min(u, M-m) for u in raw[:m+1]]
        if c == 3:
            g = f
        elif c == 9:
            g = [0]*(3*m + 1)
            for x in range(m+1):
                for y in range(x+1):
                    g[x+2*y] = max(g[x+2*y], 2*f[x]+f[y])
            for j in range(len(g)-2, -1, -1):
                g[j] = max(g[j], g[j+1])
        else:
            raise ValueError(c)
        cap = len(g)-1
        for i in range(max(0, total-2*cap), min(cap, total)+1):
            for j in range(max(0, total-i-cap), min(cap, total-i)+1):
                best = max(best, g[i]+g[j]+g[total-i-j])
    print("classes", c, "upper", best, "threshold", c*M//4)
    assert best < c*M//4
    return best


def rotation_orbit(a, b):
    return {(a % 6, b % 6), (-b % 6, a % 6),
            (-a % 6, -b % 6), (b % 6, -a % 6)}


def microtiles():
    pts = list(product(range(3), repeat=2))
    verts = [(a, b) for a, b in product(range(6), repeat=2) if (a+b) % 2]
    orbits = sorted({min(rotation_orbit(a, b)) for a, b in verts})
    assert (len(verts), len(orbits)) == (18, 5)
    # Powers of a primitive sixth root in the basis (1, z).
    phase = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
    rows = []
    for a, b in orbits:
        # Opposite frequencies are conjugate for real coefficients.
        rows.append([col for u, v in ((a, b), (-b, a))
                     for col in zip(*(phase[(u*x+v*y) % 6] for x, y in pts))])

    d = defaultdict(set)
    for tile in product((-1, 0, 1), repeat=9):
        if not any(tile):
            continue
        mask = 0
        for k, matrix in enumerate(rows):
            if any(sum(v*c for v, c in zip(tile, row)) for row in matrix):
                mask |= 1 << k
        assert mask
        d[mask].add(sum(1 << i for i, x in enumerate(tile) if x))

    # Permit supersets of each tile mask: the entire array may use many tiles.
    supp, occ = {}, {}
    for k in range(1, 1 << len(orbits)):
        supp[k] = set().union(*(rotation_orbit(*ab)
                               for i, ab in enumerate(orbits) if k >> i & 1))
        occ[k] = set().union(*(v for i, v in d.items() if (i | k) == k))
    even = set(product(range(0, 6, 2), repeat=2))
    pairs = survivors = 0
    full = (1 << len(pts)) - 1
    for k, h in product(supp, repeat=2):
        if (k & h) or not occ[k] or not occ[h]:
            continue
        pairs += 1
        diffs = {((a-u) % 6, (b-v) % 6)
                 for a, b in supp[h] for u, v in supp[k]}
        assert even - diffs == {(0, 0)}
        if ((full in occ[k] and full in occ[h])
                or any((full ^ a) in occ[h] for a in occ[k])):
            survivors += 1
    print("masks", len(d), "ordered pairs", pairs, "survivors", survivors)
    assert (len(d), pairs, survivors) == (16, 14, 0)


if __name__ == "__main__":
    assert __debug__, "do not use -O"
    assert [density_bound(c) for c in (3, 9)] == [115, 345]
    microtiles()
