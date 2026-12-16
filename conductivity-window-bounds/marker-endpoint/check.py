"""Independent finite regressions, Python 3.10+ standard library."""
from itertools import combinations, product


def require(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def visible(xs, length, s):
    xs = sorted(set(a % length for a in xs))
    return max(y-x for x, y in zip(xs, xs[1:]+[xs[0]+length])) > length-s


def geometry():
    count = 0
    for q in range(1, 17):
        n = 4*q
        for a, b in product(range(2*n), repeat=2):
            if min(a % n, n-a % n) < q:
                require(visible([0, n, a, b], 2*n, 5*q), ("gap", q, a, b))
            if a < n and b < n:
                require(visible([0, n, a, b], 2*n, 5*q), ("fundamental", q, a, b))
            count += 1
        support = set(range(q, 3*q+1))
        require(support & {(x+2*q) % n for x in support} == {q, 3*q},
                ("endpoints", q))
    print("one-axis placements:", count)


def shared():
    # Simulate a shared even coordinate. Odd frequencies are 1+2i;
    # negate by i -> -1-i. At an even 2j reverse by j -> -j.
    count = 0
    for q in range(1, 4):
        n = 4*q
        labels = set(range(n))
        for d in (1, 2, 3):
            if n % d:
                continue
            for aa in combinations(range(n), n//2):
                a = set(aa)
                if {(i+d) % n for i in a} != a:
                    continue
                require(d == 2, ("subgroup", q, d, a))
                require({(-i-1) % n for i in a} == labels-a, ("negate", q, a))
                for j in labels:
                    for parity in range(2):
                        # Any of the two candidate partitions at an odd
                        # coordinate must put even labels j, -j together.
                        require((j % 2 == parity) == ((-j) % n % 2 == parity),
                                ("flip", q, j))
                        count += 1
    print("common-coordinate sign checks:", count)


def ratios(dims):
    # Unit amplitudes are modeled by nonzero residues mod 5, normalized
    # at zero. Test the translation identity for two groups of order 4.
    group = list(product(*(range(d) for d in dims)))
    ij = [[group.index(tuple((a+b) % d for a, b, d in zip(x, y, dims)))
           for y in group] for x in group]
    arrays = [(1,)+t for t in product(range(1, 5), repeat=3)]
    count = 0
    for a, b in product(arrays, repeat=2):
        invariant = all((a[x]*b[ij[y][t]]-a[ij[x][t]]*b[y]) % 5 == 0
                        for t, x, y in product(range(4), repeat=3))
        if invariant:
            count += 1
            require(a == b and all(a[x]*a[y] % 5 == a[ij[x][y]]
                                   for x, y in product(range(4), repeat=2)),
                    ("ratio", dims, a, b))
    require(count == 4, ("characters", dims))
    print("ratio group", dims, "tested", len(arrays)**2, "common characters", count)


def phases():
    count = 0
    for length in (2, 4, 8, 16, 32):
        half = length//2
        for x, y in product(range(length), repeat=2):
            if (x+y) % 2 == 0:
                continue
            sols = [(a, b) for a, b in product(range(length), repeat=2)
                    if (x*a+y*b) % length == (-y*a+x*b) % length == half]
            require(sols == [(half, half)], ("basis", length, x, y))
            count += 1
    print("two-primary tests:", count)


if __name__ == "__main__":
    geometry()
    shared()
    ratios((2, 2))
    ratios((4,))
    phases()
    print("PASS")
