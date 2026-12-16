"""Exhaust the support graph for two small mixed groups, and test a multiset."""
from itertools import product

if not __debug__:
    raise RuntimeError("do not disable assertions")


def basis(a, b):
    """DFT at all frequencies; one pair of integers for each Z[zeta_3] value."""
    twos, odds = range(1 << a), tuple(product(range(3), repeat=b))
    omegas = ((1, 0), (0, 1), (-1, -1))
    out = []
    for x, y in product(twos, odds):
        row = []
        for t, u in product(twos, odds):
            s = (-1)**((t & x).bit_count())
            w, z = omegas[sum(i*j for i, j in zip(y, u)) % 3]
            row.append((s*w, s*z))
        out.append(row)
    return out


def connected(coef, n):
    """Grow from the DC edge through rows sharing a nonzero column."""
    masks = [0]*(len(coef)//n)
    for j, (w, z) in enumerate(coef):
        if w or z:
            masks[j//n] |= 1 << (j % n)
    assert masks[0] & 1
    seen = 1
    while True:
        before = seen
        for row in masks:
            if row & seen:
                seen |= row
        if seen == before:
            return all(not row or (row & seen) for row in masks)


def sweep(a, b):
    mat = basis(a, b)
    n = len(mat)
    coef = [[0, 0] for _ in range(n)]
    # Visit all nonempty subsets in reflected Gray order.
    for i in range(1, 1 << n):
        j = (i & -i).bit_length()-1
        change = 1 if ((i ^ (i >> 1)) >> j) & 1 else -1
        for pair, (w, z) in zip(coef, mat[j]):
            pair[0] += change*w
            pair[1] += change*z
        assert connected(coef, 3**b)
    print("2-rank", a, "3-rank", b, "nonempty subsets", (1 << n)-1)


if __name__ == "__main__":
    sweep(2, 1)
    sweep(1, 2)
    f = (4, 1, 1, 0, 3, 3)
    freq = [(sum(x*u for x, (u, _) in zip(f, row)),
             sum(x*v for x, (_, v) in zip(f, row))) for row in zip(*basis(1, 1))]
    assert not connected(freq, 3)
    print("disconnected nonbinary control:", f)
