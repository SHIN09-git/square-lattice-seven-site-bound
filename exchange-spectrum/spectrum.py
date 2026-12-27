"""All seven energy bins, examples with a common observation and maximal rank."""
from itertools import product
from math import comb, prod

# For a bond from (1,0) to (2,0); the leftmost exterior (0,0)
# belongs to a vertical moving column. The rightmost is always sign z_1.
TOP = ((1, -1), (1, 1), (2, -1), (2, 1))
CHANGE = (6, 4, 2, 0, -2, -4, -6)
EXPECTED = {
    2: (0, 0, 2, -4, 2, 0, 0),
    3: (0, -1, 3, -3, 1, 0, 0),
    4: (1, -4, 7, -8, 7, -4, 1),
    5: (1, -5, 10, -10, 5, -1, 0),
    6: (2, -12, 30, -40, 30, -12, 2),
}


def positions(s):
    return [(3, 0), (1, 0)] + ([(2, 0)] if s % 2 == 0 else []) + list(TOP[:s-2])


def delta(s):
    pos = positions(s) + [(0, 0)]
    assert len(pos) == 2*(s//2 + 1)
    v = [0]*7
    for signs in product((1, -1), repeat=len(pos)):
        x = dict(zip(pos, signs))
        a, b = x[(1, 0)], x.get((2, 0), 1)
        if a == b:
            continue
        j = sum(x.get(p, 1) != c for p, c in
                zip([(0, 0), *TOP, (3, 0)], [a]*3+[b]*3))
        v[j] += prod(signs)
    return tuple(v)


def check():
    for s in range(2, 7):
        v = delta(s)
        assert v == EXPECTED[s]
        cols = [sum(q*g**j for q, g in zip(v, CHANGE)) for j in range(7)]
        assert all(x == 0 for x in cols[:s]) and cols[s] != 0
        print(s, v, "first changed power sum:", cols[s])
    # The all-eight spin product is (-1)^j on unlike bonds.
    full = [2*(-1)**j * comb(6, j) for j in range(7)]
    assert tuple(full) == EXPECTED[6]
    assert sum(full[4:]) == 20
    for k in (2, 4, 6):
        total = sum(2**(len(positions(s))-2) for s in range(k, 7))
        print(k, "or", k+1, "observed,", total, "lanes,", 2**(7-k), "different spectra")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    check()
