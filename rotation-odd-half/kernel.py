"""The 9x9 integer local kernel for the C4 cluster; no numerical FFT."""
from itertools import product

if not __debug__:
    raise RuntimeError("assertions required")

STATES = list(product((-1, 0, 1), repeat=2))
# Independently encode the canonical table: 0 -> -y, 1 -> y, 2 -> -x.
RULE = {(1, 0): (0, 1, -1), (1, 1): (0, 1, 1), (1, 2): (0, 1, 1),
        (2, 0): (1, -1, -1), (2, 1): (1, -1, -1), (2, 2): (2, -1, 1)}


def spin(u, v, X, Y, side, x, y):
    if not max(abs(x), abs(y)) or max(abs(x), abs(y)) > 2:
        return X*Y*(1-2*((x+y+side) % 2))
    h, l = u
    f, g = v
    while (x, y) not in RULE:
        x, y = -y, x
        X, Y = Y, X
        h, l, f, g = g, f, h, l
    t, d, b = RULE[x, y]
    val = (g, f, l)[t]
    carrier = (Y, Y, X)[t]*(1-2*((y if t != 2 else x) % 2))
    return d*carrier*val if val else b


def falls(values):
    a, b, *r = values
    old = (a != b)+sum(a != w for w in r[:3])+sum(b != w for w in r[3:])
    new = (b != a)+sum(b != w for w in r[:3])+sum(a != w for w in r[3:])
    return int(new < old)


H = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))
V = tuple((j, i) for i, j in H)
POSITIONS = [[(x+i, y+j) for i, j in t]
             for x, y, t in product(range(-4, 5), range(-4, 5), (H, V))
             if any(0 < max(abs(x+i), abs(y+j)) <= 2 for i, j in t)]


def entry(u, v):
    return sum((1-2*c)*falls([spin(u, v, X, Y, c, x, y) for x, y in s])
               for X, Y, c, s in product((-1, 1), (-1, 1), (0, 1), POSITIONS))


def P(a):
    x, y = a
    return x*int(x == y)


def Q(a):
    x, y = a
    return x*int(y == 0)+y*int(x == 0)


if __name__ == "__main__":
    assert len(POSITIONS) == 104
    matrix = {(u, v): entry(u, v) for u, v in product(STATES, repeat=2)}
    for u, v in matrix:
        average4 = sum(matrix[a, b] for a in (u, u[::-1]) for b in (v, v[::-1]))
        assert average4 == 4*(-5*(P(u)*Q(v)+Q(u)*P(v))-22*Q(u)*Q(v))
    print("exchange stencils / ordered state pairs", len(POSITIONS), len(matrix))
    print("difference per cluster / r^2", -5*(-1*2+2*(-1))-22*2*2)
