"""Balanced C4 examples, checking rotation, composition and exact exchanges."""
from fractions import Fraction
from itertools import product

if not __debug__:
    raise RuntimeError("assertions required")


# The signed coordinate to use, multiplier of A, and constant on the zeros.
RULE = {(1, 0): ('-y', 1, -1),
        (1, 1): ('-y', 1, 1),
        (1, 2): ('-y', 1, 1),
        (2, 0): ('y', -1, -1),
        (2, 1): ('y', -1, -1),
        (2, 2): ('-x', -1, 1)}


def sign(i):
    return 1-2*(i % 2)


def centres(q):
    length = max(1, q//8)
    a = [4*(2*i-length+1) for i in range(length)]
    return list(product(a, repeat=2))


def mask(p):
    r = p//3
    A = [0]*p
    for i in range(1, r+1):
        A[i] = 1
    if r % 2:
        A[0] = -1
    for i in range(r+1, r+1+r//2):
        A[i] = A[-i] = -1
    assert sum(A) == 0 and sum(s for j, s in enumerate(A) if not A[-j]) == r
    return A


def special_rows(q):
    out = {}
    for i, j in centres(q):
        for (a, b), (tag, k, w) in RULE.items():
            # The canonical form h has the indicated signed axis.
            c, d = {'-y': (0, -1), 'y': (0, 1), '-x': (-1, 0)}[tag]
            for _ in range(4):
                key = ((a+i) % q, (b+j) % q)
                assert key not in out
                out[key] = (i, j, a, b, c, d, k, w)
                a, b, c, d = -b, a, -d, c
    return out


def image(p, q, side):
    L = 2*p*q
    special, A = special_rows(q), mask(p)

    def spin(x, y):
        r = (x % q, y % q)
        if r not in special:
            return sign(x+y+side)
        i, j, a, b, c, d, k, w = special[r]
        h = c*(x-i)+d*(y-j)
        rem = c*a+d*b
        assert (h-rem) % q == 0
        z = A[(h-rem)//q % p]
        return k*sign(h)*z if z else w
    return [[spin(x, y) for y in range(L)] for x in range(L)]


def eighteen(side):
    def spin(x, y):
        if x % 3 == y % 3 == 0:
            return sign(x+y+side)
        while (x % 3, y % 3) not in ((0, 1), (1, 1)):
            x, y = -y, x
        h = -x if x % 3 == 0 else -y
        v = h//3 % 3
        if v == 0:
            return 1 if x % 3 == 0 else -1
        return sign(h)*(1 if v == 1 else -1)
    return [[spin(x, y) for y in range(18)] for x in range(18)]


def exchange(grid):
    L = len(grid)
    assert sum(map(sum, grid)) == 0
    assert all(grid[x][y] == grid[-y][x] for x, y in product(range(L), repeat=2))
    assert all(z in (-1, 1) for row in grid for z in row)
    d = [[(z != grid[x-1][y])+(z != grid[(x+1) % L][y])+
          (z != row[y-1])+(z != row[(y+1) % L])
          for y, z in enumerate(row)] for x, row in enumerate(grid)]
    a = sum(z != grid[x-1][y] and d[x][y]+d[x-1][y] >= 6
            for x, row in enumerate(grid) for y, z in enumerate(row))
    b = sum(z != row[y-1] and d[x][y]+d[x][y-1] >= 6
            for x, row in enumerate(grid) for y, z in enumerate(row))
    assert a == b
    return a+b


def check(p, q, expected):
    L = 2*p*q
    pair = [eighteen(c) if q == 3 else image(p, q, c) for c in (0, 1)]
    a, b = map(exchange, pair)
    gap = Fraction(abs(a-b), 2*L*L)
    print(p, q, L, a, b, a-b, gap)
    assert a-b == expected and gap > Fraction(1, 500)


if __name__ == "__main__":
    check(3, 3, 12)
    for p in (3, 5):
        check(p, 5, -32)
    for p in (3, 5, 7):
        check(p, 7, -68*(p//3)**2)
    for p, q in ((3, 9), (3, 11), (5, 13), (3, 15), (11, 17),
                 (3, 27), (5, 35), (7, 49)):
        check(p, q, -68*(p//3)**2*(q//8)**2)
