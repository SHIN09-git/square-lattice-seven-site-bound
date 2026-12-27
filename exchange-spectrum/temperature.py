"""Exact noisy three-temperature design and three compatible 4x4 cells."""
from itertools import product
from math import prod

# Index 0 denotes z_1; index 5 denotes z_6.
COLOR = ((0, 2, 5, 7), (3, 4, 6, 1), (5, 7, 0, 2), (6, 1, 3, 4))
LABELS = ((0, 1, 2, 3, 4, 5, 3, 3),
          (0, 0, 1, 2, 3, 1, 4, 5),
          (0, 1, 2, 3, 4, 4, 5, 4))
NEG = ((), (5,), (7,))
ORIENT = (1, 1, -1)
COLUMNS = ((2, -6, 12, -28, 42, -30, 8),
           (1, 4, -18, 12, 17, -24, 8),
           (3, -10, 18, -32, 43, -30, 8))


def value(s, z, x, y):
    color = COLOR[y % 4][x % 4]
    return z[LABELS[s][color]] * (-1 if color in NEG[s] else 1)


def spectra():
    for i in range(3):
        diff = [0]*7
        for signs in product((-1, 1), repeat=5):
            for side in (1, -1):
                z = [*signs, side*ORIENT[i]*prod(signs)]
                def spin(x, y):
                    return value(i, z, x, y)
                def degree(x, y):
                    return sum(spin(x, y) != spin(x+dx, y+dy)
                               for dx, dy in ((0, 1), (1, 0), (0, -1), (-1, 0)))
                for x, y in product(range(4), repeat=2):
                    for a, b in ((x+1, y), (x, y+1)):
                        if spin(x, y) != spin(a, b):
                            diff[degree(x, y)+degree(a, b)-2] += side
        assert diff == [8*c for c in COLUMNS[i]]
        print("Signed histogram over 1024:", diff)


def optimal():
    import sympy as s
    q, z = s.symbols("q z")
    root = s.sqrt(3)
    nodes = [0, 2-root, 3*(2-root)]
    D = s.Matrix([1-q**3, 1-q**2, 1-q])
    M = s.Matrix([list(D.subs(q, node)) for node in nodes])
    target = s.Matrix([19, 9, 3])
    weights = s.simplify(M.T.inv()*target)
    assert weights == s.Matrix([(31+16*root)/3, -25-14*root, (149+86*root)/3])
    norm = 85+48*root
    assert s.simplify(weights[0]-weights[1]+weights[2]-norm) == 0
    assert s.expand(1-(3*z-4*z**3)**2 - (1-z**2)*(1-4*z**2)**2) == 0
    P = s.expand((3*z-4*z**3).subs(z, (1+root/2)*q-1))
    assert [s.simplify(P.subs(q, n)) for n in nodes] == [1, -1, 1]
    assert s.simplify(P.subs(q, 1)) == 0
    u = s.Matrix([-P.coeff(q, j) for j in (3, 2, 1)])
    assert s.expand(D.dot(u)-P) == 0 and s.simplify(target.dot(u)-norm) == 0
    B = s.Matrix(COLUMNS).T/128
    for m in range(4):
        assert s.Matrix([[int((3-j)**m) for j in range(7)]])*B == s.zeros(1, 3)
    beta = s.simplify(B[:3, :].inv()*u)
    assert beta == s.Matrix([240+120*root, 368+216*root, 272+168*root])
    assert s.simplify(sum((B*beta)[4:])-norm) == 0
    limit = 1/(2*sum(beta))
    print("Nodes:", nodes, "weights:", list(weights))
    print("C =", norm, "noise range up to", limit, float(limit))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    spectra()
    optimal()
