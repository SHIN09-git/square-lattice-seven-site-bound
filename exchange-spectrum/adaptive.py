"""Exact bounds for two adaptive queries. SymPy and a separate finite NumPy example."""
from itertools import product
from math import prod
from temperature import LABELS, COLOR, ORIENT, COLUMNS, value


def schema():
    import sympy as s
    a, b, q = s.symbols("a b q")
    B = s.Matrix(COLUMNS).T[:3, :]/128
    D = s.Matrix([1-q**3, 1-q**2, 1-q])
    goal = s.Matrix([19, 9, 3])
    u = s.Matrix([1, -1-a-b, a+b+a*b])
    norm = 10-6*(a+b)+3*a*b
    assert s.expand(D.dot(u)-(1-q)*(q-a)*(q-b)) == 0
    assert s.expand(goal.dot(u)-norm) == 0
    # Two measurements: certify the four extra template vectors by enumeration.
    extra = [(0, 1, 2, 3, 4, 5, 5, 5), LABELS[0],
             (0, 0, 1, 2, 3, 4, 5, 1), (0, 1, 2, 3, 0, 1, 4, 5)]
    matrix = []
    for r, labels in enumerate(extra):
        tally = [0]*7
        for x in product((-1, 1), repeat=6):
            def site(i, j):
                c = COLOR[j % 4][i % 4]
                return x[labels[c]] * (-1 if r == 0 and c == 7 else 1)
            for i, j in product(range(4), repeat=2):
                for dx, dy in ((1, 0), (0, 1)):
                    v = site(i, j)
                    w = site(i+dx, j+dy)
                    if v == w:
                        continue
                    field = sum(site(i+h, j+k)-site(i+dx+h, j+dy+k)
                                for h, k in ((1, 0), (-1, 0), (0, 1), (0, -1)))
                    change = v*field+2
                    assert -6 <= change <= 6 and change % 2 == 0
                    tally[3-change//2] += prod(x)
        matrix.append(tally)
    E = s.Matrix(matrix).T/1024
    assert E[:3, :]*128 == s.Matrix([[-2, 2, -2, 0], [14, -6, 0, 8], [-36, 12, 12, -24]])
    coeff = s.Matrix([[-1, -1, -1], [1, s.Rational(2, 3), -1],
                      [0, -s.Rational(10, 3), -20], [2, -s.Rational(1, 4), -14]])*s.Rational(16, 5)
    for j, k in product((0, 1), repeat=2):
        h = norm.subs({a: j, b: k})
        full = E*coeff[:, j+k]
        assert h >= 1 and full[:3, :] == u.subs({a: j, b: k})/h
        assert sum(full[4:]) == 1
    budget = sum(max(map(abs, coeff[i, :])) for i in range(4))
    assert 1/(2*budget) == s.Rational(5, 1152)
    # One measurement. The ratio lies in [1/2,6/7] by two elementary quadratics.
    numer, den = 8-4*q+2*q*q, 13-5*q-q*q
    assert s.expand(2*numer-den) == 3-3*q+5*q*q
    assert s.expand(6*den-7*numer+2*(q-1)*(10*q+11)) == 0
    rho = numer/den
    one = s.Matrix([128, 128*rho, 0])/(20+rho)
    assert s.simplify(D.dot(B*one)) == 0 and s.simplify(goal.dot(B*one)) == 1
    assert s.Rational(256, 41) <= s.Rational(25, 4)
    assert s.Rational(384, 73) <= s.Rational(16, 3)
    assert 1/(2*(s.Rational(25, 4)+s.Rational(16, 3))) == s.Rational(6, 139)
    print("One and two positive-noise floors: 6/139 and 5/1152.")


def layers():
    import numpy as np
    # Four-coordinate indexing (alpha, vertical band, local row, local column).
    # Three signs admit all eight joint settings without changing input.
    L, R, D = 256, 3, 32
    H = L//2
    f = np.ones((L, L), dtype=np.int8)
    f[:, H:] = -1
    w = np.zeros((3, L, L), dtype=np.int8)
    for r, alpha, band in product(range(3), range(2), range(8)):
        for lane, triple in enumerate(product((-1, 1), repeat=3)):
            x0 = alpha*H+R+lane*(8+2*R)
            y0 = D*band+R+r*(4+2*R)
            z = [(-1)**alpha, (-1)**((band >> r) & 1), *triple]
            z.append(ORIENT[r]*prod(z))
            for x, y in product(range(8), range(4)):
                is_last = LABELS[r][COLOR[y][x % 4]] == 5
                f[y0+y, x0+x] = 0
                target = w[r] if is_last else f
                target[y0+y, x0+x] = value(r, z, x, y)
    assert (abs(f)+abs(w).sum(axis=0) == 1).all()
    for r, row in enumerate(w):
        assert np.array_equal(np.roll(row, H, 1), -row)
        assert np.array_equal(np.roll(row, D*(1 << r), 0), -row)
        assert np.array_equal(np.roll(f-np.roll(f, H, 1), D*(1 << r), 0),
                              f-np.roll(f, H, 1))
        for j in range(r):
            assert np.array_equal(np.roll(w[j], D*(1 << r), 0), w[j])
    return f, w


def finite(explicit):
    import numpy as np
    import sympy as s
    from tori import bins, deck, all_pairs
    f, w = layers()
    h = {}
    for signs in product((1, -1), repeat=3):
        x = f + sum(v*t for v, t in zip(w, signs))
        assert (abs(x) == 1).all() and x.sum() == 0
        measured = deck(x, 5)
        if not h:
            initial = measured
            if explicit:
                pair = all_pairs(x)
        else:
            assert np.array_equal(initial, measured)
            if explicit:
                assert pair == all_pairs(x)
        h[signs] = bins(x)
    centre = h[1, 1, 1]+h[-1, -1, -1]
    columns = [h[1, 1, 1]-h[idx] for idx in ((-1, 1, 1), (1, -1, 1), (1, 1, -1))]
    for k, value in h.items():
        assert np.array_equal(2*value, centre+sum(t*c for t, c in zip(k, columns)))
    det = s.Matrix([list(col[:3]) for col in columns]).det()
    assert det != 0
    print("L=256. All eight settings match", len(initial), "local masks. Determinant:", det)
    print("Direct all-displacement comparisons:", explicit)


if __name__ == "__main__":
    import argparse
    if not __debug__:
        raise RuntimeError("Run without -O.")
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", action="store_true")
    schema()
    finite(ap.parse_args().pairs)
