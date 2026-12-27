"""Exact finite near-saturation checks on the entire temperature interval."""
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product
from math import prod
from temperature import COLOR, LABELS, NEG, ORIENT, COLUMNS

# Side, number of 4-column periods, numbers of 4-row periods in the three bands.
CASES = ((512, 4, (19, 19, 11)), (1024, 10, (23, 31, 22)), (2048, 29, (28, 42, 31)),
         (4096, 26, (121, 188, 140)), (8192, 93, (129, 210, 159)),
         (16384, 134, (356, 582, 440)))
EDGE = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (1, 1), (1, -1))


@lru_cache(maxsize=None)
def local(i, word):
    out = [0]*7
    for signs in product([-1, 1], repeat=6):
        a, b, *outer = [signs[abs(k)-1]*(1 if k > 0 else -1) for k in word]
        if a != b:
            j = sum(q != a for q in outer[:3]) + sum(q != b for q in outer[3:])
            out[j] += prod(signs)*ORIENT[i]
    return out


def rectangle(i, a, b):
    def token(x, y):
        if not 0 <= x < 4*a or not 0 <= y < 4*b:
            return 1  # z_1 is the common background
        c = COLOR[y % 4][x % 4]
        return (-1 if c in NEG[i] else 1)*(1+LABELS[i][c])
    diff = [0]*7
    for x, y in product(range(-2, 4*a+1), range(-2, 4*b+1)):
        for k in (0, 1):
            word = tuple(token(x+t[k], y+t[1-k]) for t in EDGE)
            for j, n in enumerate(local(i, word)):
                diff[j] += n
    return diff


@lru_cache(maxsize=None)
def parameters(i):
    cells = [rectangle(i, a, b) for a, b in ((1, 1), (1, 2), (2, 1), (2, 2))]
    terms = []
    for h, d, e, f in zip(*cells):
        p = f-d-e+h
        q, r = e-h-p, d-h-p
        terms.append((p, q, r, h-p-q-r))
    assert tuple(t[0] for t in terms) == tuple(8*c for c in COLUMNS[i])
    for a, b in ((2, 3), (3, 4), (5, 2)):
        assert [p*a*b+q*a+r*b+s for p, q, r, s in terms] == rectangle(i, a, b)
    return terms


def difference(a, heights):
    assert a >= 1 and len(heights) == 3 and min(heights) >= 1
    total = [0]*7
    for i, b in enumerate(heights):
        for j, (p, q, r, s) in enumerate(parameters(i)):
            total[j] += p*a*b+q*a+r*b+s
    return total


def check_band(h, bound):
    # Cubic Bernstein coefficients for D_+ - D_- in bond counts.
    u, v, w = h[:3]
    c = u+v+w
    queue = [([Q(c), c-Q(w, 3), c-Q(2*w+v, 3), Q(0)], 0)]
    leaves = 0
    while queue:
        poly, depth = queue.pop()
        if max(map(abs, poly)) < bound:
            leaves += 1
            continue
        assert depth < 32
        a, b, c, d = poly
        u, v, w = (a+b)/2, (b+c)/2, (c+d)/2
        x, y = (u+v)/2, (v+w)/2
        mid = (x+y)/2
        queue.extend([([a, u, x, mid], depth+1), ([mid, y, w, d], depth+1)])
    return leaves


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    eps = Q(1, 10000)
    for L, a, heights in CASES:
        assert 8*(4*a+6) <= L//2 and 4*sum(heights)+18 <= L//2
        diff = difference(a, heights)
        assert all(sum(v*(3-j)**r for j, v in enumerate(diff)) == 0 for r in range(4))
        n = check_band(diff, 4*L*L*eps)
        half = Q(sum(diff[4:]), 4*L*L)
        print(L, "half-gap", half, "percentage points", float(100*half), "pieces", n)
    assert diff == [2788012, -4481260, 1800224, -18148536, 46636684, -40350428, 11755304]
    threshold = (half/eps * Q(10000, 9993) - 85)/48
    assert threshold > 0 and threshold**2 > 3  # >99.93% of sharp limiting bound


if __name__ == "__main__":
    main()
