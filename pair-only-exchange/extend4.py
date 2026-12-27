"""Show why the optimum of the 4x4 relaxation cannot tile a square torus."""
from window4 import read, features, images, pack
from fractions import Fraction as Q


def rank(plus, minus):
    # Columns of the equality system restricted to tight orbits.
    pivots = {}
    for side, mass in enumerate((plus, minus)):
        for code in mass:
            _, pair, drift = features(code)
            col = {side: Q(1)}
            col.update({2+i: Q(v*(-1)**side) for i, v in enumerate(pair) if v})
            col.update({11+2048*side+i: Q(v) for i, v in drift.items() if v})
            while col:
                h = min(col)
                factor = col[h]
                if h not in pivots:
                    pivots[h] = {k: v/factor for k, v in col.items()}
                    break
                for k, v in pivots[h].items():
                    c = col.get(k, 0) - factor*v
                    if c:
                        col[k] = c
                    else:
                        col.pop(k, None)
    return len(pivots)


def join(A):
    # Glue two squares/rectangles overlapping on all but one row.
    tails = {}
    for row in A:
        tails.setdefault(row[:-1], []).append(row[-1])
    return {(*t, q) for t in A for q in tails.get(t[1:], [])}


def transpose(A, width):
    return {tuple(sum(((row >> j) & 1) << i for i, row in enumerate(t))
                  for j in range(width)) for t in A}


def grow(A, width):
    return transpose(join(transpose(join(A), width)), width+1)


def missing(mass):
    orbit = {pack(w) ^ flip: code for code in mass
             for w in images(code) for flip in (0, 65535)}
    rows = {tuple((w >> (4*j)) & 15 for j in range(4)) for w in orbit}
    squares = grow(grow(rows, 4), 5)
    possible = {orbit[sum(((row >> 1) & 15) << (4*i) for i, row in enumerate(t[1:5]))]
                for t in squares}
    return len(squares), set(mass) - possible


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    a, b = read()[3:]
    r = rank(a, b)
    assert r == len(a) + len(b) == 33
    print("Rank of active columns:", r)
    for w, result in ((a, (144, {7707, 7747})), (b, (186, {961, 1680, 4522, 6817}))):
        number, excluded = missing(w)
        assert (number, excluded) == result
        print("6x6 patches:", number, "excluded centre orbits:", sorted(excluded))


if __name__ == "__main__":
    main()
