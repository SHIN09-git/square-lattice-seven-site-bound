"""Independent exact finite check for the 30x30 and 60x60 examples."""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction
from itertools import product
from math import isqrt
from pathlib import Path


P = 65521


def example(n, b):
    """Return rows in Cartesian order: the outer index is y, the inner is x."""
    def bit(x, y):
        if n == 30:
            t = (x + y) % 5
            if t == 0:
                return (y % 2) ^ int((x + b) % 3 == 0)
            if t == 1:
                return ((10, 20, 20)[y % 3] >> (x % 5)) & 1
            if t == 2:
                return ((13, 22, 7)[y % 3] >> (x % 5)) & 1
            return ((x + y) % 2) ^ int(((y - x) % 3 == 2) == (t == 3))
        if n != 60:
            raise ValueError("expected the 30 or 60 square")
        a, c = x % 4, y % 4
        X, Y = 1 - 2 * (a // 2), 1 - 2 * (c // 2)
        t = a % 2 + 2 * (c % 2)
        if t == 0:
            i = (x + y) % 3
            spin = (-1) ** b * X * (1, 0, -1)[i] + (0, 1, 0)[i]
        elif t == 1:
            i = (4*x + 2*y) % 5
            spin = Y * (0, 0, 1, 0, -1)[i] + (1, -1, 0, 1, 0)[i]
        elif t == 2:
            i = (2*x + y) % 3
            spin = X*Y * (1, -1, 0)[i] + (0, 0, -1)[i]
        else:
            i = (4*x + 2*y) % 5
            spin = Y * (1, 0, -1, 1, -1)[i] + (0, -1, 0, 0, 0)[i]
        assert spin in (-1, 1)
        return (1 - spin) // 2
    return [[bit(x, y) for x in range(n)] for y in range(n)]


def energy_swaps(rows):
    n = len(rows)
    directions = (
        tuple((y*n+x, y*n+(x+1) % n) for y, x in product(range(n), repeat=2)),
        tuple((y*n+x, ((y+1) % n)*n+x) for y, x in product(range(n), repeat=2)),
    )
    # Re-evaluate *all* bonds after each nontrivial swap, not only local bonds.
    edges = directions[0] + directions[1]
    flat = [v for row in rows for v in row]

    def energy():
        return sum(flat[u] ^ flat[v] for u, v in edges)

    before = energy()
    counts = []
    for bonds in directions:
        down = 0
        for u, v in bonds:
            if flat[u] != flat[v]:
                flat[u], flat[v] = flat[v], flat[u]
                down += int(energy() < before)
                flat[u], flat[v] = flat[v], flat[u]
        counts.append(down)
    return before, tuple(counts)


def root_of_order(n, modulus=P):
    # These prime divisors exhaust both 30 and 60.
    assert n in (30, 60) and not (modulus-1) % n
    assert all(modulus % d for d in range(2, isqrt(modulus)+1))
    for w in range(2, modulus):
        if pow(w, n, modulus) == 1 and all(pow(w, n//q, modulus) != 1 for q in (2, 3, 5)):
            return w
    raise AssertionError("no primitive root of requested order")


def dft(rows, z):
    n = len(rows)
    # Negative-exponent convention, applied separably to rows then columns.
    matrix = [[pow(z, (-u*x) % n, P) for x in range(n)] for u in range(n)]
    first = [[sum(v*w for v, w in zip(row, weight)) % P for weight in matrix]
             for row in rows]
    return [[sum(first[y][a]*matrix[b][y] for y in range(n)) % P for a in range(n)]
            for b in range(n)]


def all_offset_depths(f, g, phase_order):
    n = len(f)
    assert n*n < P
    root = root_of_order(n)
    lhs, rhs = dft(f, root), dft(g, root)
    phases = {pow(root, (n//phase_order)*i, P): i for i in range(phase_order)}
    steps = []
    for b, a in product(range(n), repeat=2):
        u, v = lhs[b][a], rhs[b][a]
        assert (u == 0) == (v == 0)
        if u:
            mul = v * pow(u, -1, P) % P
            steps.append((a, b, phases[mul]))
    # Exact sets of reachable (frequency x, frequency y, ratio exponent)
    # after j steps. Closed walks are the zero-sum Fourier products.
    states = {(0, 0, 0)}
    conflicts = []
    for _ in range(6):
        states = {((x+a) % n, (y+b) % n, (c+d) % phase_order)
                  for x, y, c in states for a, b, d in steps}
        conflicts.append(tuple(i for i in range(1, phase_order) if (0, 0, i) in states))
    return dict(sorted(Counter(d for _, _, d in steps).items())), conflicts


def at_shape(rows, pattern):
    n = len(rows)
    return sum(all(rows[(y+v) % n][(x+u) % n] for u, v in pattern)
               for x, y in product(range(n), repeat=2))


def render_figure(f, g, totals):
    """Write deterministic vector geometry from the exact indicator arrays."""
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="680" height="326" viewBox="0 0 680 326" role="img" aria-labelledby="title desc">',
        '<title id="title">Same full five-deck, different downhill swap probability</title>',
        '<desc id="desc">Two balanced 30 by 30 toroidal binary grids. Dark teal marks B. Their downhill exchange probabilities are 428 out of 1800 and 524 out of 1800.</desc>',
        '<rect width="680" height="326" fill="#fff"/>',
        '<g font-family="system-ui,sans-serif" fill="#24333a">',
        '<text x="340" y="21" text-anchor="middle" font-size="15" font-weight="600">Same full five-deck · 450 B sites in each grid</text>',
    ]
    scale, y0 = 8, 46
    for b, (x0, rows, total) in enumerate(zip((64, 376), (f, g), totals)):
        path = []
        for y, row in enumerate(rows):
            start = None
            for x, val in enumerate(row + [0]):
                if val and start is None:
                    start = x
                elif not val and start is not None:
                    w = scale*(x-start)
                    path.append(f"M{x0+scale*start},{y0+scale*y}h{w}v{scale}h{-w}z")
                    start = None
        out.extend([
            f'<rect x="{x0}" y="{y0}" width="240" height="240" fill="#f4efe3" stroke="#d5dcdb"/>',
            f'<path fill="#185761" shape-rendering="crispEdges" d="{" ".join(path)}"/>',
            f'<text x="{x0+120}" y="309" text-anchor="middle" font-size="13">b={b}: {total}/1800 downhill ({100*total/1800:.2f}%)</text>',
        ])
    out.extend(['</g>', '</svg>'])
    return ("\n".join(out) + "\n").encode("utf-8")


def main():
    if not __debug__:
        raise SystemExit("Assertions must be enabled.")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write-figure", action="store_true",
                        help="regenerate the checked-in figure rather than compare its bytes")
    args = parser.parse_args()
    for n, order, expect in (
        (30, 3, ({0: 82, 1: 5, 2: 5}, ((223, 205), (271, 253)), (6, 5))),
        (60, 2, ({0: 59, 1: 8}, ((900, 870), (830, 790)), (5, 10))),
    ):
        f, g = example(n, 0), example(n, 1)
        assert sum(map(sum, f)) == sum(map(sum, g)) == n*n//2
        ef, n1 = energy_swaps(f)
        eg, n2 = energy_swaps(g)
        assert ef == eg and (n1, n2) == expect[1]
        phase_counts, depths = all_offset_depths(f, g, order)
        assert phase_counts == expect[0]
        assert depths == [()] * 5 + [tuple(range(1, order))]
        pick = (1, -1) if n == 30 else (2, 0)
        shape = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), pick)
        six = at_shape(f, shape), at_shape(g, shape)
        assert six == expect[2]
        half_gap = Fraction(abs(sum(n1)-sum(n2)), 4*n*n)
        print(f"{n}×{n}: initial energy {ef}; downhill {n1}, {n2}; half-gap {half_gap}")
        print(f"  phases {phase_counts}; conflicting closed walks at depth 6 only; six-site counts {six}")
        if n == 30:
            assert ef == 1020
            figure = Path(__file__).resolve().with_name("figure.svg")
            pixels = render_figure(f, g, (sum(n1), sum(n2)))
            if args.write_figure:
                figure.write_bytes(pixels)
            else:
                assert figure.read_bytes() == pixels
            print("  SVG generated" if args.write_figure else "  SVG verified byte for byte")


if __name__ == "__main__":
    main()
