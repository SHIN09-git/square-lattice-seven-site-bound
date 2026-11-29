"""Integer certificates for the square-lattice seven-site minimax bound.

Run: python verify.py  (Python 3.10 or later, standard library only).
Spins are stored as bits: 0 means +1, 1 means -1. Coordinates are (x, y).
"""
from collections import Counter
from fractions import Fraction
from itertools import product


HORIZONTAL = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1),
              (2, 0), (1, -1), (1, 1))
STENCILS = (HORIZONTAL, tuple((y, x) for x, y in HORIZONTAL))
RESIDUES = sorted({((x + y) % 4, (x - y) % 4) for x, y in product(range(4), repeat=2)})
COLOR_ID = {pair: index for index, pair in enumerate(RESIDUES)}
COEFFICIENT = Fraction(5, 64)


def color(x, y):
    """Zero-based index of the eight-color pattern in the paper."""
    return COLOR_ID[((x + y) % 4, (x - y) % 4)]


def energy_change(bits):
    """Recount all six outer bonds before and after swapping the centers."""
    u, v, *outer = bits
    left, right = outer[:3], outer[3:]
    before = sum(w != u for w in left) + sum(w != v for w in right)
    after = sum(w != v for w in left) + sum(w != u for w in right)
    return after - before


def verify_local_rule():
    downhill = [0, 0]
    for bits in product((0, 1), repeat=8):
        if energy_change(bits) < 0:
            downhill[sum(bits) % 2] += 1
        assert energy_change(bits) == energy_change(tuple(1 - v for v in bits))
    assert downhill == [32, 12]
    assert Fraction(downhill[0] - downhill[1], 256) == COEFFICIENT
    for x, y in product(range(4), repeat=2):
        for stencil in STENCILS:
            assert {color(x + dx, y + dy) for dx, dy in stencil} == set(range(8))
    print("Local downhill counts (even / odd): 32 / 12. Top coefficient: 5/64.")


def witnesses(length, span):
    """Return the two grids, core side, and core origins of the finite construction."""
    if length < 4 or length % 2 or span < 3:
        raise ValueError("Use an even L >= 4 and an integer R >= 3.")
    half = length // 2
    side = (half - 9 * span) // 8
    if side < 4:
        raise ValueError("This construction needs floor((L - 18 R)/16) >= 4.")
    plus = [bytearray(x >= half for x in range(length)) for _ in range(length)]
    minus = [row.copy() for row in plus]
    origins = []
    for hy, hx, j, i in product(range(2), range(2), range(8), range(8)):
        ox = hx * half + span + i * (side + span)
        oy = hy * half + span + j * (side + span)
        origins.append((ox, oy))
        column = i | (hx << 3)
        row = (j % 4) | (hy << 2)
        seven = column | (row << 4)
        bits = [(seven >> k) & 1 for k in range(7)] + [seven.bit_count() % 2]
        for y, x in product(range(side), repeat=2):
            label = color(x, y)
            plus[oy + y][ox + x] = bits[label]
            minus[oy + y][ox + x] = bits[label] ^ (label == 7)
    return plus, minus, side, origins


def bb_counts(grid):
    """All periodic B-B pair counts by a single exact integer convolution.

    Digits encode sites in padded rows. Digit width exceeds the maximum count,
    so integer multiplication computes the ordinary convolution without carries.
    Reverse one copy of the grid, multiply, then fold the displacement modulo L.
    """
    n = len(grid)
    stride = 2 * n - 1
    width = ((n * n).bit_length() + 7) // 8

    def pack(reverse):
        raw = bytearray(width * stride * n)
        for y, row in enumerate(grid):
            for x, bit in enumerate(row):
                if bit:
                    px, py = (n - 1 - x, n - 1 - y) if reverse else (x, y)
                    raw[width * (py * stride + px)] = 1
        return int.from_bytes(raw, "little")

    packed = (pack(True) * pack(False)).to_bytes(width * stride**2, "little")
    counts = [0] * n**2
    for y, x in product(range(stride), repeat=2):
        base = width * (y * stride + x)
        value = int.from_bytes(packed[base:base + width], "little")
        dx, dy = (x - (n - 1)) % n, (y - (n - 1)) % n
        counts[dy * n + dx] += value
    assert sum(counts) == sum(map(sum, grid))**2
    for dx, dy in ((0, 0), (1, -2), (-3, 4), (n // 2, 1)):
        direct = sum(grid[y][x] & grid[(y + dy) % n][(x + dx) % n]
                     for y, x in product(range(n), repeat=2))
        assert counts[(dy % n) * n + dx % n] == direct
    return counts


def verify_windows(plus, minus, origins, side, span):
    """Compare all labelled marginals on <=7 sites, including windows that cross a core edge."""
    n = len(plus)
    signatures = {}
    columns = {}
    relative = range(-span, side + span)
    for y, x in product(relative, repeat=2):
        # Each site is represented by its actual values over all 256 cores in both grids.
        pair = tuple(bytes(g[(oy + y) % n][(ox + x) % n] for ox, oy in origins)
                     for g in (plus, minus))
        if pair not in signatures:
            signatures[pair] = len(signatures)
        columns[x, y] = signatures[pair]
    vectors = list(signatures)
    window = tuple(product(range(span + 1), repeat=2))
    starts = tuple(product(range(-span, side), repeat=2))
    checked = set()
    for dx, dy in starts:
        classes = frozenset(columns[dx + x, dy + y] for x, y in window)
        assert len(classes) <= 8
        # For eight distinct columns, every test of at most seven misses one of them.
        projections = [classes] if len(classes) <= 7 else [classes - {c} for c in classes]
        for projection in projections:
            if projection in checked:
                continue
            histograms = []
            for sample in (0, 1):
                values = [vectors[c][sample] for c in sorted(projection)]
                histograms.append(Counter(zip(*values)))
            assert histograms[0] == histograms[1]
            checked.add(projection)

    # The classes just examined cover each affected window origin exactly once.
    covered = bytearray(n * n)
    for ox, oy in origins:
        for dx, dy in starts:
            index = ((oy + dy) % n) * n + (ox + dx) % n
            assert not covered[index]
            covered[index] = 1
    for y, x in product(range(n), repeat=2):
        if plus[y][x] != minus[y][x]:
            for dx, dy in window:
                assert covered[((y - dy) % n) * n + (x - dx) % n]


def bond_counts(grid):
    """Return the downhill-bond count and the sum of eight-site sign products."""
    n = len(grid)
    downhill = product_sum = 0
    for stencil in STENCILS:
        for y, x in product(range(n), repeat=2):
            bits = [grid[(y + dy) % n][(x + dx) % n] for dx, dy in stencil]
            downhill += energy_change(bits) < 0
            product_sum += 1 - 2 * (sum(bits) % 2)
    return downhill, product_sum


def interior_bound(length, side):
    """Minimax lower bound obtained by counting stencils wholly inside the cores."""
    count = 256 * max(side - 3, 0) * max(side - 2, 0)
    return COEFFICIENT * Fraction(count, length**2)


def reproduce(length, span, expected):
    plus, minus, side, origins = witnesses(length, span)
    assert len(origins) == 256
    assert sum(map(sum, plus)) == sum(map(sum, minus)) == length**2 // 2
    assert bb_counts(plus) == bb_counts(minus)
    verify_windows(plus, minus, origins, side, span)
    down_plus, q_plus = bond_counts(plus)
    down_minus, q_minus = bond_counts(minus)
    assert (down_plus, down_minus) == expected
    edges = 2 * length**2
    half_gap = Fraction(down_plus - down_minus, 2 * edges)
    assert down_plus - down_minus == COEFFICIENT * (q_plus - q_minus)
    assert interior_bound(length, side) <= half_gap <= COEFFICIENT * Fraction(length - 1, length)
    print(f"L={length} R={span} s={side}: {length**2} pair displacements and all local "
          f"marginals through order 7 agree; downhill {down_plus}, {down_minus} of {edges}; "
          f"half-gap = {half_gap}.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so the integer certificate checks are enabled.")
    verify_local_rule()
    reproduce(194, 3, (6096, 3536))
    reproduce(256, 6, (7968, 4488))
    reproduce(384, 6, (32224, 15144))
    large_side = (16384 - 18 * 6) // 16
    bound = interior_bound(16384, large_side)
    assert bound == Fraction(2573025, 33554432)
    print(f"L=16384 R=6 s={large_side}: analytic interior lower bound = {bound}.")
