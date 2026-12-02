"""Exact finite checks for the square-pixel conductivity note. Requires NumPy."""

from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def binary_image(rows):
    return np.array([[int(bit) for bit in row] for row in rows], dtype=np.uint8)


CROSS = binary_image(["1111", "1000", "1010", "1000"])
ISLAND = binary_image([
    "00000000",
    "00111100",
    "01111110",
    "01111110",
    "01111110",
    "01111110",
    "00111100",
    "00000000",
])


def enlarge(image, factor):
    return np.repeat(np.repeat(image, factor, axis=0), factor, axis=1)


def window_counts(image, side):
    """Labelled, oriented windows, including every origin across the periodic seam."""
    periodic = np.pad(image, ((0, side - 1), (0, side - 1)), mode="wrap")
    windows = sliding_window_view(periodic, (side, side))
    return Counter(window.tobytes() for row in windows for window in row)


def pair_counts(image):
    """Four ordered label counts per displacement, computed independently for each image."""
    result = []
    for dy, dx in product(range(len(image)), repeat=2):
        shifted = np.roll(image, (-dy, -dx), axis=(0, 1))
        codes = 2 * image + shifted
        result.append(tuple(int(n) for n in np.bincount(codes.ravel(), minlength=4)))
    return tuple(result)


def plaquette_counts(image):
    right = np.roll(image, -1, axis=1)
    down = np.roll(image, -1, axis=0)
    diagonal = np.roll(down, -1, axis=1)
    codes = 8 * image + 4 * right + 2 * down + diagonal
    return np.bincount(codes.ravel(), minlength=16)


def corner_imbalance(image):
    counts = plaquette_counts(image)
    return sum(int(counts[k] - counts[15 - k]) for k in (1, 2, 4, 8))


def balance_corners(image, scale):
    """Repeat a quarter-turn-symmetric half-filled cell and repair its 2×2 counts."""
    assert np.array_equal(image, np.rot90(image))
    assert 2 * int(image.sum()) == image.size
    imbalance = corner_imbalance(image)
    assert imbalance % 4 == 0
    groups = abs(imbalance) // 4
    if scale < max(8, 3 * groups + 3):
        raise ValueError("Use a larger scale to keep the flipped cells separated.")
    tile = enlarge(image, scale)
    if groups:
        # D>0 needs two isolated holes and one added domino. Reverse the colours for D<0.
        single_phase = int(imbalance > 0)
        single_y, single_x = scale * np.argwhere(image == single_phase)[0]
        domino_y, domino_x = scale * np.argwhere(image != single_phase)[0]
        for index in range(groups):
            row = 2 + 3 * index
            for column in (2, 5):
                tile[single_y + row, single_x + column] = 1 - single_phase
            tile[domino_y + row, domino_x + 2 : domino_x + 4] = single_phase
    return np.block([
        [tile, np.rot90(tile, -1)],
        [np.rot90(tile), np.rot90(tile, 2)],
    ])


def layer_bounds(image, eta):
    """Lower x-conductivity from row resistances, upper from column conductivities."""
    n = len(image)
    row_means = []
    for row in image:
        high = int(row.sum())
        row_means.append(n / (F(high) + (n - high) / eta))
    column_means = []
    for column in image.T:
        high = int(column.sum())
        column_means.append((high + (n - high) * eta) / n)
    return sum(row_means) / n, n / sum(1 / mean for mean in column_means)


def rotation_orbits(n, offset):
    """Rotate (y,x) to (offset-x,y) on the torus. The two offsets cover both center types."""
    remaining = set(product(range(n), repeat=2))
    orbits = []
    while remaining:
        point = min(remaining)
        orbit = []
        while point in remaining:
            remaining.remove(point)
            orbit.append(point)
            y, x = point
            point = ((offset - x) % n, y)
        orbits.append(orbit)
    return orbits


def check_small_seeds(n, side, expected_centers, expected_classes):
    """Group all fourfold half-filled seeds by exact data and compare rigid geometries."""
    # Both cells in the exhaustive checks fit into one 64-bit geometry code.
    weights = np.left_shift(np.uint64(1), np.arange(n * n, dtype=np.uint64)).reshape(n, n)
    shifts = list(product(range(n), repeat=2))
    classes = defaultdict(set)
    numbers = []
    for offset in (0, -1):
        orbits = rotation_orbits(n, offset)
        orbit_index = np.empty((n, n), dtype=int)
        masks = np.arange(1 << len(orbits))
        high_count = np.zeros(len(masks), dtype=int)
        for index, orbit in enumerate(orbits):
            high_count += ((masks >> index) & 1) * len(orbit)
            for point in orbit:
                orbit_index[point] = index
        masks = masks[high_count == n * n // 2]
        numbers.append(len(masks))
        for start in range(0, len(masks), 256):
            batch = masks[start : start + 256, None, None]
            images = ((batch >> orbit_index) & 1).astype(np.uint8)
            windows = np.zeros_like(images, dtype=np.uint16)
            for dy, dx in product(range(side), repeat=2):
                windows = 2 * windows + np.roll(images, (-dy, -dx), axis=(1, 2))
            windows = np.sort(windows.reshape(len(images), -1), axis=1)
            pairs = np.empty((len(images), n * n), dtype=np.uint8)
            geometry = np.full(len(images), np.iinfo(np.uint64).max, dtype=np.uint64)
            for index, shift in enumerate(shifts):
                shifted = np.roll(images, shift, axis=(1, 2))
                # At half filling the 11 count determines all four ordered pair counts.
                pairs[:, index] = (images * shifted).sum(axis=(1, 2))
                for orientation in (weights, weights.T):
                    codes = (shifted * orientation).sum(axis=(1, 2), dtype=np.uint64)
                    geometry = np.minimum(geometry, codes)
            for deck, correlation, shape in zip(windows, pairs, geometry):
                classes[deck.tobytes(), correlation.tobytes()].add(int(shape))
    assert numbers == expected_centers and len(classes) == expected_classes
    assert all(len(geometries) == 1 for geometries in classes.values())
    print(f"L={n}, s={side}: {numbers} centered cells; {len(classes)} data classes; "
          "one geometry up to isometry per class")


def main():
    counts = plaquette_counts(CROSS)
    assert counts.tolist() == [0, 1, 1, 2, 1, 2, 0, 1, 1, 0, 2, 1, 2, 1, 1, 0]
    print("Seed 2x2 counts in binary order 0000..1111:", counts.tolist())
    for factor in (1, 2, 3, 5, 8):
        a = enlarge(CROSS, factor)
        b = 1 - a
        assert pair_counts(a) == pair_counts(b)
        assert all(window_counts(a, side) == window_counts(b, side)
                   for side in range(1, factor + 2))
        assert window_counts(a, factor + 2) != window_counts(b, factor + 2)
        print(f"m={factor}: pairs at all {a.size} offsets and all windows through s={factor+1} match")

    eta = F(1, 16)
    low_a, _ = layer_bounds(CROSS, eta)
    _, high_b = layer_bounds(1 - CROSS, eta)
    assert low_a == F(1067, 3332) and high_b == F(833, 4268)
    half_gap = (low_a - high_b) / 2
    assert half_gap == F(55575, 888811) and half_gap > F(1, 16)
    print(f"Seed x-conductivity: A >= {low_a}; B <= {high_b}; minimax >= {half_gap}")

    for source in (ISLAND, 1 - ISLAND, np.tile(ISLAND, (2, 2))):
        scale = max(8, 3 * abs(corner_imbalance(source)) // 4 + 3)
        rebuilt = balance_corners(source, scale)
        original = np.tile(enlarge(source, scale), (2, 2))
        flips = int(np.count_nonzero(rebuilt != original))
        assert flips == 4 * abs(corner_imbalance(source))
        assert rebuilt.sum() * 2 == rebuilt.size and np.array_equal(rebuilt, np.rot90(rebuilt))
        counts = plaquette_counts(rebuilt)
        assert np.array_equal(counts, counts[::-1])
        print(f"Repair D={corner_imbalance(source):+d}: {flips}/{rebuilt.size} pixels changed; all 16 counts match")

    lower = eta * (3 + eta) / (1 + 3 * eta)
    upper = (1 + 3 * eta) / (3 + eta)
    sharp = (1 - eta)**3 / (2 * (3 + eta) * (1 + 3 * eta))
    assert upper * lower == eta and sharp == (upper - lower) / 2 == F(3375, 29792)
    print(f"Hashin-Shtrikman endpoints: {lower}, {upper}; half-width {sharp} = {float(sharp):.9f}")
    check_small_seeds(6, 3, [140, 0], 70)
    check_small_seeds(8, 4, [12870, 12870], 12870)


if __name__ == "__main__":
    main()
