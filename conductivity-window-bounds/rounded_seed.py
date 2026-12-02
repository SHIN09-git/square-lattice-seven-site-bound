"""A four-patch enlargement of the 12-pixel seed, valid on even square tori."""

from itertools import product
from math import lcm
from pathlib import Path

import numpy as np

from one_third import element_nodes, signed_distance

CERTIFICATE = Path(__file__).with_name("rounded_seed_trial.npz")
POTENTIAL_SCALE = 2**28
GRID = 48 * 64
# In order of the even residues modulo 48. A one adds one to the floor
# of the horizontal centre index, vertical centre index or horizontal radius.
ROUNDING = (
    "100",
    "110",
    "100",
    "110",
    "000",
    "111",
    "000",
    "110",
    "100",
    "110",
    "100",
    "011",
    "110",
    "100",
    "110",
    "100",
    "010",
    "101",
    "010",
    "100",
    "110",
    "100",
    "110",
    "001",
)


def dimensions(side):
    if side < 12 or side % 2:
        raise ValueError("The construction uses even sides of at least 12.")
    i, j, k = map(int, ROUNDING[(side % 48) // 2])
    return (
        (10 * side - 24) // 48 + i,
        13 * side // 48 + j,
        4 * side // 48 + k,
        (3 * side - 24) // 48,
    )


def pair(side):
    """Pixel centres have integer coordinates. All threshold tests use integers."""
    return pair_from_dimensions(side, *dimensions(side))


def pair_from_dimensions(side, p, q, half_width, half_height):
    """Generate the four-rectangle pair for the specified integer geometry."""
    y, x = np.indices((side, side), dtype=np.int64)
    a = ((x + y) % 2).astype(np.uint8)
    cx, cy = 2 * p + 1, 2 * q
    for turn in range(4):
        u = signed_distance(2 * x, cx, 2 * side)
        v = signed_distance(2 * y, cy, 2 * side)
        for _ in range(turn):
            u, v = v, -u
        inside = (abs(u) <= 2 * half_width - 1) & (abs(v) <= 2 * half_height)
        a[inside] = (u > 0)[inside]
        cx, cy = -cy, cx
    return a, 1 - a


def rectangles():
    """Low and high half-patches in units of 1/48, after each quarter turn."""
    pieces = []
    for turn, (left, right, coeff4) in product(range(4), ((6, 10, 1), (10, 14, 16))):
        bottom, top = 10, 16
        for _ in range(turn):
            left, right, bottom, top = -top, -bottom, left, right
        pieces.append((left % 48, right % 48, bottom % 48, top % 48, coeff4))
    return pieces


def ticks():
    lines = {z for rect in rectangles() for z in rect[:4]}
    pts = set(range(0, GRID + 1, 32))
    for z, d, s in product(lines, (1, 2, 4, 8, 16), (-1, 1)):
        pts.add(((GRID // 48) * z + s * d) % GRID)
    return np.array(sorted(pts), dtype=np.int64)


def gradient_polynomials(v):
    """Power coefficients of both physical derivatives in local unit coordinates."""
    t = ticks()
    w = np.diff(t)
    n = len(w)
    if v.shape != (2 * n, 2 * n) or v.dtype != np.int32:
        raise ValueError("Unexpected trial dimensions or coefficient type.")
    u = v.ravel()[element_nodes(n)].reshape(n, n, 3, 3).astype(np.int64)
    u = u - u[:, :, :1, :1]
    # The three rows give the coefficients of 1,t,t^2 of the nodal interpolant.
    basis = np.array([[1, 0, 0], [-3, 4, -1], [2, -4, 2]])
    power = np.einsum("ai,yxij,bj->yxab", basis, u, basis).astype(object)
    common = lcm(*map(int, w))
    den = POTENTIAL_SCALE * common
    gx = power[:, :, :, 1:] * np.array([1, 2]) * GRID * (common // w)[None, :, None, None]
    gy = (
        power[:, :, 1:, :]
        * np.array([1, 2])[None, None, :, None]
        * GRID
        * (common // w)[:, None, None, None]
    )
    gx[:, :, 0, 0] += den
    return gx, gy, int(den)
