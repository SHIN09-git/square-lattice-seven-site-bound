"""Exact period-size bounds from a conforming pixel trial and a translated coarse potential."""

from bisect import bisect_right
from collections import Counter
from fractions import Fraction as F
from functools import cache, lru_cache
from itertools import pairwise, product
from math import comb, lcm

import numpy as np

import finite_conductivity as finite
import rounded_seed as seed

WEIGHT_SCALE = 10**10
PROFILE_SCALE = 2**28
CORNERS = ((0, 0), (1, 0), (0, 1), (1, 1))
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (-1, 1))
DIR_INDEX = (0, 1, 2, 3, 1, 0)
MOMENT_SCALE = lcm(*range(1, 12))


def checker_profile():
    from threadpoolctl import threadpool_limits

    a = np.array([[0, 1], [1, 0]], dtype=np.uint8)
    with np.load(finite.CERTIFICATE, allow_pickle=False) as archive:
        p, h = map(int, archive["orders"])
    with threadpool_limits(limits=1):
        _, v = finite.solve_image(a, p, h)
    nodes, _, bx = finite.tile_geometry(a, p)
    bd = v[nodes[0]] + bx / (2 * p)
    values = np.rint((bd[: 2 * p + 1] - bd[0]) * PROFILE_SCALE).astype(np.int64)
    values[0], values[-1] = 0, PROFILE_SCALE
    return values


@cache
def pixel_forms():
    with np.load(finite.CERTIFICATE, allow_pickle=False) as archive:
        p, h = map(int, archive["orders"])
        forms, den = finite.exact_local_matrices(p, h, archive["extensions"])
    return p, forms, den


def edge_weights(profile, *, nonnegative=True):
    p, forms, den = pixel_forms()
    if profile.shape != (2 * p + 1,) or profile.dtype != np.int64:
        raise ValueError("Unexpected edge trace.")
    if profile[0] != 0 or profile[-1] != PROFILE_SCALE or np.any(abs(profile) > 2 * PROFILE_SCALE):
        raise ValueError("Invalid edge trace endpoints or coefficients.")
    scale = lcm(2 * p, PROFILE_SCALE)
    linear = np.arange(2 * p + 1, dtype=np.int64) * (scale // (2 * p))
    forward = profile * (scale // PROFILE_SCALE)
    weights = np.zeros((16, 6), dtype=np.int64)
    for code in range(16):
        if code in (0, 15):
            b = F(1, 4) if code == 0 else F(4)
            conductances = [b / k for k in (6, 6, 3, 3, 6, 6)]
        else:
            traces = np.zeros((8 * p, 4), dtype=np.int64)
            cycle = (0, 1, 3, 2, 0)
            for j, (u, v) in enumerate(pairwise(cycle)):
                before, after = (code >> u) & 1, (code >> v) & 1
                curve = linear if before == after else (forward if after else scale - forward[::-1])
                traces[j * 2 * p : (j + 1) * 2 * p, u] = scale - curve[:-1]
                traces[j * 2 * p : (j + 1) * 2 * p, v] = curve[:-1]
            diff = (traces[1:] - traces[0]).astype(object)
            mat = diff.T @ forms[code] @ diff
            assert all(int(x) == 0 for x in mat.sum(axis=1))
            conductances = [F(-int(mat[u, v]), den * scale**2) for u, v in EDGES]
        for e, k in enumerate(conductances):
            upper = (max(F(0), k) if nonnegative else k) * WEIGHT_SCALE
            weights[code, e] = -((-upper.numerator) // upper.denominator)
    return weights


def patches(side):
    p, q, a, h = seed.dimensions(side)
    mid = p + 1
    l, r, b, t = mid - a, mid + a, q - h, q + h + 1
    parts = [(l, mid, b, t, 0), (mid, r, b, t, 1)]
    for _ in range(4):
        yield parts
        parts = [((1 - t) % side, (1 - b) % side, l, r, c) for l, r, b, t, c in parts]


def corner_stencil(side, weights):
    """Signed corners after jitter on each of the four parity sublattices."""
    result = Counter()
    for parts in patches(side):
        for px, py in product(range(2), repeat=2):
            base = 6 if (px + py) % 2 == 0 else 9

            def breaks(ends, parity):
                return sorted({v - o + (parity - v + o) % 2 for v in ends for o in (0, 1)})

            xs = breaks([v for p in parts for v in p[:2]], px)
            ys = breaks([v for p in parts for v in p[2:4]], py)
            for (l, r), (b, t) in product(pairwise(xs), pairwise(ys)):
                code = base
                for i, (dx, dy) in enumerate(CORNERS):
                    for xl, xr, yb, yt, c in parts:
                        if xl <= l + dx < xr and yb <= b + dy < yt:
                            code = (code & ~(1 << i)) | (c << i)
                if code == base:
                    continue
                for e, (u, _) in enumerate(EDGES):
                    w = int(weights[code, e] - weights[base, e])
                    if not w:
                        continue
                    ax, ay = CORNERS[u]
                    for x, y, sign in ((l, b, 1), (r, b, -1), (l, t, -1), (r, t, 1)):
                        x0, y0 = x - 1 + ax, y - 1 + ay
                        ix, iy = (48 * x0 + side // 2) // side, (48 * y0 + side // 2) // side
                        result[DIR_INDEX[e], ix, iy, 48 * x0 - ix * side, 48 * y0 - iy * side] += (
                            sign * w
                        )
    return {k: v for k, v in result.items() if v}


def prefix_tables(v):
    """Cell polynomials of the double integral of (d dot grad u)^2, with a common divisor."""
    gx, gy, gden = seed.gradient_polynomials(v)
    n = len(gx)
    x = np.zeros((n, n, 3, 3), dtype=object)
    y = np.zeros_like(x)
    x[:, :, :, :2] = gx
    y[:, :, :2, :] = gy
    t = seed.ticks()
    widths = np.diff(t).astype(object)
    area = widths[:, None] * widths[None, :]
    # powers are [y,x], with local coordinates starting at the lower mesh corner.
    tables = []
    for g in (x, y, x + y, y - x):
        coeff = np.zeros((n, n, 5, 5), dtype=object)
        for i, j in product(range(3), repeat=2):
            for k, l in product(range(3), repeat=2):
                coeff[:, :, i + k, j + l] += g[:, :, i, j] * g[:, :, k, l]
        h = np.zeros((n, n, 6, 6), dtype=object)
        ints = np.array([60 // i for i in range(1, 6)], dtype=object)
        h[:, :, 1:, 1:] = coeff * (area[:, :, None, None] * ints[:, None] * ints[None, :])
        cross = h[:, :, 1:, 1:]
        h[1:, :, 0, 1:] = np.cumsum(cross.sum(axis=2)[:-1, :], axis=0)
        h[:, 1:, 1:, 0] = np.cumsum(cross.sum(axis=3)[:, :-1], axis=1)
        h[1:, 1:, 0, 0] = np.cumsum(np.cumsum(cross.sum(axis=(2, 3))[:-1, :-1], axis=0), axis=1)
        tables.append(h)
    return tables, 3600 * seed.GRID**2 * gden**2


@lru_cache(maxsize=81920)
def moment(dx0, dy0, dx, dy, lo, hi, i, j):
    """Integral of (dy0+dy*s)^i (dx0+dx*s)^j over [lo,hi], multiplied by MOMENT_SCALE."""
    return sum(
        comb(i, a)
        * comb(j, b)
        * dy0 ** (i - a)
        * dx0 ** (j - b)
        * dy**a
        * dx**b
        * (hi ** (a + b + 1) - lo ** (a + b + 1))
        * (MOMENT_SCALE // (a + b + 1))
        for a in range(i + 1)
        for b in range(j + 1)
        if (dy or not a) and (dx or not b)
    )


def energy_polynomial(stencil, tables, hden, weights):
    """Exact polynomial in (GRID/48)/L while the adjacent mesh cells suffice."""
    ticks = seed.ticks()
    index = {int(v): i for i, v in enumerate(ticks)}
    bulk = sum(
        int(weights[6, e] + weights[9, e]) * int(tables[DIR_INDEX[e]][-1, -1].sum())
        for e in range(6)
    )
    coef = [2 * 48 * MOMENT_SCALE * bulk] + [0] * 10
    den = 4 * WEIGHT_SCALE * 48 * MOMENT_SCALE * hden
    need = 0

    @cache
    def translated(di, ix, iy, nx, ny):
        x = index[ix * (seed.GRID // 48)] - nx
        y = index[iy * (seed.GRID // 48)] - ny
        assert ticks[x + 1] - ticks[x] == 1 and ticks[y + 1] - ticks[y] == 1
        c = tables[di][y, x].copy()
        if nx:
            c = np.array(
                [
                    [sum(int(row[k]) * comb(k, j) for k in range(j, 6)) for j in range(6)]
                    for row in c
                ],
                dtype=object,
            )
        if ny:
            c = np.array(
                [
                    [sum(int(c[k, j]) * comb(k, i) for k in range(i, 6)) for j in range(6)]
                    for i in range(6)
                ],
                dtype=object,
            )
        return c

    for (di, ix, iy, x0, y0), weight in stencil.items():
        dx, dy = DIRECTIONS[di]
        need = max(
            need, *(abs(v) * (seed.GRID // 48) for v in (x0, y0, x0 + 48 * dx, y0 + 48 * dy))
        )
        splits = {0, 48}
        for v, d in ((x0, dx), (y0, dy)):
            if d and 0 < -v // d < 48:
                splits.add(-v // d)
        pts = sorted(splits)
        for lo, hi in pairwise(pts):
            nx = int(2 * x0 + (lo + hi) * dx < 0)
            ny = int(2 * y0 + (lo + hi) * dy < 0)
            c = translated(di, ix, iy, nx, ny)
            for i, j in product(range(6), repeat=2):
                if c[i, j]:
                    coef[i + j] += weight * int(c[i, j]) * moment(x0, y0, dx, dy, lo, hi, i, j)
    return [F(k, den) for k in coef], need


def bernstein_upper(coeff, x):
    """Uniform polynomial upper bound for real arguments in [0,x]."""
    n = len(coeff) - 1
    powers = [a * x**j for j, a in enumerate(coeff)]
    return max(
        sum(powers[j] * F(comb(i, j), comb(n, j)) for j in range(i + 1)) for i in range(n + 1)
    )


def point_energy(side, stencil, tables, hden, weights):
    """Direct integration across every crossed mesh line, at one particular side."""
    ticks = list(map(int, seed.ticks()))
    factor = seed.GRID // 48
    common = lcm(*(b - a for a, b in pairwise(ticks)))
    scale = common * side
    scale_powers = [scale**n for n in range(11)]
    total = 0
    xmin, xmax = ticks[0], ticks[-1]
    for (di, ix, iy, x0, y0), weight in stencil.items():
        dx, dy = DIRECTIONS[di]
        ax = (ix * side + x0) * factor
        ay = (iy * side + y0) * factor
        splits = {0, seed.GRID}
        for a, d in ((ax, dx), (ay, dy)):
            left, right = sorted((a, a + d * seed.GRID))
            if not (xmin * side < left and right < xmax * side):
                raise ValueError("Patch support crossed the integration seam.")
            if d:
                start = bisect_right(ticks, left // side)
                for tick in ticks[start:]:
                    if tick * side >= right:
                        break
                    splits.add((tick * side - a) // d)
        pts = sorted(splits)
        for lo, hi in pairwise(pts):
            x = bisect_right(ticks, (2 * ax + (lo + hi) * dx) // (2 * side)) - 1
            y = bisect_right(ticks, (2 * ay + (lo + hi) * dy) // (2 * side)) - 1
            xx, yy = ax - ticks[x] * side, ay - ticks[y] * side
            wx, wy = common // (ticks[x + 1] - ticks[x]), common // (ticks[y + 1] - ticks[y])
            c = tables[di][y, x]
            for i, j in product(range(6), repeat=2):
                if c[i, j]:
                    total += (
                        weight
                        * int(c[i, j])
                        * wy**i
                        * wx**j
                        * scale_powers[10 - i - j]
                        * moment(xx, yy, dx, dy, lo, hi, i, j)
                    )
    bulk = sum(
        int(weights[6, e] + weights[9, e]) * int(tables[DIR_INDEX[e]][-1, -1].sum())
        for e in range(6)
    )
    return F(bulk, 2 * WEIGHT_SCALE * hden) + F(
        total, 4 * WEIGHT_SCALE * hden * seed.GRID * MOMENT_SCALE * scale**10
    )


def verify_geometry():
    from one_third import sample_pair
    from verify import pair_counts, window_counts

    assert np.array_equal(seed.pair(12)[0], sample_pair(12)[0])
    for side in range(12, 60, 2):
        p, q, a, b = seed.dimensions(side)
        s = (side + 2) // 3
        assert (
            min(p + q + 1 - a - b, side - p - q - a - b, 2 * q - 2 * b, side - 2 * q - 2 * b) >= s
        )
        assert seed.dimensions(side + 48) == (p + 10, q + 13, a + 4, b + 3)
        image, reverse = seed.pair(side)
        independent = (np.indices(image.shape).sum(axis=0) % 2).astype(np.uint8)
        for parts in patches(side):
            for l, r, bot, top, c in parts:
                independent[bot:top, l:r] = c
        assert np.array_equal(image, independent)
        assert np.array_equal(image, image.T[:, (-np.arange(side)) % side])
        assert 2 * int(image.sum()) == side**2 and pair_counts(image) == pair_counts(reverse)
        assert window_counts(image, s) == window_counts(reverse, s)
    print("Geometry verified at all 24 induction bases and at all their periodic window origins.")


def verify_stencil(weights):
    """Independent enumeration of the mixed spatial moment of every directed bond group."""
    for side in (26, 50, 70):
        image = seed.pair(side)[0]
        y, x = np.indices(image.shape)
        east = np.roll(image, -1, axis=1)
        code = image + 2 * east + 4 * np.roll(image, -1, axis=0) + 8 * np.roll(east, -1, axis=0)
        base = np.where((x + y) % 2, 9, 6)
        direct = [0] * 4
        for e, (u, _) in enumerate(EDGES):
            di = DIR_INDEX[e]
            dx, dy = DIRECTIONS[di]
            a, b = x + CORNERS[u][0], y + CORNERS[u][1]
            pol = 6 * a * b + 3 * (dx * b + dy * a) + 2 * dx * dy
            direct[di] += int(np.sum((weights[code, e] - weights[base, e]).astype(object) * pol))
        collapsed = [0] * 4
        for (di, ix, iy, sx, sy), weight in corner_stencil(side, weights).items():
            ax, rx = divmod(ix * side + sx, 48)
            ay, ry = divmod(iy * side + sy, 48)
            assert rx == ry == 0
            dx, dy = DIRECTIONS[di]
            collapsed[di] += weight * moment(ax, ay, dx, dy, 0, 1, 2, 2)
        assert all(F(v, 6) == F(q, 16 * MOMENT_SCALE) for v, q in zip(direct, collapsed))


def small_gaps(archive):
    p, forms, den = pixel_forms()
    for n in (16, 20, 26):
        images = seed.pair(n)
        ua, ub = (
            finite.exact_energy(a, p, archive[f"{name}{n}"], forms, den)
            for name, a in zip(("A", "B"), images)
        )
        lo, hi = (1 / ua - ua) / 4, (ub - 1 / ub) / 4
        assert ua > 0 and ub > 0 and lo <= hi
        if n == 20:
            assert -F(1, 25000) < lo <= hi < F(1, 25000)
        else:
            assert F(1, 25000) < lo
            s = (n + 2) // 3 + 1
            assert finite.window_counts(images[0], s) == finite.window_counts(images[1], s)
        print(
            f"L={n}, 1e5 times gap in [{finite.display_endpoint(lo, False)}, "
            f"{finite.display_endpoint(hi, True)}]"
        )


def evaluate(coeff, argument):
    result = F(0)
    for a in reversed(coeff):
        result = result * argument + a
    return result
