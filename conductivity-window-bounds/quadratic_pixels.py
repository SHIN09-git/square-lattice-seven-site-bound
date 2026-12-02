"""Quadratic corner-voltage trials on the true four-quadrant pixel elements."""

from fractions import Fraction
from functools import cache, lru_cache

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

import rounded_transfer as rt

PRECISION = 2**36
VOLTAGE = 2**20
PAIRS = np.array([(u, v) for u in range(9) for v in range(u + 1, 9)])
UNIT = np.array([[*rt.CORNERS[u], *rt.CORNERS[v]] for u, v in rt.EDGES])


@cache
def gram_numerators(width, parity):
    """Exactly integrate products on one parity class of integer coordinates."""
    w = int(width)
    i = np.arange(parity, w, 2).astype(object)

    def basis(x):
        return np.stack(((w - x) * (w - 2 * x), 4 * x * (w - x), x * (2 * x - w)), axis=-1)

    a, b = basis(i), basis(i + 1)
    v = np.concatenate((a, b, b - a), axis=1)
    return v.T @ v


def mesh(side, resolution=64, growth=1.25):
    """Refine toward every material edge. Nodes are actual (integer) pixel centres."""
    faces = {0, side}
    for halves in rt.patches(side):
        for rect in halves:
            for boundary in rect[:4]:
                faces.update((boundary - 1, boundary))
    lines = set(faces)
    cap = max(1, round(side / resolution))
    for a, b in zip(sorted(faces)[:-1], sorted(faces)[1:]):
        distance = 0
        while 2 * (distance + 1) < b - a:
            step = max(1, min(cap, round((1 + distance) * (growth - 1))))
            if 2 * (distance + step) >= b - a:
                break
            distance += step
            lines.update((a + distance, b - distance))
        if b - a - 2 * distance > cap:
            lines.add((a + b) // 2)
    return np.array(sorted(lines), dtype=np.int64)


def tile_codes(side, ticks):
    """Two possible codes per macrorectangle, according to absolute origin parity."""
    y, x = ticks[:-1, None], ticks[None, :-1]
    codes = np.zeros((2, len(y), x.size), dtype=np.uint8)
    for p in range(2):
        for i, (dx, dy) in enumerate(rt.CORNERS):
            phase = np.full(codes.shape[1:], (p + dx + dy) % 2, dtype=np.uint8)
            for parts in rt.patches(side):
                for l, r, b, t, c in parts:
                    phase[(l <= x + dx) & (x + dx < r) & (b <= y + dy) & (y + dy < t)] = c
            codes[p] += phase << i
    return codes


def shape_keys(ticks, codes):
    w = np.diff(ticks)
    par = (ticks[:-1, None] + ticks[None, :-1]) % 2
    return np.stack(
        np.broadcast_arrays(w[None, :], w[:, None], par, codes[0], codes[1]), -1
    ).reshape(-1, 5)


def local_data(ticks, codes, raw):
    w = np.diff(ticks)
    unique, inv = np.unique(shape_keys(ticks, codes), axis=0, return_inverse=True)
    weights = weight_table(unique, raw)
    deg = 1 + (w > 1)
    nodes = np.r_[0, np.cumsum(deg)]
    axis = np.column_stack([nodes[:-1], nodes[:-1] + (deg > 1), nodes[1:]]) % nodes[-1]
    ids = np.stack(
        [axis[:, j, None] * nodes[-1] + axis[None, :, i] for j in range(3) for i in range(3)],
        axis=-1,
    ).reshape(-1, 9)
    offsets = np.column_stack([np.zeros_like(w), w, 2 * w])
    # Twice the affine x increment to each local node.
    aff = np.tile(np.tile(offsets, (1, 3)), (len(w), 1))
    return weights, inv, ids, aff, int(nodes[-1]) ** 2


def run(ticks, codes, raw, keep=False):
    weights, inv, ids, aff, ndof = local_data(ticks, codes, raw)
    stiffness = np.zeros((len(weights), 9, 9))
    for q, (u, v) in enumerate(PAIRS):
        k = weights[:, q] / PRECISION
        stiffness[:, u, v] = stiffness[:, v, u] = -k
        stiffness[:, u, u] += k
        stiffness[:, v, v] += k
    forms = stiffness[inv]
    rows = np.broadcast_to(ids[:, :, None], forms.shape).ravel()
    cols = np.broadcast_to(ids[:, None, :], forms.shape).ravel()
    mat = coo_matrix((forms.ravel(), (rows, cols)), shape=(ndof, ndof)).tocsr()
    rhs = -np.bincount(ids.ravel(), (forms @ (aff[:, :, None] / 2)).ravel(), minlength=ndof)
    sol = np.zeros(ndof)
    sol[1:] = spsolve(mat[1:, 1:], rhs[1:], permc_spec="MMD_AT_PLUS_A")
    quantized = np.rint(sol * VOLTAGE)
    assert np.isfinite(quantized).all() and np.abs(quantized).max() < 2**49
    v = quantized.astype(np.int64)
    z = v[ids] + aff * (VOLTAGE // 2)
    assert np.max(abs(z)) < 2**61
    # Products and final threshold comparisons are exact integers.
    energy = 0
    for q, (u, vv) in enumerate(PAIRS):
        dif = (z[:, vv] - z[:, u]).astype(object)
        energy += sum(dif * dif * weights[inv, q])
    upper = Fraction(int(energy), PRECISION * VOLTAGE**2 * int(ticks[-1]) ** 2)
    return (upper, v) if keep else upper


@lru_cache(maxsize=8192)
def edge_moments(w, h):
    """Signed tensor-product moments before division by the common denominator."""
    ux, vx = PAIRS[:, 0] % 3, PAIRS[:, 1] % 3
    uy, vy = PAIRS[:, 0] // 3, PAIRS[:, 1] // 3
    # Collapse the two absolute parity classes independently of the phase code.
    moments = np.zeros((2, 6, len(PAIRS)), dtype=object)
    for px in range(2):
        X = gram_numerators(w, px)
        for py in range(2):
            Y = gram_numerators(h, py)
            for e, (x0, y0, x1, y1) in enumerate(UNIT.tolist()):
                dx, dy = x1 - x0, y1 - y0
                v = moments[px ^ py, e]
                if dx:
                    v += Y[3 * y1 + uy, 3 * y1 + vy] * X[6 + ux, 6 + vx]
                if dy:
                    v += Y[6 + uy, 6 + vy] * X[3 * x0 + ux, 3 * x0 + vx]
                if dx and dy:
                    v += (
                        dx
                        * dy
                        * (
                            Y[3 * y1 + uy, 6 + vy] * X[6 + ux, 3 * x0 + vx]
                            + Y[6 + uy, 3 * y1 + vy] * X[3 * x0 + ux, 6 + vx]
                        )
                    )
    return moments


def weight_table(unique, raw):
    # The two-pixel trace profile fixes raw for an entire certification run.
    wkey = np.ascontiguousarray(raw, dtype=np.int64).tobytes()
    return np.stack(
        [one_weight(int(w), int(h), int(p), int(a), int(b), wkey) for w, h, p, a, b in unique]
    )


@cache
def one_weight(w, h, p, a, b, wkey):
    raw = np.frombuffer(wkey, dtype=np.int64).reshape(16, 6)
    numer = raw[b if p else a] @ edge_moments(w, h)[0] + raw[a if p else b] @ edge_moments(w, h)[1]
    den = w**4 * h**4 * rt.WEIGHT_SCALE
    return np.array([-(int(v) * PRECISION // den) for v in numer], dtype=np.int64)
