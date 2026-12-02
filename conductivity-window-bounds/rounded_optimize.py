"""Generate numerical candidates. The separate checker certifies the quantized fields."""

import argparse
from itertools import pairwise, product
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from threadpoolctl import threadpool_limits

import finite_conductivity as finite
import rounded_seed as sd
import rounded_transfer as tr


def positive_sum(a, axis):
    """Sum entries with strictly greater index along one axis."""
    return np.flip(np.cumsum(np.flip(a, axis=axis), axis=axis), axis=axis) - a


def avg_moments(L, st, w):
    """Moments of the averaged quadratic energy in each coarse element."""
    T = sd.ticks() / sd.GRID
    n = len(T) - 1
    C = np.zeros((4, n, n, 6, 6))
    xs, ws = np.polynomial.legendre.leggauss(6)
    for (di, ix, iy, x0, y0), val in st.items():
        dx, dy = tr.DIRECTIONS[di]
        xstart = ix / 48 + x0 / (48 * L)
        ystart = iy / 48 + y0 / (48 * L)
        roots = {0.0, 1.0}
        for a, b in [(xstart, dx / L), (ystart, dy / L)]:
            if b:
                rt = (T - a) / b
                roots.update(rt[(rt > 0) & (rt < 1)])
        points = sorted(roots)
        for lo, hi in pairwise(points):
            ss = (lo + hi + (hi - lo) * xs) / 2
            ww = ws * (hi - lo) / 2
            x = xstart + ss * dx / L
            y = ystart + ss * dy / L
            xx = np.searchsorted(T, xstart + (lo + hi) * dx / (2 * L), side="right") - 1
            yy = np.searchsorted(T, ystart + (lo + hi) * dy / (2 * L), side="right") - 1
            px = ((x - T[xx]) / (T[xx + 1] - T[xx]))[:, None] ** np.arange(6)
            py = ((y - T[yy]) / (T[yy + 1] - T[yy]))[:, None] ** np.arange(6)
            C[di, yy, xx] += val / (4 * tr.WEIGHT_SCALE) * ((py.T * ww) @ px)
    bulk = np.bincount(tr.DIR_INDEX, weights=(w[6] + w[9]) / (2 * tr.WEIGHT_SCALE))
    m = C[:, :, :, 1:, 1:].copy()
    m += positive_sum(C[:, :, :, 0, 1:], 1)[:, :, :, None, :]
    m += positive_sum(C[:, :, :, 1:, 0], 2)[:, :, :, :, None]
    m += positive_sum(positive_sum(C[:, :, :, 0, 0], 1), 2)[:, :, :, None, None]
    m += bulk[:, None, None, None, None]
    return m / (np.arange(1, 6)[:, None] * np.arange(1, 6)[None, :])


def solve(m):
    """Minimize the quadratic energy on the periodic biquadratic mesh."""
    t = sd.ticks() / sd.GRID
    w = np.diff(t)
    n = len(w)
    shape = np.array([[1, 0, 0], [-3, 4, -1], [2, -4, 2]]).T
    dshape = np.array([shape[:, 1], 2 * shape[:, 2], np.zeros(3)]).T

    def pol(y, x):
        return np.einsum("ai,bj->abij", y, x).reshape(9, 3, 3)

    x, y = pol(shape, dshape), pol(dshape, shape)

    def kernel(left, right):
        out = np.zeros((5, 5, 9, 9))
        for i, j, k, l in product(range(3), repeat=4):
            out[i + k, j + l] += left[:, i, j, None] * right[None, :, k, l]
        return out.reshape(25, 81)

    kx, ky, kxy = kernel(x, x), kernel(y, y), kernel(x, y) + kernel(y, x)
    W = np.zeros((n, n, 81))
    for p, (dx, dy) in enumerate(tr.DIRECTIONS):
        f = m[p].reshape(n * n, 25)
        if dx:
            W += (f @ kx).reshape(n, n, 81) * (w[:, None, None] / w[None, :, None])
        if dy:
            W += (f @ ky).reshape(n, n, 81) * (w[None, :, None] / w[:, None, None])
        if dx * dy:
            W += (f @ kxy).reshape(n, n, 81) * (dx * dy)
    W = W.reshape(n, n, 9, 9)
    nodes = sd.element_nodes(n)
    shape = (4 * n * n, 4 * n * n)
    K = coo_matrix(
        (
            W.ravel(),
            (
                np.broadcast_to(nodes[..., :, None], W.shape).ravel(),
                np.broadcast_to(nodes[..., None, :], W.shape).ravel(),
            ),
        ),
        shape=shape,
    ).tocsr()
    aff = w[None, :, None] * np.tile([0.0, 0.5, 1], 3)
    rhs = -np.bincount(nodes.ravel(), weights=(W @ aff[..., None]).ravel(), minlength=shape[0])
    v = np.zeros(shape[0])
    v[1:] = spsolve(K[1:, 1:], rhs[1:])
    u = v[nodes] + aff
    return np.rint(v.reshape(2 * n, 2 * n) * sd.POTENTIAL_SCALE).astype(np.int32), np.sum(
        u * (W @ u[..., None]).squeeze(-1)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="destination for a fresh .npz witness")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        profile = tr.checker_profile()
        w = tr.edge_weights(profile)
        data = {"profile": profile}

        def moments_at(target, r):
            side = target + (r - target) % 96
            return avg_moments(side, tr.corner_stencil(9600 + r, w), w)

        modes = (0, 12, 24, 36)
        data["far"], _ = solve(sum(moments_at(11000, r) for r in modes) / len(modes))
        for r in range(0, 48, 2):
            data[f"r{r}"], _ = solve(moments_at(6500, r))
        p, _, _ = tr.pixel_forms()
        with np.load(finite.CERTIFICATE, allow_pickle=False) as old:
            _, h = map(int, old["orders"])
        for side in (16, 20, 26):
            for name, image in zip(("A", "B"), sd.pair(side)):
                _, v = finite.solve_image(image, p, h)
                v = finite.quantize(v.reshape(side, side, -1), 2 * p * finite.TRACE_FACTOR)
                data[f"{name}{side}"] = finite.encode_trace(v)
        np.savez_compressed(args.output, **data)


if __name__ == "__main__":
    main()
