"""Periodic two-pixel block trials for the rounded one-third-window samples."""

from fractions import Fraction
from functools import lru_cache
from itertools import chain, pairwise, product
from math import lcm
from pathlib import Path

import numpy as np
from scipy.linalg import solve as dense_solve

import finite_conductivity as fine
import rounded_seed as seed
import rounded_transfer as rt

# Block axes join centres of even-indexed pixels. An edge runs in increasing x or y.
ENDS = ((0, 1), (2, 3), (0, 2), (1, 3))
MODE_SCALE = 2**24
MODEL = Path(__file__).with_name("block_modes.npy")


def build_modes():
    """The span is freely chosen. The integral coefficients define its actual traces."""
    with np.load(fine.CERTIFICATE) as z, np.load(seed.CERTIFICATE) as r:
        p = int(z["orders"][0])
        d = 2 * p
        f = r["profile"] / rt.PROFILE_SCALE
        checker = np.r_[f[:-1], 2 - f[::-1]] - np.arange(2 * d + 1) / d
        # For a pure checkerboard the affine corrector along a line of centres has
        # zero midpoint displacement and alternating one-pixel profiles.
        checker = checker[1:-1]
        other = (np.r_[(1 - f[::-1])[:-1], 1 + f] - np.arange(2 * d + 1) / d)[1:-1]
        shapes = [checker, other]
        tracks = []
        for label in ("A", "B"):
            tr = fine.decode_trace(z[label + "96"]) / (d * fine.TRACE_FACTOR)
            for vertical in (False, True):
                t = tr.transpose(1, 0, 2) if vertical else tr
                ids = [0] + list(range(d, 2 * d - 1) if vertical else range(1, d))
                a = t[::2, ::2][:, :, ids]
                b = t[::2, 1::2][:, :, ids]
                c = np.roll(t[::2, ::2, 0], -1, axis=1)
                trace = np.concatenate([a, b, c[:, :, None]], axis=2)
                line = np.linspace(0, 1, 2 * d + 1)
                fluct = trace - trace[:, :, :1] - (trace[:, :, -1:] - trace[:, :, :1]) * line
                tracks.append(fluct[:, :, 1:-1].reshape(-1, 2 * d - 1))
        # Include the checker modes before extracting directions of empirical variation.
        base = []
        for v in shapes:
            v = v.copy()
            for u in base:
                v -= u * (v @ u)
            if np.linalg.norm(v) > 1e-7:
                base.append(v / np.linalg.norm(v))
        a = np.concatenate(tracks)
        for u in base:
            a -= (a @ u)[:, None] * u
        _, _, vt = np.linalg.svd(a, full_matrices=False)
        for v in vt:
            v = v.copy()
            for u in base:
                v -= u * (v @ u)
            if np.linalg.norm(v) > 1.0e-7:
                base.append(v / np.linalg.norm(v))
        return np.rint(np.stack(base, axis=1) * MODE_SCALE).astype(np.int32)


MATRIX_SCALE = 2**42
LIFT_SCALE = 2**24
GLOBAL_SCALE = 2**19


def integer_upper(numerator, den):
    """Round to an integer matrix and dominate its exact symmetric rounding error."""
    z = (numerator + den // 2) // den
    err = np.abs(z * den - numerator).sum(axis=1)
    di = np.diag_indices_from(z)
    z[di] += (err + den - 1) // den
    if max(abs(v) for v in z.flat) >= 2**63:
        raise OverflowError("Block form exceeds int64.")
    return np.asarray(z, dtype=np.int64)


def feasible_matrix(parts, external, denominator):
    """Calculate the energy of an admissible dyadic extension with integer matrix products."""
    ratios = [t.astype(float) / denominator for _, t in parts]
    big = sum(t.T @ (m.astype(float) / MATRIX_SCALE) @ t for (m, _), t in zip(parts, ratios))
    ext = dense_solve(big[external:, external:], -big[external:, :external], assume_a="pos")
    lifted = np.rint(ext * LIFT_SCALE)
    assert np.isfinite(lifted).all() and np.max(abs(lifted)) < 2**46
    ext = lifted.astype(np.int64).astype(object)
    gram = 0
    for m, t in parts:
        t = t.astype(object)
        b = t[:, :external] * LIFT_SCALE + t[:, external:] @ ext
        gram += b.T @ (m.astype(object) @ b)
    return integer_upper(gram, (denominator * LIFT_SCALE) ** 2)


def edge_indices(width, height, modes):
    ranges = []
    total = 3
    for k in (width, width, height, height):
        size = modes + (1 + modes) * (k > 1)
        ranges.append(np.arange(total, total + size))
        total += size
    return ranges, total


class Blocks:
    def __init__(self, modes=4):
        self.modes = modes
        self.shape_int = np.load(MODEL)[:, :modes].astype(np.int64)
        self.shape = self.shape_int / MODE_SCALE
        self.p = (len(self.shape) + 1) // 4
        self.fine_forms = []
        p, forms, den = rt.pixel_forms()
        assert p == self.p
        for raw in forms:
            self.fine_forms.append(integer_upper(raw * MATRIX_SCALE, den))
        self.base = lru_cache(maxsize=2048)(self._base)
        self.restrictions = lru_cache(maxsize=4096)(self._restrictions)
        self.form = lru_cache(maxsize=12000)(self._form)

    def _base(self, pattern):
        p = self.p
        d = 2 * p
        span = 2 * d
        m = self.modes
        ids, outer = edge_indices(1, 1, m)
        boundary = {}
        denominator = lcm(span, MODE_SCALE)
        xy = np.array(((0, 0), (span, 0), (0, span), (span, span)))
        for i, key in enumerate(xy):
            t = np.zeros(outer, dtype=np.int64)
            if i:
                t[i - 1] = denominator
            boundary[tuple(key)] = t
        for e, (u, v) in enumerate(ENDS):
            for k in range(1, span):
                t = ((span - k) * boundary[tuple(xy[u])] + k * boundary[tuple(xy[v])]) // span
                t[ids[e]] = self.shape_int[k - 1] * (denominator // MODE_SCALE)
                boundary[tuple((xy[u] * (span - k) + xy[v] * k) // span)] = t
        ux, uy, *_ = fine.boundary_layout(p)
        coords = [
            [(int(x + d * i), int(y + d * j)) for x, y in zip(ux, uy)]
            for j, i in product(range(2), repeat=2)
        ]
        internal = {
            k: i for i, k in enumerate(sorted(set(chain.from_iterable(coords)) - boundary.keys()))
        }
        parts = []
        for q, keys in enumerate(coords):
            t = np.zeros((len(keys), outer + len(internal)), dtype=np.int64)
            for i, k in enumerate(keys):
                if k in boundary:
                    t[i, :outer] = boundary[k]
                else:
                    t[i, outer + internal[k]] = denominator
            i, j = q % 2, q // 2
            code = sum(
                ((pattern >> ((j + dy) * 3 + i + dx)) & 1) << n
                for n, (dx, dy) in enumerate(rt.CORNERS)
            )
            parts.append((self.fine_forms[code], t[1:] - t[0]))
        return feasible_matrix(parts, outer, lcm(span, MODE_SCALE))

    def _restrictions(self, w, h, xsplit):
        m = self.modes
        length = w if xsplit else h
        cut = length // 2
        denominator = length**2
        outside, n = edge_indices(w, h, m)
        transverse = h if xsplit else w
        shared = m + (1 + m) * (transverse > 1)
        eye = np.eye(n + shared, dtype=np.int64)
        corners = [np.zeros(n + shared, dtype=np.int64), *eye[:3]]
        edge = [eye[ii] for ii in outside]
        axis_edges = (0, 1) if xsplit else (2, 3)
        cut_nodes = []
        for e in axis_edges:
            a, b = ENDS[e]
            cut_nodes.append(
                length * (length - cut) * corners[a]
                + length * cut * corners[b]
                + 4 * cut * (length - cut) * edge[e][0]
            )

        def subedge(e, start, k):
            src = edge[e]
            # Mode order: quadratic macro correction, m constant amplitudes, m linear ones.
            # For one elementary edge only the m values at its midpoint survive.
            const = denominator * src[1 : 1 + m] + length * (2 * start + k - length) * src[1 + m :]
            return (
                np.vstack((k * k * src[:1], const, k * length * src[1 + m :])) if k > 1 else const
            )

        common = denominator * eye[n:]
        corners = [denominator * c for c in corners]
        out = []
        for child, (start, k) in enumerate(((0, cut), (cut, length - cut))):
            ce = [denominator * s for s in edge]
            for e in axis_edges:
                ce[e] = subedge(e, start, k)
            if xsplit:
                cr = (
                    [corners[0], cut_nodes[0], corners[2], cut_nodes[1]]
                    if not child
                    else [cut_nodes[0], corners[1], cut_nodes[1], corners[3]]
                )
                ce[3 if not child else 2] = common
            else:
                cr = (
                    [corners[0], corners[1], cut_nodes[0], cut_nodes[1]]
                    if not child
                    else [cut_nodes[0], cut_nodes[1], corners[2], corners[3]]
                )
                ce[1 if not child else 0] = common
            out.append(np.vstack(([v - cr[0] for v in cr[1:]], *ce)))
        return out, n

    def _form(self, w, h, pat):
        if w == 1 and h == 1:
            return self.base(pat)
        xsplit = w >= h
        if xsplit:
            cut = w // 2
            sizes = [(cut, h), (w - cut, h)]
        else:
            cut = h // 2
            sizes = [(w, cut), (w, h - cut)]
        maps, n = self.restrictions(w, h, xsplit)
        return feasible_matrix(
            [(self.form(*s, pat), t) for s, t in zip(sizes, maps)], n, (w if xsplit else h) ** 2
        )


def mesh(side, rate=1.75, resolution=None):
    """Two-pixel rectangles with constant 3x3 bitmap inside each mesh element."""
    n = side // 2
    breaks = {0, n}
    for parts in rt.patches(side):
        for rect in parts:
            for t in rect[:4]:
                breaks.update((t // 2, (t + 1) // 2, (t - 1) // 2))
    breaks = sorted(z for z in breaks if 0 <= z <= n)
    ticks = set(breaks)
    for a, b in pairwise(breaks):
        d = 1
        while 2 * d < b - a:
            ticks.update((a + d, b - d))
            d = max(d + 1, round(rate * d))
    if resolution:
        cap = max(1, n // resolution)
        initial = sorted(ticks)
        for a, b in pairwise(initial):
            pieces = (b - a + cap - 1) // cap
            ticks.update(a + (b - a) * i // pieces for i in range(1, pieces))
    return np.array(sorted(ticks))


def patterns(side, ticks):
    x, y = ticks[None, :-1] * 2, ticks[:-1, None] * 2
    t = np.zeros((len(y), x.size), int)
    for dy, dx in product(range(3), repeat=2):
        phase = np.full(t.shape, (dx + dy) % 2)
        for half in rt.patches(side):
            for l, r, b, top, c in half:
                phase[(x + dx >= l) & (x + dx < r) & (y + dy >= b) & (y + dy < top)] = c
        t += phase << (3 * dy + dx)
    return t


def global_layout(w, m):
    n = len(w)
    y, x = np.indices((n, n))
    corners = [((y + j) % n) * n + (x + i) % n for i, j in rt.CORNERS]
    sizes = m + (1 + m) * (w > 1)
    ea = np.broadcast_to(sizes, (n, n))
    eb = ea.T
    ai = n * n + np.cumsum(ea.ravel()).reshape(n, n) - ea
    bi = n * n + ea.sum() + np.cumsum(eb.ravel()).reshape(n, n) - eb
    return (
        corners,
        (ai, np.roll(ai, -1, axis=0), bi, np.roll(bi, -1, axis=1)),
        int(n * n + ea.sum() + eb.sum()),
    )


def actual_groups(ticks, pat, blocks):
    w = np.diff(ticks)
    n = len(w)
    corners, starts, _ = global_layout(w, blocks.modes)
    keys = np.stack(np.broadcast_arrays(w[None, :], w[:, None], pat), -1).reshape(-1, 3)
    unique, labels = np.unique(keys, axis=0, return_inverse=True)
    labels = labels.reshape(n, n)
    for group, (sx, sy, pattern) in enumerate(unique):
        sx, sy, pattern = map(int, (sx, sy, pattern))
        mask = labels == group
        edge, _ = edge_indices(sx, sy, blocks.modes)
        ids = np.column_stack(
            [c[mask] for c in corners]
            + [s[mask] + i for s, idx in zip(starts, edge) for i in range(len(idx))]
        )
        aff = np.zeros(ids.shape[1] - 1, dtype=np.int64)
        aff[[0, 2]] = 2 * sx
        yield mask, ids, blocks.form(sx, sy, pattern), aff, edge


def bulk_edges(pat, halo):
    # Free the full trace space on interfaces, and through a halo of neighbouring blocks.
    base = np.isin(pat, [0, 170, 341, 511])
    bad = ~base
    for axis in (0, 1):
        bad |= (pat != np.roll(pat, -1, axis)) | (pat != np.roll(pat, 1, axis))
    for _ in range(halo):
        prev = bad.copy()
        for axis in (0, 1):
            bad |= np.roll(prev, 1, axis) | np.roll(prev, -1, axis)
    fixed = np.where(bad, -1, pat)
    horiz = np.where(fixed == np.roll(fixed, 1, axis=0), fixed, -1)
    vert = np.where(fixed == np.roll(fixed, 1, axis=1), fixed, -1)
    return (horiz, np.roll(horiz, -1, axis=0), vert, np.roll(vert, -1, axis=1))


def bulk_coefficients(blocks):
    with np.load(seed.CERTIFICATE) as r:
        f = r["profile"] / rt.PROFILE_SCALE
    d = len(f) - 1
    c = (np.r_[f[:-1], 2 - f[::-1]] - np.arange(2 * d + 1) / d)[1:-1]
    return {
        170: np.linalg.lstsq(blocks.shape, c, rcond=None)[0],
        341: np.linalg.lstsq(
            blocks.shape,
            (np.r_[(1 - f[::-1])[:-1], 1 + f] - np.arange(2 * d + 1) / d)[1:-1],
            rcond=None,
        )[0],
    }


def solve_cell(ticks, pat, blocks, keep=False, halo=None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    w = np.diff(ticks)
    side = int(2 * ticks[-1])
    m = blocks.modes
    _, _, ndof = global_layout(w, m)
    classification = bulk_edges(pat, halo) if halo is not None else [np.full_like(pat, -1)] * 4
    checker = bulk_coefficients(blocks)
    rows = []
    cols = []
    data = []
    rhs = np.zeros(ndof)
    groups = []
    recon = []
    for mask, allids, M, aff, edge in actual_groups(ticks, pat, blocks):
        groups.append((allids, M, aff))
        kinds = np.stack([c[mask] for c in classification], axis=1)
        cases, labels = np.unique(kinds, axis=0, return_inverse=True)
        lengths = [int(aff[0]) // 2] * 2 + [int(np.diff(ticks)[np.nonzero(mask)[0][0]])] * 2
        for i, flags in enumerate(cases):
            full = allids[labels == i]
            T = np.eye(len(M) + 1)
            for e, flag in enumerate(flags):
                if flag < 0:
                    continue
                k = lengths[e]
                en = edge[e] + 1
                const = en[int(k > 1) : int(k > 1) + m]
                lin = en[1 + m :] if k > 1 else []
                T[const] = 0
                if k > 1:
                    T[lin] = 0
                if flag in checker:
                    u, v = ENDS[e]
                    c = checker[flag] / (2 * k)
                    T[const, u] = -c
                    T[const, v] = c
                    if k > 1:
                        T[lin, en[0]] = -4 * c
            active = np.flatnonzero(np.any(T != 0, axis=0))
            T = T[:, active]
            D = T[1:].copy()
            D[:3] -= T[:1]
            Q = D.T @ (M.astype(float) / MATRIX_SCALE) @ D
            af = np.r_[0, aff][active]
            ids = full[:, active]
            load = -(Q @ af)
            for k in range(len(load)):
                np.add.at(rhs, ids[:, k], load[k])
            sz = (len(ids), len(Q), len(Q))
            rows.append(np.broadcast_to(ids[:, :, None], sz).ravel())
            cols.append(np.broadcast_to(ids[:, None, :], sz).ravel())
            data.append(np.broadcast_to(Q, sz).ravel())
            recon.append((full, ids, T, af, np.r_[0, aff]))
    mat = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)
    ).tocsr()
    del data, rows, cols
    active = np.flatnonzero(mat.diagonal() > 0)
    assert active[0] == 0
    active = active[1:]
    v = np.zeros(ndof)
    v[active] = spsolve(mat[active, :][:, active], rhs[active], permc_spec="MMD_AT_PLUS_A")
    # On each shared edge assign one common global micro trace, then quantize it.
    values = np.zeros(ndof, dtype=np.int64)
    for full, ids, T, af, fa in recon:
        phys = (v[ids] + af) @ T.T - fa
        values[full] = np.rint(phys * GLOBAL_SCALE).astype(np.int64)
    return evaluate_groups(groups, values, side, keep)


def verify_field(ticks, pat, blocks, values):
    _, _, ndof = global_layout(np.diff(ticks), blocks.modes)
    assert values.dtype == np.int64 and values.shape == (ndof,)
    assert -(2**50) < int(values.min()) <= int(values.max()) < 2**50
    return evaluate_groups(
        ((ids, M, aff) for _, ids, M, aff, _ in actual_groups(ticks, pat, blocks)),
        values,
        int(2 * ticks[-1]),
    )


def evaluate_groups(groups, values, side, keep=False):
    q = GLOBAL_SCALE
    total = 0
    for ids, M, aff in groups:
        diff = values[ids[:, 1:]].copy()
        diff[:, :3] -= values[ids[:, 0], None]
        diff += aff * q
        cov = fine.integer_gram(diff)
        total += sum((cov * M).ravel())
    upper = Fraction(int(total), MATRIX_SCALE * q * q * side**2)
    return (upper, values) if keep else upper
