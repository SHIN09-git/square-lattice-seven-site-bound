"""Rebuild rational trial potentials, including the two independent dual samples."""
import sys
from fractions import Fraction as F
from math import lcm
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from samples import images

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'conductivity-window-bounds'))
import finite_conductivity as fc  # existing trial space, quadrature and exact energy

if not __debug__:
    raise RuntimeError("assertions required")

P, H = (5, 10) if '--coarse' in sys.argv else (6, 12)
BOUNDS = {
    'A': ((253616343, 253616344), (253085139, 253085141), (531203, 531204)),
    'B': ((251374387, 251374389), (251768159, 251768160), (-393772, -393771)),
    'C': ((254822417, 254822418), (258085441, 258085442), (-3263025, -3263023)),
}


def integers(polys, width):
    den = lcm(*(v.denominator for r in polys for v in r))
    return np.array([[int(t*den) for t in row]+[0]*(width-len(row)) for row in polys],
                    dtype=object), den


def square_probe(code, differences, ext):
    """Direct nonnegative-square polynomial integral on all eight sectors of a cell."""
    b, d = fc.BETA.numerator, fc.BETA.denominator
    radial, rd = integers(fc.radial_basis(H), H+1)
    angular, ad = integers(fc.angular_basis(P), P+1)
    # Work in units of one integer trace tick, relative to the first trace value.
    scale = fc.EXTENSION_SCALE
    vals = ext.astype(object) @ differences
    angular_nodes = np.array([0, *differences], dtype=object)*scale-vals[0]
    nodes = np.vstack((angular_nodes, vals[1:].reshape(H-1, 8*P)))
    den = lcm(*range(1, 2*max(H, P)+2))
    total = 0
    for j, bit in enumerate((0, 1, 1, 3, 3, 2, 2, 0)):
        indices = [(j*P+t) % (8*P) for t in range(P+1)]
        if j % 2 == 0:
            indices.reverse()
        poly = radial.T @ nodes[:, indices] @ angular
        assert not np.any(poly[0])
        # (b*s*u_s - d*t*u_t)^2 + (d*u_t)^2, divided by b*d*s.
        first = [(i, k, (b*i-d*k)*poly[i, k]) for i in range(1, H+1) for k in range(P+1)]
        second = [(i, k-1, d*k*poly[i, k]) for i in range(1, H+1) for k in range(1, P+1)]
        energy = sum(v*w*(den//(i+a))*(den//(k+c+1))
                     for terms in (first, second) for i, k, v in terms for a, c, w in terms)
        assert energy >= 0
        total += (1+15*((code >> bit) & 1))*energy
    return F(total, 4*b*d*(den*scale*rd*ad)**2)


def audit_tiles(grid, trace, extensions, matrices, denominator, seen):
    """A second indexing of all four cell edges; check each observed code once."""
    n = len(grid)
    d = 2*P
    wrap = np.roll
    base = trace[:, :, :1]
    east = np.concatenate([trace[:, :, :d], wrap(base, -1, axis=1)], axis=-1)
    north = np.concatenate([base, trace[:, :, d:], wrap(base, -1, axis=0)], axis=-1)
    # Walk around the cell, adding its local affine x coordinate in trace ticks.
    east += fc.TRACE_FACTOR*np.arange(d+1)
    sides = [east, wrap(north, -1, axis=1)+d*fc.TRACE_FACTOR,
             wrap(east, -1, axis=0)[:, :, ::-1], north[:, :, ::-1]]
    for j in range(4):
        assert np.array_equal(sides[j][:, :, -1], sides[(j+1) % 4][:, :, 0])
    boundary = np.concatenate([a[:, :, :-1] for a in sides], axis=-1)
    nodes, codes, x = fc.tile_geometry(grid, P)
    expected = trace.ravel()[nodes]+fc.TRACE_FACTOR*x
    assert np.array_equal(boundary.reshape(n*n, 8*P), expected)
    chk = grid+2*wrap(grid, -1, axis=1)+4*wrap(grid, -1, axis=0)+8*wrap(grid, (-1, -1), (0, 1))
    assert np.array_equal(chk.ravel(), codes)
    for code in np.unique(codes):
        code = int(code)
        if code in seen:
            continue
        i = np.flatnonzero(codes == code)[-1]
        v = (expected[i, 1:]-expected[i, 0]).astype(object)
        assert square_probe(code, v, extensions[code]) == F(v @ matrices[code] @ v, denominator)
        seen.add(code)


def trial(grid, extensions, matrices, denominator, seen):
    n = len(grid)
    _, values = fc.solve_image(grid, P, H)
    trace = fc.quantize(values.reshape(n, n, -1), 2*P*fc.TRACE_FACTOR)
    packed = fc.encode_trace(trace)
    assert np.array_equal(fc.decode_trace(packed), trace)
    audit_tiles(grid, trace.astype(np.int64), extensions, matrices, denominator, seen)
    result = fc.exact_energy(grid, P, packed, matrices, denominator)
    assert isinstance(result, F) and result > 0
    return result


def interval(bounds):
    lo, hi = bounds
    return lo*10**9//1, -((-hi*10**9)//1)


def main():
    ext = np.stack([fc.quantize(fc.local_trial(P, H, c)[1], fc.EXTENSION_SCALE) for c in range(16)])
    matrices, denom = fc.exact_local_matrices(P, H, ext)
    seen = set()
    for tag in ('A', 'B', 'C'):
        values = []
        for spin in images(tag):
            grid = (np.array(spin, dtype=np.int64)+1)//2
            assert np.array_equal(grid, grid.T[:, (-np.arange(len(grid))) % len(grid)])
            assert 2*grid.sum() == grid.size
            u, v = [trial(g, ext, matrices, denom, seen) for g in (grid, 1-grid)]
            assert u*v >= 1
            values.append((1/(4*v), u/4))
        (a, b), (c, d) = values
        gap = (a-d, b-c)
        assert (gap[0] > 0 or gap[1] < 0) and min(map(abs, gap)) > F(1, 25000)
        enc = [interval(t) for t in [*values, gap]]
        print(tag, "x 10^9: k0 / k1 / k0-k1", enc)
        if P == 6:
            for (lo, hi), (l, r) in zip(enc, BOUNDS[tag]):
                assert l <= lo <= hi <= r
    print("independently reintegrated cell types", len(seen))
    assert seen == set(range(16))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
