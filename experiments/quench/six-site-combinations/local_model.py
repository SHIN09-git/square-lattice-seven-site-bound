"""Exact local-data model for the two orientations of the square-lattice exchange stencil."""
from collections import defaultdict
from fractions import Fraction
from math import ceil, lcm

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog


HORIZONTAL = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))
STENCILS = (HORIZONTAL, tuple((y, x) for x, y in HORIZONTAL))
WORDS = np.arange(256)
WEIGHT = np.array([w.bit_count() for w in range(256)])
Z = ((WORDS[:, None] & WORDS) == WORDS[:, None]).astype(np.int64)
MOBIUS = Z * np.where((WEIGHT[:, None]+WEIGHT) % 2, -1, 1)
LOW = np.tile(WEIGHT <= 5, 2)


def downhill(word):
    a, b, *outer = [(word >> j) & 1 for j in range(8)]
    before = sum(v != a for v in outer[:3]) + sum(v != b for v in outer[3:])
    after = sum(v != b for v in outer[:3]) + sum(v != a for v in outer[3:])
    return int(after < before)


LOSS = np.tile([downhill(w) for w in range(256)], 2)


def geometries():
    by_shape = defaultdict(list)
    for axis, stencil in enumerate(STENCILS):
        for mask in range(256):
            xy = [(x, y) for j, (x, y) in enumerate(stencil) if mask & (1 << j)]
            x0 = min((x for x, y in xy), default=0)
            y0 = min((y for x, y in xy), default=0)
            shape = tuple(sorted((x-x0, y-y0) for x, y in xy))
            by_shape[shape].append(256*axis+mask)
    return by_shape


GEOMETRY = geometries()
GROUPS = sorted(((s, copies) for s, copies in GEOMETRY.items() if len(s) > 5),
                key=lambda item: len(item[0]))  # stable within each order: H, V, then bit mask
NAMES = tuple(("H" if copies[0] < 256 else "V") + str(copies[0] % 256)
              for _, copies in GROUPS)
SIX = NAMES[:52]
LIFT = np.zeros((512, len(GROUPS)), dtype=np.int64)
for col, (shape, copies) in enumerate(GROUPS):
    for code in copies:
        axis, mask = divmod(code, 256)
        LIFT[256*axis:256*(axis+1), col] += MOBIUS[:, mask]
assert [len(s) for s, _ in GROUPS] == [6]*52 + [7]*16 + [8]*2


def moments(words):
    return (np.asarray(words).reshape(2, 256) @ Z.T).ravel()


def observed_indices(selected):
    return [GROUPS[SIX.index(name)][1][0] for name in selected]


def model_inputs(low, selected, measured):
    """Only the reported <=5-site counts and the selected six-site counts enter here."""
    supplied = np.zeros(512, dtype=np.int64)
    supplied[LOW] = low
    selected_idx = [SIX.index(s) for s in selected]
    for j, n in zip(selected_idx, measured, strict=True):
        supplied[GROUPS[j][1]] = n
    sites = int(supplied[0])
    assert supplied[256] == sites
    free = np.array([j for j in range(len(GROUPS)) if j not in selected_idx])
    base = (supplied.reshape(2, 256) @ MOBIUS.T).ravel()
    return base, LIFT[:, free], sites


def rational_vector(values, cap):
    unique, index = np.unique(np.round(values, 10), return_inverse=True)
    q = [Fraction(float(v)).limit_denominator(cap) for v in unique]
    den = lcm(*(v.denominator for v in q))
    if den > 10**7:
        return None
    nums = [v.numerator*(den//v.denominator) for v in q]
    if max(map(abs, nums), default=0) > 2**49:
        return None
    return np.asarray(nums, dtype=np.int64)[index], den


def vertex_from_active_rows(guess, base, lift, sites):
    """Recover a rational vertex from its active constraints, then check feasibility."""
    dim = lift.shape[1]
    zero = np.flatnonzero(np.abs(base + lift @ guess) < 1e-6)
    at_lo, at_hi = np.flatnonzero(abs(guess) < 1e-6), np.flatnonzero(abs(guess-sites) < 1e-6)
    eye = np.eye(dim, dtype=np.int64)
    a = np.vstack((lift[zero], eye[at_lo], eye[at_hi]))
    b = np.r_[-base[zero], np.zeros(len(at_lo), dtype=np.int64), np.full(len(at_hi), sites)]
    if len(a) < dim:
        return None
    _, tri, ix = qr(a.T, mode="economic", pivoting=True)
    if abs(tri[dim-1, dim-1]) < 1e-9:
        return None
    ix = ix[:dim]
    matrix, rhs = a[ix].tolist(), b[ix, None].tolist()
    try:
        from flint import fmpz_mat
    except ImportError:
        from sympy import ZZ
        from sympy.polys.matrices import DomainMatrix
        sol, den = DomainMatrix.from_list(matrix, ZZ).solve_den(DomainMatrix.from_list(rhs, ZZ))
        nums = [int(row[0]) for row in sol.to_list()]
    else:
        sol, den = fmpz_mat(matrix).solve(fmpz_mat(rhs)).numer_denom()
        nums = [int(x) for x in sol.entries()]
    den = int(den)
    if den < 0:
        den, nums = -den, [-a for a in nums]
    return np.array(nums, dtype=object), den


def dual_bound(base, lift, sites, cost, coef, multipliers, scale):
    # For -D u <= base, y<=0 is a valid multiplier. Any stationarity residual
    # has a known minimum on 0<=u<=sites. Python integer dots avoid overflow.
    if np.any(multipliers > 0):
        raise ArithmeticError("Wrong sign for a dual inequality.")
    residual = scale*coef + lift.T @ multipliers
    numerator = (scale*cost + sum(int(x)*int(y) for x, y in zip(base, multipliers))
                 + sites*sum(min(0, int(r)) for r in residual))
    return Fraction(numerator, scale)


def endpoint(base, lift, sites, sign):
    cost = int(sign*(LOSS @ base))
    coef = sign*(LOSS @ lift)
    for method in ("highs-ds", "highs-ipm"):
        fit = linprog(coef, A_ub=-lift, b_ub=base, bounds=(0, sites), method=method)
        if not fit.success:
            continue
        duals = np.minimum(fit.ineqlin.marginals, 0.0)
        scale = 2**30
        scaled = np.rint(duals*scale)
        if not np.all(np.isfinite(scaled)) or np.max(np.abs(scaled)) >= 2**50:
            raise ArithmeticError("Oversized dual multipliers.")
        y = scaled.astype(np.int64)
        lower = dual_bound(base, lift, sites, cost, coef, y, scale)
        # Small rational duals often give the exact continuous, unrounded bound.
        for cap in (32, 1024):
            candidate = rational_vector(duals, cap)
            if candidate is not None:
                y1, d1 = candidate
                lower = max(lower, dual_bound(base, lift, sites, cost, coef, y1, d1))
        for cap in (128, 8192, None):
            pair = (vertex_from_active_rows(fit.x, base, lift, sites) if cap is None
                    else rational_vector(fit.x, cap))
            if pair is None:
                continue
            u, den = pair
            # Use arbitrary precision whenever the exact vertex needs it.
            u = u.astype(object)
            if min(u) < 0 or max(u) > sites*den:
                continue
            words = base.astype(object)*den + lift @ u
            if min(words) < 0:
                continue
            upper = Fraction(sign*sum(int(w) for w in words[LOSS == 1]), den)
            assert lower <= upper
            if ceil(lower) == ceil(upper):
                return sign*ceil(lower), lower, upper
    raise ArithmeticError("Could not certify a rounded endpoint.")


def interval(low, selected, measured):
    base, lift, n = model_inputs(low, selected, measured)
    lo, low_dual, low_primal = endpoint(base, lift, n, 1)
    hi, neg_high_dual, neg_high_primal = endpoint(base, lift, n, -1)
    assert lo <= hi
    return lo, hi, (low_dual, low_primal, -neg_high_primal, -neg_high_dual)
