"""Bound downhill probability on the terminal configurations in the quench archives.

From this directory run: python terminal_orders.py
Requires NumPy, SciPy and python-flint (or SymPy). The LP uses only supplied moments for the two
oriented eight-site neighborhoods. Translated copies of any subset must agree.
The relaxed extrema concern real local frequency tables. Actual downhill-bond
counts are integers. Each inward rounding of a relaxed endpoint is certified
by exact feasible primal and dual bounds.
"""
import argparse
import csv
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache
from math import ceil, lcm
from pathlib import Path

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog
from scipy.sparse import block_diag, csr_matrix, vstack

from analyze import FLAG, STENCILS


# A row of Z counts occurrences with B on every site of its mask.
# All labelled marginal counts on that subset follow by inclusion-exclusion.
WORDS = np.arange(256)
Z = ((WORDS[:, None] & WORDS) == WORDS[:, None]).astype(np.int64)
ORDER = np.array([int(s).bit_count() for s in WORDS])
LOSS = np.tile(FLAG, 2)


def translations():
    groups = defaultdict(list)
    for orientation, stencil in enumerate(STENCILS):
        for mask in range(256):
            sites = [(x, y) for i, (x, y) in enumerate(stencil) if mask & (1 << i)]
            left = min((x for x, y in sites), default=0)
            bottom = min((y for x, y in sites), default=0)
            key = tuple(sorted((x-left, y-bottom) for x, y in sites))
            groups[key].append(256*orientation+mask)
    return groups


GEOMETRY = translations()
INVERSE_Z = Z * np.where((ORDER[:, None] + ORDER) % 2, -1, 1)


def observed_indices(order, extra):
    known = np.tile(ORDER <= order, 2)
    if extra is not None:
        known[extra] = True
    return np.flatnonzero(known)


def constraints(order, extra=None):
    local = block_diag((csr_matrix(Z), csr_matrix(Z)), format="csr")
    observed = observed_indices(order, extra)
    rows = [local[observed]]
    # Lower-order copies already have equal supplied counts. For unmeasured
    # moments impose equality wherever two placements are translations.
    for shape, occurrences in GEOMETRY.items():
        if len(shape) > order and len(occurrences) > 1:
            rows.extend(local[i] - local[occurrences[0]] for i in occurrences[1:])
    return observed, vstack(rows, format="csr")


@lru_cache(maxsize=65536)
def rational(value, cap):
    return Fraction(value).limit_denominator(cap)


def integer_vector(values, cap):
    unique, ix = np.unique(np.round(values, 10), return_inverse=True)
    fractions = [rational(float(v), cap) for v in unique]
    denominator = lcm(*(f.denominator for f in fractions))
    # Check integer products below in int64, rejecting any oversized candidate.
    if denominator > 100_000_000:
        raise ValueError("Incompatible common denominator.")
    numerators = [f.numerator * (denominator//f.denominator) for f in fractions]
    return np.asarray(numerators, dtype=np.int64)[ix], denominator


@lru_cache(maxsize=None)
def missing_directions(order, extra):
    groups = [copies for shape, copies in GEOMETRY.items()
              if len(shape) > order and extra not in copies]
    lift = np.zeros((512, len(groups)), dtype=np.int64)
    for col, copies in enumerate(groups):
        for occurrence in copies:
            orientation, subset = divmod(occurrence, 256)
            lift[256*orientation:256*(orientation+1), col] += INVERSE_Z[:, subset]
    return lift


def exact_vertex(floating, order, b, c, extra):
    # Known subset counts fix an affine space. One free count per unobserved
    # translation class spans it via binary inclusion-exclusion. At a basic
    # solution the zero word counts supply enough equalities to recover it.
    observed = observed_indices(order, extra)
    given = np.zeros(512, dtype=np.int64)
    given[observed] = b[:len(observed)]
    if extra is not None:
        copies = next(copies for copies in GEOMETRY.values() if extra in copies)
        given[copies] = given[extra]
    baseline = (given.reshape(2, 256) @ INVERSE_Z.T).ravel()
    lift = missing_directions(order, extra)
    active = np.flatnonzero(np.abs(floating) < 1e-7)
    d = lift.shape[1]
    if len(active) < d:
        return None
    _, triangular, perm = qr(lift[active].T, mode="economic", pivoting=True)
    if abs(triangular[d-1, d-1]) < 1e-9:
        return None
    selected = active[perm[:d]]
    matrix, rhs = lift[selected].tolist(), (-baseline[selected, None]).tolist()
    try:
        from flint import fmpz_mat
    except ImportError:
        from sympy import ZZ
        from sympy.polys.matrices import DomainMatrix
        solution, den = DomainMatrix.from_list(matrix, ZZ).solve_den(DomainMatrix.from_list(rhs, ZZ))
        values = [int(row[0]) for row in solution.to_list()]
    else:
        solution, den = fmpz_mat(matrix).solve(fmpz_mat(rhs)).numer_denom()
        values = [int(x) for x in solution.entries()]
    den = int(den)
    if den < 0:
        den, values = -den, [-v for v in values]
    x = baseline.astype(object)*den + lift @ np.array(values, dtype=object)
    if min(x) < 0:
        return None
    # Independently recover the moments, including the shared translated copies.
    m = (x.reshape(2, 256) @ Z.T).ravel()
    assert np.array_equal(m[observed], given[observed].astype(object)*den)
    assert all(all(m[i] == m[copies[0]] for i in copies) for copies in GEOMETRY.values())
    return Fraction(sum(v*int(w) for v, w in zip(x, c)), den)


def checked_ceil_minimum(a, b, c, sites, order, extra):
    for method in ("highs-ds", "highs-ipm"):
        fit = linprog(c, A_eq=a, b_eq=b, bounds=(0, None), method=method)
        if not fit.success:
            raise RuntimeError(fit.message)
        # Round dual coefficients, then remove the largest constraint violation
        # per orientation. Each orientation has exactly 'sites' total mass.
        scale = 2**28
        scaled = np.rint(fit.eqlin.marginals*scale)
        if np.max(np.abs(scaled)) > 2**53:
            raise ArithmeticError("Dual coefficients exceed the integer safety bound.")
        y = scaled.astype(np.int64)
        residuals = (a.T @ y - scale*c).reshape(2, 256).max(axis=1)
        numerator = sum(int(v)*int(w) for v, w in zip(b, y)) - sites*sum(map(int, residuals))
        dual = Fraction(numerator, scale)
        rounded_lower = ceil(dual)
        for cap in (128, 2048, 32768):
            try:
                x, dx = integer_vector(fit.x, cap)
            except ValueError:
                continue
            if max(map(abs, x)) > 2**53:
                continue
            if np.any(x < 0) or not np.array_equal(a @ x, dx*b):
                continue
            primal = Fraction(sum(int(v)*int(w) for v, w in zip(c, x)), dx)
            assert dual <= primal
            if rounded_lower == ceil(primal):
                return rounded_lower
        primal = exact_vertex(fit.x, order, b, c, extra)
        assert primal is None or dual <= primal
        if primal is not None and ceil(primal) == rounded_lower:
            return rounded_lower
    raise ArithmeticError("Could not certify the integer rounding of the endpoint.")


def bounds(problem, moments, bonds, order, extra=None):
    observed, a = problem
    b = np.zeros(a.shape[0], dtype=np.int64)
    b[:len(observed)] = moments
    lo = checked_ceil_minimum(a, b, LOSS, bonds//2, order, extra)
    hi = -checked_ceil_minimum(a, b, -LOSS, bonds//2, order, extra)
    return Fraction(lo, bonds), Fraction(hi, bonds)


def endpoint_rows(data, sizes):
    orders = (4, 5, 6)
    systems = {k: constraints(k) for k in orders}
    for filename in ("trajectories.npz", "size-check.npz"):
        with np.load(data/filename, allow_pickle=False) as raw:
            plan, last = raw["plan"], raw["times"][-1]
            hist = raw["hist"][:, -1].astype(np.int64)
            downhill = raw["obs"][:, -1, list(raw["obs_names"]).index("down")]
        for (length, code, rep), words, down in zip(plan, hist, downhill):
            length = int(length)
            if sizes and length not in sizes:
                continue
            n = 2*length**2
            truth = Fraction(int(down), n)
            all_moments = (words @ Z.T).ravel()
            assert int(LOSS @ words.ravel()) == down
            for copies in GEOMETRY.values():
                assert np.all(all_moments[copies] == all_moments[copies[0]])
            intervals = []
            for k in orders:
                observed, _ = systems[k]
                lo, hi = bounds(systems[k], all_moments[observed], n, k)
                assert lo <= truth <= hi
                if intervals:
                    assert intervals[-1][0] <= lo <= hi <= intervals[-1][1]
                intervals.append((lo, hi))
            if rep == 0:
                print(f"L={length} T/Tc={code/100:g} at {int(last)} sweeps", flush=True)
            yield [length, code/100, int(rep), int(last), str(truth),
                   *(str(x) for pair in intervals for x in pair)]


def single_shape_rows(data):
    """The fixed example is L=128, T/Tc=0.8, replica 0, at the final time."""
    with np.load(data/"trajectories.npz", allow_pickle=False) as raw:
        i, = np.flatnonzero((raw["plan"] == [128, 80, 0]).all(axis=1))
        words = raw["hist"][i, -1].astype(np.int64)
    witness = Path(__file__).parent/"results"/"five_site_local_witness.csv"
    saved = np.loadtxt(witness, delimiter=",", skiprows=1, dtype=np.int64)
    np.testing.assert_array_equal(saved[:, 0], WORDS)
    np.testing.assert_array_equal(saved[:, 1:3].T, words)
    alt = saved[:, 3:5].T
    assert min(alt.ravel()) >= 0 and int(LOSS @ alt.ravel()) == 133
    assert int(LOSS @ words.ravel()) == 149
    for orientation in range(2):
        for mask in np.flatnonzero(ORDER == 5):
            difference = np.zeros(256, dtype=np.int64)
            np.add.at(difference, WORDS & mask, alt[orientation] - words[orientation])
            assert not np.any(difference)
    m_alt = (alt @ Z.T).ravel()
    assert all(np.all(m_alt[copies] == m_alt[copies[0]]) for copies in GEOMETRY.values())
    moments = (words @ Z.T).ravel()
    bonds = 2*128**2
    for shape, copies in GEOMETRY.items():
        if len(shape) == 6:
            extra = copies[0]
            problem = constraints(5, extra)
            lo, hi = bounds(problem, moments[problem[0]], bonds, 5, extra)
            assert lo <= Fraction(149, bonds) <= hi
            orientation, mask = divmod(extra, 256)
            yield ["H" if orientation == 0 else "V", mask,
                   " ".join(f"({x},{y})" for x, y in shape), int(lo*bonds), int(hi*bonds)]


def write_csv(path, columns, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/terminal_order_bounds.csv"))
    parser.add_argument("--sizes", type=int, nargs="+", help="Optionally select lattice sizes.")
    args = parser.parse_args()
    rows = list(endpoint_rows(args.data, args.sizes))
    write_csv(args.output, ["L", "T_over_Tc", "replica", "sweeps", "p",
              "p4_lo", "p4_hi", "p5_lo", "p5_hi", "p6_lo", "p6_hi"], rows)
    print(f"Certified all six endpoints for each of {len(rows)} terminal configurations.")
    if not args.sizes or 128 in args.sizes:
        singles = list(single_shape_rows(args.data))
        write_csv(args.output.with_name("single_six_shapes.csv"),
                  ["orientation", "mask", "sites_up_to_translation", "downhill_lo", "downhill_hi"],
                  singles)
        print(f"Verified the integer witness and checked {len(singles)} single six-site shapes.")
