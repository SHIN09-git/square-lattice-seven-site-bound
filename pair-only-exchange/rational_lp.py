"""Use a floating basis proposal, then certify both objective values exactly."""
from fractions import Fraction
from functools import lru_cache
from math import lcm
import highspy as hs
import numpy as np
from flint import fmpz_mat


@lru_cache(maxsize=65536)
def rational(v):
    return Fraction(v).limit_denominator(100000)


def reconstruct(v):
    vals, rev = np.unique(np.round(v, 10), return_inverse=True)
    fr = [rational(float(a)) for a in vals]
    den = lcm(*(a.denominator for a in fr))
    if den > 10**8:
        return None
    num = [a.numerator*(den//a.denominator) for a in fr]
    if max(map(abs, num)) > 2**50:
        return None
    return np.array(num, dtype=np.int64)[rev], den


def exact(g, rhs):
    v, scale = g.solve(fmpz_mat([[int(q)] for q in rhs])).numer_denom()
    scale = int(scale)
    values = [int(a) for a in v.entries()]
    if scale < 0:
        return [-q for q in values], -scale
    return values, scale


class Certified:
    def __init__(self, A, objective):
        self.A = A.tocsr().astype(np.int64)
        self.cost = objective.astype(np.int64)
        self.shape = m, n = self.A.shape
        assert m <= 512 and n == 512
        assert np.max(abs(A.data)) <= 1 and np.max(abs(self.cost)) <= 1
        h = self.model = hs.Highs()
        for k, v in (("output_flag", False), ("threads", 1), ("solver", "simplex"),
                     ("primal_feasibility_tolerance", 1e-8),
                     ("dual_feasibility_tolerance", 1e-9)):
            assert h.setOptionValue(k, v) == hs.HighsStatus.kOk
        h.addVars(n, np.zeros(n), np.full(n, hs.kHighsInf))
        h.changeColsCost(n, np.arange(n, dtype=np.int32), self.cost)
        h.addRows(m, np.zeros(m), np.zeros(m), A.nnz, A.indptr, A.indices, A.data)
        self.recovered = 0

    def quick(self, b, solution):
        # All products using int64 are sums of at most 512 terms, each
        # bounded by 2^50. Scalar objectives use arbitrary precision.
        left = reconstruct(solution.col_value)
        right = reconstruct(solution.row_dual)
        if left is None or right is None:
            return None
        x, dx = left
        y, dy = right
        if np.any(x < 0) or not np.array_equal(self.A@x, dx*b):
            return None
        if np.any(self.A.T@y > dy*self.cost):
            return None
        primal = Fraction(int(self.cost@x), dx)
        dual = Fraction(sum(int(b[i])*int(y[i]) for i in np.flatnonzero(b)), dy)
        return primal if primal == dual else None

    def from_basis(self, b):
        self.recovered += 1
        status, basis = self.model.getBasicVariables()
        assert status == hs.HighsStatus.kOk
        J = np.sort(basis[basis >= 0])
        I = np.setdiff1d(np.arange(len(b)), -1-basis[basis < 0])
        assert len(I) == len(J)
        a = self.A.toarray()
        g = fmpz_mat(a[np.ix_(I, J)].tolist())
        x, dx = exact(g, b[I])
        y, dy = exact(g.transpose(), self.cost[J])
        if min(x) < 0:
            return None
        # Python integers throughout this fallback.
        if not np.array_equal(a[:, J].astype(object)@np.array(x, dtype=object),
                              b.astype(object)*dx):
            return None
        if np.any(a[I].T.astype(object)@np.array(y, dtype=object) > self.cost.astype(object)*dy):
            return None
        p = Fraction(sum(u*int(v) for u, v in zip(x, self.cost[J])), dx)
        d = Fraction(sum(u*int(v) for u, v in zip(y, b[I])), dy)
        return p if p == d else None

    def optimum(self, measured):
        m, n = self.shape
        b = np.zeros(m, dtype=np.int64)
        b[:len(measured)] = measured
        assert max(abs(b)) <= 512**2
        h = self.model
        h.changeRowsBounds(m, np.arange(m, dtype=np.int32), b, b)
        for attempt in range(3):
            if attempt:
                h.clearSolver()
                h.setOptionValue("simplex_strategy", 4 if attempt == 1 else 1)
                h.setOptionValue("random_seed", 509+attempt)
            h.run()
            if h.getModelStatus() != hs.HighsModelStatus.kOptimal:
                continue
            value = self.quick(b, h.getSolution())
            if value is None:
                value = self.from_basis(b)
            if value is not None:
                return value
        raise ArithmeticError("No exact primal-dual match for this measurement.")
