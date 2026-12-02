"""Verify the all-even one-third-window conductivity bound. Requires NumPy."""

import argparse
from fractions import Fraction as F
from pathlib import Path

import numpy as np

import rounded_seed as seed
import rounded_transfer as transfer

FIRST = 6692
TAIL = 11000


def gap(upper):
    if upper <= 0:
        raise ValueError("A variational upper bound must be positive.")
    return (1 / upper - upper) / 4


def verify(archive, small_only):
    transfer.verify_geometry()
    weights = transfer.edge_weights(archive["profile"])
    transfer.verify_stencil(weights)
    transfer.small_gaps(archive)
    if small_only:
        return
    factor = seed.GRID // 48
    stencils = {}
    for r in range(0, 96, 2):
        stencil = transfer.corner_stencil(9600 + r, weights)
        first = FIRST + (r - FIRST) % 96
        assert stencil == transfer.corner_stencil(9696 + r, weights)
        assert stencil == transfer.corner_stencil(first, weights)
        stencils[r] = stencil

    tables, den = transfer.prefix_tables(archive["far"])
    far = {}
    tail_upper = F(0)
    for r, st in stencils.items():
        p, minimum = transfer.energy_polynomial(st, tables, den, weights)
        n = TAIL + (r - TAIL) % 96
        assert minimum <= n
        bound = transfer.bernstein_upper(p, F(factor, n))
        assert gap(bound) > F(1, 25000)
        tail_upper = max(tail_upper, bound)
        far[r] = (p, minimum)
    del tables
    print(f"All 48 infinite residue classes certified from L={TAIL}.", flush=True)

    finite_upper = F(0)
    critical = visited = direct = 0
    for j in range(0, 48, 2):
        tables, den = transfer.prefix_tables(archive[f"r{j}"])
        for r in (j, j + 48):
            st = stencils[r]
            p, minimum = transfer.energy_polynomial(st, tables, den, weights)
            far_p, far_min = far[r]
            assert minimum == far_min
            for n in range(FIRST + (r - FIRST) % 96, TAIL, 96):
                if n >= minimum:
                    x = F(factor, n)
                    e = min(transfer.evaluate(p, x), transfer.evaluate(far_p, x))
                else:
                    e = transfer.point_energy(n, st, tables, den, weights)
                    direct += 1
                assert gap(e) > F(1, 25000), f"Undecided at {n}"
                if e > finite_upper:
                    finite_upper, critical = e, n
                visited += 1
            # Integrate one whole residue representative by both exact formulas.
            if r in (8, 42):
                n = 9600 + r
                assert transfer.evaluate(p, F(factor, n)) == transfer.point_energy(
                    n, st, tables, den, weights
                )
        del tables
    assert visited == (TAIL - FIRST) // 2
    worst = max(tail_upper, finite_upper)
    print(f"{visited} finite even sizes certified, including {direct} direct integrations.")
    print(f"Weakest finite bound at L={critical}.")
    print(f"All-even gap x 1e5 >= {transfer.finite.display_endpoint(gap(worst), False)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--certificate", type=Path, default=seed.CERTIFICATE)
    parser.add_argument(
        "--small", action="store_true", help="check geometry and the three small gaps"
    )
    args = parser.parse_args()
    with np.load(args.certificate, allow_pickle=False) as witness:
        verify(witness, args.small)
