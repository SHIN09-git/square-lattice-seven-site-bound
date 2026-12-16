"""Odd projection certificate, including exact mass and support 1/4.
Python 3.10+. This reuses the envelope definition from all-even-strict,
but does not invoke the strict feasibility test in that directory.
"""
from fractions import Fraction as F
from pathlib import Path
from runpy import run_path


def check():
    ref = Path(__file__).resolve().parents[1]/"all-even-strict"/"projection.py"
    mod = run_path(str(ref))
    n, r, d = (mod[k] for k in ("N", "R", "D"))
    weights = mod["WEIGHTS"]
    g = mod["envelope"]()
    if n % 4 or r % n or n != len(g) or min(weights) < d:
        raise ValueError("scale")
    unit = r//n
    worst = None
    boxes = 0
    for v in range(n//4, n+1):
        best = [-10*d*r]*len(weights)
        for u, cap in enumerate(g, 1):
            q = min(v*unit, cap)
            for j, k in enumerate(weights):
                val = d*u*unit+k*q-(k-d)*(r//4)
                if val > best[j]:
                    best[j] = val
            if u < v:
                continue
            boxes += 1
            # Only a strictly negative slack can discard an endpoint.
            if 2*min(best) < d*r:
                continue
            value = 2*min(best)-d*unit*(u+v-2)
            if 25*value > 3*d*r:
                raise ArithmeticError(("uncovered", u, v, F(value, d*r)))
            candidate = (value, u, v)
            worst = max(worst, candidate) if worst else candidate
    if not worst or boxes != 29161:
        raise ArithmeticError(("box count", boxes))
    print("closed support boxes", boxes, "worst", F(worst[0], d*r),
          "at", worst[1:], "PASS")


if __name__ == "__main__":
    check()
