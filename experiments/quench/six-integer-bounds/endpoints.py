"""Sharp integer-table endpoints from local moments of order at most six.

Requires Python >= 3.10, NumPy and SciPy. Check a primal, rational dual,
and when needed a complete integer split tree; no MILP solver. Do not use -O.
"""
import argparse
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from math import ceil, lcm
from pathlib import Path
import csv
import warnings

import numpy as np
from scipy.optimize import linprog

if not __debug__:
    raise RuntimeError("assertions must be enabled")
warnings.filterwarnings("ignore", message="Unrecognized options detected.*threads.*")

HERE = Path(__file__).resolve().parent
WORDS = np.arange(256, dtype=np.int64)
ORDER = np.array([v.bit_count() for v in range(256)])
ZETA = ((WORDS[:, None] & WORDS) == WORDS[:, None]).astype(np.int64)
INV = ZETA * (1 - 2 * ((ORDER[:, None] + ORDER) % 2))
assert np.array_equal(ZETA @ INV, np.eye(256, dtype=np.int64))
D = INV[:, ORDER > 6]
GIVEN = ORDER <= 6
H = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))


def score(w):
    bits = [(w >> i) & 1 for i in range(8)]
    return int(bits[0] != bits[1] and sum(bits[i] != bits[(i-2)//3] for i in range(2, 8)) >= 4)


Y = np.array([score(w) for w in range(256)], dtype=np.int64)
C = np.array([-1] * 8 + [2], dtype=np.int64)
assert Y.sum() == 44 and np.array_equal(Y @ D, 10*C)
assert np.array_equal(D + D[::-1], np.outer(1 - 2*(ORDER % 2), C))


def copies():
    groups = {}
    for o, st in enumerate((H, [(y, x) for x, y in H])):
        for w in range(256):
            pts = [z for i, z in enumerate(st) if (w >> i) & 1]
            a = min((x for x, y in pts), default=0)
            b = min((y for x, y in pts), default=0)
            key = tuple(sorted((x-a, y-b) for x, y in pts))
            groups.setdefault(key, []).append((o, w))
    assert all(len(v) == 1 for k, v in groups.items() if len(k) > 6)
    return [v for v in groups.values() if len(v) > 1]


COPIES = copies()
OPTS = {"threads": 1}


@lru_cache(maxsize=100_000)
def approx(x):
    # For 0,+/-1 nine-column rows any 9x9 subdeterminant is <= 3**9.
    # This cap only guides the search; exact checks below decide.
    return Fraction(x).limit_denominator(65536)


def integral(values):
    out = np.rint(values).astype(np.int64)
    assert np.max(np.abs(out), initial=0) <= 10**8
    return out


def rational(values):
    ids = np.flatnonzero(np.abs(values) > 1e-8)
    fs = [approx(float(values[i])) for i in ids]
    den = lcm(*(z.denominator for z in fs))
    assert den <= 10**6
    vec = [0] * len(values)
    for i, f in zip(ids, fs):
        vec[i] = int(f.numerator) * (den // f.denominator)
    assert max(map(abs, vec), default=0) <= 10**14
    return np.array(vec, dtype=np.int64), den


def witness(z, d, b, mat):
    # Every right-hand side <= 1e8, d<=1e6, |z_i|<=1e14,
    # nine columns |a_ij|<=1. Dual dot with b uses unbounded integers.
    assert len(mat) < 1024
    assert np.all(mat @ z + d*b >= 0)


def dot(y, b):
    return sum(int(y[i])*int(b[i]) for i in np.flatnonzero(y))


def lp(cost, b, mat, counts):
    assert len(mat) < 1024 and np.max(np.abs(b)) <= 10**8
    counts["lp"] += 1
    res = linprog(cost, A_ub=-mat, b_ub=b, bounds=(None, None), method="highs-ds", options=OPTS)
    if res.status == 2:
        aux = linprog(b, A_eq=np.vstack([mat.T, np.ones(len(mat))]),
                      b_eq=[0]*9+[1], bounds=(0, None), method="highs-ds", options=OPTS)
        assert aux.success
        y, _ = rational(aux.x)
        assert np.all(y >= 0) and np.all(mat.T @ y == 0) and dot(y, b) < 0
        counts["farkas"] += 1
        return None
    assert res.success, res.message
    z, d = rational(res.x)
    witness(z, d, b, mat)
    y, e = rational(-res.ineqlin.marginals)
    assert np.all(y >= 0) and np.array_equal(mat.T @ y, e * cost)
    obj = Fraction(-dot(y, b), e)
    assert obj == Fraction(int(cost @ z), d)
    return obj, z, d


def improve(cost, goal, b, mat, branch, counts):
    if branch is None or ceil(branch[0]) >= goal:
        return goal
    _, z, d = branch
    frac = z % d
    axis = int(np.argmax(np.minimum(frac, d-frac)))
    if not frac[axis]:
        counts["int_leaf"] += 1
        assert branch[0].denominator == 1
        return int(branch[0])
    cut = int(z[axis] // d)
    counts["splits"] += 1
    first = -1 if frac[axis]*2 <= d else 1
    for sign in (first, -first):
        if ceil(branch[0]) >= goal:
            break
        new = np.zeros(9, dtype=np.int64)
        new[axis] = sign
        mat1 = np.vstack([mat, new])
        b1 = np.append(b, cut if sign < 0 else -cut-1)
        goal = improve(cost, goal, b1, mat1, lp(cost, b1, mat1, counts), counts)
    return goal


def endpoint(base, cost, counts):
    root = lp(cost, base, D, counts)
    assert root is not None
    low, z, d = root
    # A feasible integer vector achieving the bound, or a verified split tree.
    x = integral(z / d)
    goal = float("inf")
    if np.all(D @ x + base >= 0):
        goal = int(cost @ x)
    goal = improve(cost, goal, base, D, root, counts)
    assert isinstance(goal, int) and ceil(low) <= goal
    return low, goal


def predict(mom, counts):
    # This function receives exactly 2 x 247 observed counts, no other data.
    assert mom.shape == (2, 247)
    assert np.all((mom >= 0) & (mom <= 512**2))
    assert all(len({int(mom[o, INDEX[w]]) for o, w in v}) == 1 for v in COPIES)
    out = []
    for row in mom:
        base = INV[:, GIVEN] @ row
        y0 = int(Y @ base)
        mn, imn = endpoint(base, C, counts)
        mx, imx = endpoint(base, -C, counts)
        out.append((y0+10*mn, y0-10*mx, y0+10*ceil(mn), y0-10*ceil(mx),
                    y0+10*imn, y0-10*imx))
    return tuple(a+b for a, b in zip(*out))


INDEX = {w: i for i, w in enumerate(np.flatnonzero(GIVEN))}


def census(quench, csv_out=None):
    import hashlib

    hashes = ["3535f264d4b46e1b4493f66d6b43b942f4a60fefeeb8938b16d77199d7e45ff9",
              "7aa68c5efe2a0c723a06d2035882b757424f964b2123acf91b21d23b2191bf51"]
    files = [quench/"data"/(name+".npz") for name in ("trajectories", "size-check")]
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] == hashes
    records = [np.load(p, allow_pickle=False) for p in files]
    times = records[0]["times"]
    assert np.array_equal(times, records[1]["times"])
    hist = np.concatenate([a["hist"].astype(np.int64) for a in records])
    plan = np.concatenate([a["plan"] for a in records])
    assert hist.shape == (168, 19, 2, 256)
    with (quench/"results"/"terminal_order_bounds.csv").open(encoding="utf-8") as f:
        old = list(csv.DictReader(f))
    assert len(old) == len(plan)
    stats, audit = Counter(), Counter()
    rows = [["L", "T_code", "replica", "sweeps", "real_lo", "real_hi",
             "residue_lo", "residue_hi", "table_lo", "table_hi", "observed"]]
    for i, (n, code, rep) in enumerate(plan):
        n, code, rep = int(n), int(code), int(rep)
        for j, sweeps in enumerate(times):
            pair = hist[i, j]
            assert np.all(pair >= 0) and np.all(pair.sum(axis=1) == n*n)
            pred = predict(pair @ ZETA[GIVEN].T, audit)
            low, high, r0, r1, a, b = pred
            value = int((pair @ Y).sum())
            assert low <= r0 <= a <= value <= b <= r1 <= high
            assert all((q-value) % 10 == 0 for q in (a, b, r0, r1))
            rows.append([n, code, rep, format(sweeps, "g"), *pred, value])
            plain = (ceil(low), -ceil(-high))
            stats["real"] += low == high
            stats["rounded"] += plain[0] == plain[1]
            stats["residue"] += r0 == r1
            stats["table"] += a == b
            stats["narrow"] += (a, b) != plain
            stats["split"] += (a, b) != (r0, r1)
            stats["ends"] += (a != r0) + (b != r1)
            if j == len(times)-1:
                prev = old[i]
                assert (n, code, rep, int(sweeps)) == (int(prev["L"]),
                    100*Fraction(prev["T_over_Tc"]), int(prev["replica"]), int(prev["sweeps"]))
                assert (value, *plain) == tuple(2*n*n*Fraction(prev[k]) for k in ("p", "p6_lo", "p6_hi"))
                stats["terminal_table"] += a == b
                stats["terminal_plain"] += plain[0] == plain[1]
                stats["terminal_narrow"] += (a, b) != plain
                assert (r0, r1) == (a, b)
        if (i+1) % 24 == 0:
            print(i+1, "trajectories checked", flush=True)
    print("measurements", len(rows)-1, dict(stats))
    print("solver diagnostics (basis-dependent)", dict(audit))
    assert len(rows)-1 == 3192
    assert stats == {"real": 1503, "rounded": 1503, "residue": 1526, "table": 1530,
                     "narrow": 361, "split": 38, "ends": 40, "terminal_table": 122,
                     "terminal_plain": 122, "terminal_narrow": 4}
    encoded = "".join(",".join(map(str, r))+"\n" for r in rows).encode("ascii")
    digest = hashlib.sha256(encoded).hexdigest()
    print("canonical CSV SHA-256", digest)
    assert digest == "0cfd29ba20fe7319eb6218786e6b4c4a925871bad02ac23ef3b84eb2b63922db"
    if csv_out is not None:
        with csv_out.open("xb") as f:
            f.write(encoded)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quench", type=Path, default=HERE.parent)
    parser.add_argument("--csv", type=Path, help="optional new file; will not overwrite")
    args = parser.parse_args()
    census(args.quench, args.csv)
