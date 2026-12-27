"""Exact inward rounding for two-site and three-site local-table extrema."""
import csv
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
QUENCH = HERE.parent / "experiments" / "quench"
sys.path.insert(0, str(QUENCH))
from terminal_orders import GEOMETRY, LOSS, Z, constraints  # noqa: E402
from rational_lp import Certified  # noqa: E402
from math import ceil, floor  # noqa: E402

FILES = {
    "trajectories.npz": "3535f264d4b46e1b4493f66d6b43b942f4a60fefeeb8938b16d77199d7e45ff9",
    "size-check.npz": "7aa68c5efe2a0c723a06d2035882b757424f964b2123acf91b21d23b2191bf51",
}
HEADER = "L,T_percent,replica,sweep,down,n2_lo,n2_hi,n3_lo,n3_hi,lp2_lo,lp2_hi,lp3_lo,lp3_hi".split(",")


def data():
    for name, digest in FILES.items():
        path = QUENCH / "data" / name
        assert sha256(path.read_bytes()).hexdigest() == digest
        with np.load(path, allow_pickle=False) as ar:
            plans = ar["plan"]
            hist = ar["hist"].astype(np.int64)
            down = ar["obs"][:, :, list(ar["obs_names"]).index("down")]
            times = ar["times"]
            assert len(times) == 19 and times[0] == 0 and times[-1] == 16384
            assert hist.shape == (len(plans), 19, 2, 256)
            for i, row in enumerate(plans):
                L, temp, rep = map(int, row)
                for j, time in enumerate(times):
                    words = hist[i, j]
                    assert np.all(words.sum(axis=1) == L*L)
                    assert int(LOSS @ words.ravel()) == int(down[i, j])
                    moments = (words @ Z.T).ravel()
                    assert all((moments[c] == moments[c[0]]).all() for c in GEOMETRY.values())
                    yield (L, temp, rep, float(time)), moments, int(down[i, j])


def prior():
    with (QUENCH / "results" / "terminal_order_bounds.csv").open(encoding="utf8") as f:
        for row in csv.DictReader(f):
            L = int(row["L"])
            key = L, int(100*Fraction(row["T_over_Tc"])), int(row["replica"])
            v = [2*L*L*Fraction(row[k]) for k in ("p", "p4_lo", "p4_hi")]
            assert all(q.denominator == 1 for q in v)
            yield key, tuple(map(int, v))


def run():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    previous = dict(prior())
    cache = {}
    systems = {k: constraints(k) for k in (2, 3)}
    solvers = {k: (Certified(a, LOSS), Certified(a, -LOSS)) for k, (_, a) in systems.items()}
    groups = set()
    seen = set()
    output = []
    for key, moments, truth in data():
        L, temp, rep, t = key
        assert key not in seen
        seen.add(key)
        groups.add(key[:3])
        intervals = []
        for k, a in systems.items():
            obs = moments[a[0]]
            tag = L, k, obs.tobytes()
            if tag not in cache:
                left, right = solvers[k]
                try:
                    cache[tag] = left.optimum(obs), -right.optimum(obs)
                except Exception as err:
                    raise ArithmeticError((key, k)) from err
            intervals.extend(cache[tag])
        p, q, r, s = (f(x) for f, x in zip((ceil, floor, ceil, floor), intervals))
        assert intervals[0] <= intervals[2] <= truth <= intervals[3] <= intervals[1]
        assert 0 <= p <= r <= truth <= s <= q <= 2*L*L
        if t == 16384:
            y, i, j = previous[key[:3]]
            assert truth == y and r <= i <= truth <= j <= s
        output.append([L, temp, rep, f"{t:g}", truth, p, q, r, s, *intervals])
        if len(output) % 190 == 0:
            print(len(output), "checked", flush=True)
    assert len(previous) == len(groups) == 168 and set(previous) == groups
    assert len(output) == 3192
    with (HERE / "two_orders.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(output)
    print(sum(h.recovered for pair in solvers.values() for h in pair), "exact basis recoveries")
    print(len(output), "observations,", len(cache), "distinct local-table problems.")


if __name__ == "__main__":
    run()
