"""Check the local data summary, two counterexamples and exact zero-correlation endpoints."""
from collections import defaultdict
from fractions import Fraction as Q
from itertools import product
from math import ceil, floor
from statistics import mean
import csv
import numpy as np
from two_orders import HERE, QUENCH, Certified, LOSS, data, constraints, Z
from terminal_orders import STENCILS


def zero():
    a = STENCILS[0]
    def sym(code):
        for rev, sign in product((True, False), (1, -1)):
            w = sum(((code >> a.index((1-x if rev else x, sign*y))) & 1) << i
                    for i, (x, y) in enumerate(a))
            yield w
            yield w ^ 255
    w0 = {1: 2, 3: 7, 8: 4, 12: 22, 24: 10, 28: 10, 36: 1, 37: 10,
          41: 14, 42: 14, 43: 14, 73: 20, 81: 14, 83: 6}
    w1 = {3: 1, 29: 1, 36: 1, 58: 1, 72: 2, 86: 2}
    indices, mat = constraints(3)
    for weights, value in ((w0, Q(0)), (w1, Q(3, 8))):
        h = sum(q*np.bincount(list(sym(code)), minlength=256) for code, q in weights.items())
        sites = int(h.sum())
        x = np.tile(h, 2)
        rhs = np.zeros(mat.shape[0], dtype=np.int64)
        rhs[:len(indices)] = [sites // (1 << (int(i) % 256).bit_count()) for i in indices]
        assert sites % 8 == 0 and np.array_equal(mat @ x, rhs)
        assert Q(int(LOSS@x), 2*sites) == value
    print("Independent low-order moments admit exact endpoints 0 and 3/8.")


def examples():
    grid = ["10011101", "00111100", "01100110", "10101111",
            "01000110", "00111111", "00110000", "00001010"]
    a = np.array([list(map(int, row)) for row in grid], dtype=np.int64)
    def cell(x, y):
        r = (x-y) % 12
        return int((["+-++--", "+-+++-"][y % 2][r % 6] == "+") ^ (r >= 6))
    b = np.array([[cell(x, y) for x in range(12)] for y in range(12)])
    b[0, 0], b[0, 8] = b[0, 8], b[0, 0]
    for x, answer in ((a, [19, 0, 39, 12, 23]), (b, [80, 0, 87, 0, 83])):
        assert 2*int(x.sum()) == x.size
        h = []
        for stencil in STENCILS:
            words = sum(np.roll(x, (-v, -u), (0, 1)) << i for i, (u, v) in enumerate(stencil))
            h.append(np.bincount(words.ravel(), minlength=256))
        w = np.array(h)
        measurements = (w @ Z.T).ravel()
        y = int(LOSS@w.ravel())
        result = [y]
        intervals = []
        for k in (2, 3):
            selected, A = constraints(k)
            obs = measurements[selected]
            lo, hi = Certified(A, LOSS).optimum(obs), -Certified(A, -LOSS).optimum(obs)
            intervals.append((lo, hi))
            result.extend((ceil(lo), floor(hi)))
        assert result == answer
        for p, q, r, s in (result[1:], (*intervals[0], *intervals[1])):
            assert p <= r <= y <= s <= q and s-r < q-p
            assert abs(p+q-2*y) < abs(r+s-2*y)
        print("Counterexample", len(x), result, intervals)


def summary():
    groups = defaultdict(list)
    locked = defaultdict(int)
    assert len(set(STENCILS[0])) == 8
    with (HERE / "two_orders.csv").open(encoding="utf8") as f:
        raw = list(csv.DictReader(f))
    assert len(raw) == 3192
    seen = {}
    for row, (key, moments, y) in zip(raw, data(), strict=True):
        L, temp, rep, sweep = key
        assert tuple(map(int, (row["L"], row["T_percent"], row["replica"]))) == key[:3]
        assert float(row["sweep"]) == sweep and y == int(row["down"])
        names = ("2_lo", "2_hi", "3_lo", "3_hi")
        lp = [Q(row["lp"+name]) for name in names]
        counts = [int(row["n"+name]) for name in names]
        assert counts == [ceil(lp[0]), floor(lp[1]), ceil(lp[2]), floor(lp[3])]
        for a, b, c, d in (lp, counts):
            assert a <= c <= y <= d <= b and b-a > d-c
            assert abs(a+b-2*y) > abs(c+d-2*y)
        for k, i in ((2, 0), (3, 2)):
            if counts[i] == counts[i+1]:
                locked[k, "all"] += 1
                locked[k, "last"] += int(sweep == 16384)
                assert (L, temp) == (32, 50)
        if sweep == 0:
            assert np.array_equal(seen.setdefault((L, rep), moments), moments)
        if sweep in (0, 16384):
            a, b, c, d = counts
            groups[sweep, L, temp].append([
                Q(25*(b-a), L*L), Q(25*(d-c), L*L), Q(25*(b-a-d+c), L*L),
                Q(25*abs(b+a-2*y), L*L), Q(25*abs(d+c-2*y), L*L),
                (lp[1]-lp[0]-lp[3]+lp[2])/(4*L)])
    assert len(seen) == 56
    assert locked[2, "all"] == 0 and locked[3, "all"] == 13 and locked[3, "last"] == 6
    print("Strict narrowing and midpoint improvement in 3192/3192 observations.")
    print("Singletons", dict(locked))
    fields = ["sweep", "L", "T_percent", "n", "width2_half_pp", "width3_half_pp",
              "gain_pp", "mae2_pp", "mae3_pp", "raw_L_gain_probability"]
    with (HERE / "order_summary.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(fields)
        for (sweep, L, temp), values in sorted(groups.items()):
            if sweep == 0 and temp != 50:
                continue
            writer.writerow([int(sweep), L, temp if sweep else "", len(values),
                             *(f"{float(mean(x)):.10f}" for x in zip(*values))])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    zero()
    examples()
    summary()
