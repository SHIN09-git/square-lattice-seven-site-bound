"""Verify all CSV extrema from integer basis certificates. No LP solver required."""
import argparse
import csv
import gzip
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from math import ceil, floor
from pathlib import Path

import numpy as np
from flint import fmpz_mat

HERE = Path(__file__).resolve().parent
H = [(0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1)]
S = [H, [(y, x) for x, y in H]]
HASH = {"trajectories": "3535f264d4b46e1b4493f66d6b43b942f4a60fefeeb8938b16d77199d7e45ff9",
        "size-check": "7aa68c5efe2a0c723a06d2035882b757424f964b2123acf91b21d23b2191bf51"}


def good(word):
    a, b, *ext = [1-2*((word >> i) & 1) for i in range(8)]
    return int(a != b and a*(sum(ext[:3])-sum(ext[3:])) < 0)


C = [good(i % 256) for i in range(512)]


def build(k):
    # Order of the constraints defines the basis file format.
    observed = []
    shape = defaultdict(list)
    F = np.zeros((512, 512), dtype=np.int64)
    for i in range(512):
        axis, mask = divmod(i, 256)
        points = [p for j, p in enumerate(S[axis]) if (mask >> j) & 1]
        x0 = min((p[0] for p in points), default=0)
        y0 = min((p[1] for p in points), default=0)
        shape[tuple(sorted((x-x0, y-y0) for x, y in points))].append(i)
        if len(points) <= k:
            observed.append(i)
        for j in range(256):
            F[i, j+axis*256] = int(j | mask == j)
    extra = [F[q]-F[ids[0]] for key, ids in shape.items() if len(key) > k for q in ids[1:]]
    A = np.vstack([F[observed], *extra])
    assert A.shape == ({2: 221, 3: 267}[k], 512)
    return A, fmpz_mat(A.tolist()), len(observed)


def vec(values):
    return fmpz_mat([[int(a)] for a in values])


def solve(g, rhs):
    num, den = g.solve(vec(rhs)).numer_denom()
    if den < 0:
        num, den = -num, -den
    return [int(x) for x in num.entries()], int(den)


def endpoint(system, rhs, direction, packed):
    A, matrix, _ = system
    m = len(rhs)
    flags = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), bitorder="little")
    assert flags.sum() == m and not np.any(flags[512+m:])
    col = np.flatnonzero(flags[:512]).tolist()
    row = np.flatnonzero(1-flags[512:512+m]).tolist()
    assert len(row) == len(col)
    base = fmpz_mat(A[np.ix_(row, col)].tolist())
    x, dx = solve(base, [rhs[i] for i in row])
    y, dy = solve(base.transpose(), [direction*C[j] for j in col])
    assert min(x) >= 0
    primal, dual = [0]*512, [0]*m
    for j, a in zip(col, x):
        primal[j] = a
    for i, a in zip(row, y):
        dual[i] = a
    assert matrix * vec(primal) == vec([dx*int(v) for v in rhs])
    lhs = (vec(dual).transpose() * matrix).entries()
    assert all(t <= direction*c*dy for t, c in zip(lhs, C))
    value = Q(sum(a*C[j] for j, a in zip(col, x)), dx)
    assert value == Q(direction*sum(a*int(rhs[i]) for i, a in zip(row, y)), dy)
    return value


def archived():
    for name, digest in HASH.items():
        file = HERE.parent / "experiments" / "quench" / "data" / (name+".npz")
        assert sha256(file.read_bytes()).hexdigest() == digest
        with np.load(file, allow_pickle=False) as f:
            words = f["hist"].astype(np.int64)
            for plan, series in zip(f["plan"], words):
                for sweep, table in zip(f["times"], series):
                    yield (*map(int, plan), float(sweep)), table.ravel()


def run(limit):
    if not __debug__:
        raise RuntimeError("Run without -O.")
    with (HERE / "two_orders.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3192
    systems = {k: build(k) for k in (2, 3)}
    cache = {}
    with gzip.open(HERE / "bases.bin.gz", "rb") as stream:
        for i, ((key, hist), record) in enumerate(zip(archived(), rows, strict=True), 1):
            assert (*[int(record[t]) for t in ("L", "T_percent", "replica")],
                    float(record["sweep"])) == key
            assert int(record["down"]) == int(hist@C)
            for k, system in systems.items():
                A, _, nobs = system
                b = A@hist
                assert not np.any(b[nobs:])
                for d, label, inward in ((1, "lo", ceil), (-1, "hi", floor)):
                    packed = stream.read((512+len(b)+7)//8)
                    tag = k, b.tobytes(), d, packed
                    if tag not in cache:
                        cache[tag] = endpoint(system, b, d, packed)
                    val = cache[tag]
                    assert val == Q(record[f"lp{k}_{label}"])
                    assert inward(val) == int(record[f"n{k}_{label}"])
            if i % 200 == 0:
                print(i, "observations verified", flush=True)
            if limit and i >= limit:
                print("Partial verification:", i, "observations")
                return
        assert not stream.read(1)
    print("Verified", len(rows)*4, "endpoints with", len(cache), "distinct bases and inputs.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    run(ap.parse_args().limit)
