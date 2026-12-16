"""Integer replay for the 128 x 128, temperature-code 80, replica 0 target.
Python 3.10+, NumPy. No optimizer or imported project code.
"""
from argparse import ArgumentParser
from itertools import combinations, product
from math import comb
from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
H = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))
ST = (H, tuple((y, x) for x, y in H))
P = ((0, 0), (0, 1), (1, 0), (1, 1), (-1, 0), (-1, 1),
     (0, -1), (0, 2), (1, -1), (1, 2), (2, 0), (2, 1))
BONDS = ((0, 0, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1))
W = np.arange(4096, dtype=np.int64)
SITE = lambda x, y: (W >> P.index((x, y))) & 1
EDGE = [sum(SITE(x+u, y+v) << j for j, (u, v) in enumerate(ST[r]))+256*r
        for x, y, r in BONDS]


def need(condition, info):
    if not condition:
        raise ArithmeticError(info)


def projections(codes, num, h):
    out = np.zeros(num, dtype=np.int64)
    np.add.at(out, codes, h)
    return out


def all_overlap():
    tests = []
    for dx, dy in product(range(-3, 4), repeat=2):
        if (dx, dy) <= (0, 0):
            continue
        overlap = sorted(set(P) & {(x+dx, y+dy) for x, y in P})
        if not overlap:
            continue
        a = sum(SITE(x, y) << i for i, (x, y) in enumerate(overlap))
        b = sum(SITE(x-dx, y-dy) << i for i, (x, y) in enumerate(overlap))
        tests.append((1 << len(overlap), a, b))
    return tests


def shapes():
    groups = {}
    for axis, stencil in enumerate(ST):
        for mask in range(256):
            xy = [(x, y) for j, (x, y) in enumerate(stencil) if (mask >> j) & 1]
            sx = min((x for x, y in xy), default=0)
            sy = min((y for x, y in xy), default=0)
            key = tuple(sorted((x-sx, y-sy) for x, y in xy))
            groups.setdefault(key, []).append(256*axis+mask)
    return {"HV"[v[0]//256]+str(v[0] % 256): v
            for k, v in groups.items() if len(k) >= 6}


def lift(groups, name):
    # Invert "all sites of the mask set to B" moments by inclusion-exclusion.
    row = np.zeros(512, dtype=np.int64)
    for i in groups[name]:
        axis, mask = divmod(i, 256)
        for x in range(256):
            if x & mask == x:
                row[256*axis+x] += (-1)**((mask ^ x).bit_count())
    return row


def loss(w):
    a, b, *outside = [(w >> j) & 1 for j in range(8)]
    before = sum(x != a for x in outside[:3])+sum(x != b for x in outside[3:])
    after = sum(x != b for x in outside[:3])+sum(x != a for x in outside[3:])
    return int(after < before)


def source(root):
    with np.load(root/"data/snapshots.npz", allow_pickle=False) as z:
        need(int(z["times"][-1]) == 16384 and int(z["temp_codes"][1]) == 80
             and int(z["replica"].item()) == 0, "wrong snapshot")
        image = z["grids"][1, -1].astype(np.int64)
    need(image.shape == (128, 128) and image.sum() == 8192, "size/composition")
    ix = sum(np.roll(image, (-y, -x), axis=(0, 1)) << j for j, (x, y) in enumerate(P))
    base = np.bincount(ix.ravel(), minlength=4096)
    data = root/"six-site-combinations"
    with np.load(data/"terminal_counts.npz", allow_pickle=False) as z:
        pos, = np.flatnonzero((z["plan"] == (128, 80, 0)).all(axis=1))
        h = z["hist"][pos].astype(np.int64).ravel()
        need(z["down"][pos] == 149, "target")
    return data, base, h


def check_plaquette(joint, h, tests):
    need(int(joint.min()) >= 0 and joint.sum() == 16384, "invalid joint counts")
    for b, codes in enumerate(EDGE):
        axis = b//2
        tab = projections(codes % 256, 256, joint)
        need(np.array_equal(tab, h[256*axis:256*(axis+1)]), ("bond", b))
    for n, u, v in tests:
        need(np.array_equal(projections(u, n, joint), projections(v, n, joint)),
             "overlap")


def impossible(i, h):
    if i in (1, 13, 18, 37):
        left = (1, 158)
        right = [(0, 165), (0, 197), (0, 229), (2, 225), (2, 229), (2, 237), (3, 42)]
    elif i == 22:
        left = (0, 90)
        right = [(1, 193), (1, 197), (1, 209), (2, 118), (3, 69), (3, 197), (3, 229)]
    elif i in (24, 25):
        left = (3, 58)
        right = [(0, 165), (0, 169), (0, 173), (1, 138), (1, 154), (2, 193), (2, 225)]
    else:
        raise ArithmeticError(i)
    def event(b, w):
        return (EDGE[b] % 256 == w).astype(np.int64)
    def count(b, w):
        return int(h[256*(b//2)+w])
    need(np.all(event(*left) <= sum(event(*x) for x in right)), "pointwise implication")
    need(count(*left) > sum(count(*x) for x in right) == 0, ("no contradiction", i))


def edit(base, delta):
    out = base.copy()
    for sign, stream in zip((-1, 1), delta, strict=True):
        need(len(stream) % 3 == 0, "edit length")
        for j in range(0, len(stream), 3):
            out[int(stream[j:j+3], 16)] += sign
    return out


def locks(data, h, cost, columns):
    locks = json.loads((data/"locking_weights.json").read_text(encoding="utf-8"))
    need(len(locks) == 11, "lock count")
    for selected, proof in locks.items():
        fixed = set(selected.split())
        need(len(fixed) == 5 and fixed <= set(columns)
             and all(int(k[1:]).bit_count() == 6 for k in fixed), "lock labels")
        free = np.array([row for key, row in columns.items() if key not in fixed])
        for name, sign in (("lower", 1), ("upper", -1)):
            lam = np.zeros(512, dtype=np.int64)
            for label, v in proof[name].items():
                lam[256*"HV".index(label[0])+int(label[1:])] = v
            need(lam.min() >= 0 and lam@h == 0, "weights")
            need(np.all(free@(sign*cost-lam) == 0), "dual identity")


def main(root):
    data, base, h = source(root)
    tests = all_overlap()
    check_plaquette(base, h, tests)
    cost = np.tile([loss(x) for x in range(256)], 2)
    need(cost@h == 149, "target loss")
    groups = shapes()
    columns = {name: lift(groups, name) for name in groups}
    six = [k for k in columns if int(k[1:]).bit_count() == 6]
    need(len(six) == 52 and len(columns) == 70, "geometry")
    locks(data, h, cost, columns)
    rows = json.loads((data/"obstructions.json").read_text(encoding="utf-8"))
    proof = json.loads((HERE/"joint.json").read_text(encoding="utf-8"))
    bad = {1, 13, 18, 22, 24, 25, 37}
    supports = {}
    integer = 0
    need(len(rows) == 43 and len(proof["extra"]) == 2, "record count")
    for i in range(1, 46):
        if i <= 43:
            row = rows[i-1]
            values = row["moment_numerators"]
            den = row["denominator"]
            if any(x % den for x in values.values()):
                continue
            integer += 1
            values = {k: x//den for k, x in values.items()}
        else:
            values = proof["extra"][i-44]
        alt = h+sum(columns[k]*v for k, v in values.items())
        need(alt.min() >= 0 and alt@cost != 149, ("alternate", i))
        if i <= 43:
            need(alt@cost == 149+row["delta_down"], "loss delta")
        else:
            need(alt@cost == 151, "new loss count")
        if i in bad:
            impossible(i, alt)
        else:
            joint = edit(base, proof["edits"][str(i)])
            check_plaquette(joint, alt, tests)
            supports[i] = sum(1 << j for j, k in enumerate(six) if values.get(k, 0))
    need(integer == 30 and len(supports) == 25, "integral split")
    print("old integral: 7 impossible, 23 passed; 2 new; overlap shifts:", len(tests))
    masks = np.fromiter((sum(1 << j for j in c) for c in combinations(range(52), 4)),
                        dtype=np.uint64, count=comb(52, 4))
    left = [len(masks)]
    for i, v in supports.items():
        masks = masks[(masks & np.uint64(v)) != 0]
        if i in (43, 44, 45):
            left.append(len(masks))
    need(left == [270725, 13, 1, 0], left)
    print("four-cut candidates after old, +44, +45:", left)
    print("11 original five-shape locks verified; plaquette minimum = 5")
    print("No global realization of the alternate tables claimed.")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=HERE.parent)
    main(parser.parse_args().quench)
