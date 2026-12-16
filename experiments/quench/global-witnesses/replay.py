"""Replay complete periodic images against the published local-data experiment."""
from argparse import ArgumentParser
from itertools import combinations
from math import comb
from pathlib import Path
import json

import numpy as np


HERE = Path(__file__).resolve().parent
H = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))
ST = (H, tuple((y, x) for x, y in H))


def need(ok, message):
    if not ok:
        raise ArithmeticError(message)


def shapes():
    table = {}
    for axis, stencil in enumerate(ST):
        for mask in range(256):
            pts = [(x, y) for j, (x, y) in enumerate(stencil) if (mask >> j) & 1]
            u = min((x for x, _ in pts), default=0)
            v = min((y for _, y in pts), default=0)
            key = tuple(sorted((x-u, y-v) for x, y in pts))
            table.setdefault(key, []).append(axis*256+mask)
    return {"HV"[ids[0]//256]+str(ids[0] % 256): ids for ids in table.values()}


def hist(a):
    out = []
    for stencil in ST:
        x = sum(np.roll(a, (-v, -u), axis=(0, 1)) << j
                for j, (u, v) in enumerate(stencil))
        out.append(np.bincount(x.ravel(), minlength=256))
    return np.array(out, dtype=np.int64)


def downhill(a):
    """Recount all 2 L^2 bonds directly on the grid, without histogram coefficients."""
    count = 0
    directions = ((1, 0), (-1, 0), (0, 1), (0, -1))
    for edge in ((1, 0), (0, 1)):
        b = np.roll(a, edge, axis=(0, 1))
        left = [np.roll(a, t, axis=(0, 1)) for t in directions if t != edge]
        back = tuple(-x for x in edge)
        right = [np.roll(b, t, axis=(0, 1)) for t in directions if t != back]
        before = sum(w != a for w in left)+sum(w != b for w in right)
        after = sum(w != b for w in left)+sum(w != a for w in right)
        count += int((before > after).sum())
    return count


def bb(a, displacement):
    return int((a*np.roll(a, displacement, axis=(0, 1))).sum())


def moments(t):
    m = t.copy()
    for bit in range(8):
        ix = np.array([x for x in range(256) if not (x >> bit) & 1])
        m[:, ix] += m[:, ix+(1 << bit)]
    return m.ravel()


def labelled_check(reference, new):
    """Check every labelled assignment through order five directly, not by inversion."""
    words = np.arange(256)
    for order in range(6):
        for bits in combinations(range(8), order):
            reduced = sum((((words >> i) & 1) << j for j, i in enumerate(bits)),
                          np.zeros_like(words))
            for r in range(2):
                v = np.zeros(1 << order, dtype=np.int64)
                np.add.at(v, reduced, reference[r]-new[r])
                need(not v.any(), ("labelled marginal", order, bits, r))


def source(root):
    with np.load(root/"data/snapshots.npz", allow_pickle=False) as archive:
        need(int(archive["temp_codes"][1]) == 80 and int(archive["times"][-1]) == 16384
             and int(archive["replica"].item()) == 0, "snapshot metadata")
        image = archive["grids"][1, -1].astype(np.int64)
    with np.load(root/"six-site-combinations/terminal_counts.npz", allow_pickle=False) as data:
        pos, = np.flatnonzero((data["plan"] == (128, 80, 0)).all(axis=1))
        need(np.array_equal(hist(image), data["hist"][pos]), "snapshot histograms")
    need(image.shape == (128, 128) and image.sum() == 8192 and downhill(image) == 149,
         "snapshot values")
    return image


def flip(image, indices):
    need(len(indices) == len(set(indices)), "duplicate flip")
    need(all(type(x) is int and 0 <= x < image.size for x in indices), "flip range")
    out = image.copy()
    out.flat[indices] ^= 1
    return out


def replay(root, records, extras=None):
    base = source(root)
    target = hist(base)
    table = shapes()
    six = [name for name in table if int(name[1:]).bit_count() == 6]
    need(len(six) == 52, "shape count")
    old = json.loads((root/"six-site-combinations/obstructions.json").read_text(encoding="utf-8"))
    support = {}
    for label, indices in records.items():
        new = flip(base, indices)
        need(new.sum() == 8192 and np.isin(new, [0, 1]).all(), "binary half composition")
        counts = hist(new)
        labelled_check(target, counts)
        loss = downhill(new)
        need(loss != 149, "not an obstruction")
        diff = moments(counts)-moments(target)
        changed = {}
        for name, copies in table.items():
            need(np.all(diff[copies] == diff[copies[0]]), "translated aliases")
            if diff[copies[0]] != 0:
                changed[name] = int(diff[copies[0]])
        i = int(label)
        if 1 <= i <= len(old):
            row = old[i-1]
            need(row["denominator"] == 1 and changed == row["moment_numerators"],
                 ("wrong alternate table", label))
            need(loss == 149+row["delta_down"], "wrong change")
        elif extras is not None and i in extras:
            need(changed == extras[i], ("extra alternate", i))
        else:
            raise ArithmeticError("missing target table")
        support[i] = sum(1 << j for j, name in enumerate(six) if name in changed)
        print("alternative", i, "flips", len(indices), "downhill", loss, "six",
              [u for u in six if u in changed])
        if i == 2:
            need((bb(base, (4, 0)), bb(new, (4, 0))) == (5867, 5869), "scope check")
    return six, support


def survivors(k, support):
    m = np.fromiter((sum(1 << j for j in c) for c in combinations(range(52), k)),
                    dtype=np.uint64, count=comb(52, k))
    for v in support.values():
        m = m[(m & np.uint64(v)) != 0]
    return [int(s) for s in m]


def main(root):
    records = json.loads((HERE/"flips.json").read_text(encoding="utf-8"))
    six, data = replay(root, records)
    need(set(data) == {2, 8, 12, 15, 27, 32}, "wrong witness set")
    left = [len(survivors(k, data)) for k in range(1, 5)]
    need(left == [0, 0, 30, 1560], left)
    print("surviving subsets of sizes 1,2,3,4:", left)
    print("scope check: reference and #2 BB(0,4) are 5867 and 5869")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=HERE.parent)
    main(parser.parse_args().quench)
