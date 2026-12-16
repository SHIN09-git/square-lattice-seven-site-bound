"""Complete 128-period witnesses and a finite minimum proof. Python 3.10+, stdlib."""
from argparse import ArgumentParser
from ast import literal_eval
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from struct import unpack
from zipfile import ZipFile
import json

ROOT = Path(__file__).resolve().parent
L = 128
H = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1), (2, 0), (1, -1), (1, 1))
V = tuple((y, x) for x, y in H)
BAD = {1, 13, 18, 22, 24, 25, 37}
CORE = (3, 2, 14, 27, 15, 11, 16, 44, 39, 45)


def need(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def array(z, name, shape, dtype):
    data = z.read(name+".npy")
    need(data[:8] == b"\x93NUMPY\x01\x00", "NPY v1 format")
    n = int.from_bytes(data[8:10], "little")
    header = literal_eval(data[10:10+n].decode("ascii"))
    need(header == {"descr": dtype, "fortran_order": False, "shape": shape}, name)
    return data[10+n:]


def source(quench):
    with ZipFile(quench/"data/snapshots.npz") as z:
        need(unpack("<5q", array(z, "times", (5,), "<i8"))[-1] == 16384, "sweeps")
        need(unpack("<3q", array(z, "temp_codes", (3,), "<i8"))[1] == 80, "temperature")
        need(unpack("<q", array(z, "replica", (), "<i8")) == (0,), "replica")
        raw = array(z, "grids", (3, 5, L, L), "|u1")
    need(len(raw) == 15*L*L, "bytes")
    a = raw[9*L*L:10*L*L]
    need(sha256(a).hexdigest() ==
         "fc1d79ac54e264ad3ef8fa5f83b13c81c807a5f40973542ad3361766af9f815f",
         "reference bitmap hash")
    return a


def flip(base, ids):
    need(ids == sorted(set(ids)) and all(type(i) is int and 0 <= i < L*L for i in ids),
         "flip indices")
    a = bytearray(base)
    for i in ids:
        a[i] ^= 1
    return bytes(a)


def word_hist(a):
    need(len(a) == L*L and set(a) == {0, 1} and sum(a) == 8192, "composition")
    ab = [0]*512
    for y in range(L):
        for x in range(L):
            for offset, stencil in ((0, H), (256, V)):
                w = sum(a[((y+v) % L)*L+(x+u) % L] << j
                        for j, (u, v) in enumerate(stencil))
                ab[offset+w] += 1
    return ab


def loss(w):
    a, b, *adj = [(w >> j) & 1 for j in range(8)]
    old = sum(x != a for x in adj[:3])+sum(x != b for x in adj[3:])
    new = sum(x != b for x in adj[:3])+sum(x != a for x in adj[3:])
    return int(new < old)


COST = [loss(w) for w in range(256)]*2


def dot(x, y):
    return sum(a*b for a, b in zip(x, y, strict=True))


def geometry():
    by_shape = {}
    for offset, stencil in ((0, H), (256, V)):
        for mask in range(256):
            pts = [(x, y) for j, (x, y) in enumerate(stencil) if (mask >> j) & 1]
            x0 = min((x for x, y in pts), default=0)
            y0 = min((y for x, y in pts), default=0)
            key = tuple(sorted((x-x0, y-y0) for x, y in pts))
            by_shape.setdefault(key, []).append(offset+mask)
    return {"HV"[v[0]//256]+str(v[0] % 256): v for v in by_shape.values()}


GROUPS = geometry()
SIX = [k for k in GROUPS if int(k[1:]).bit_count() == 6]


def profile(h):
    """All-B counts for one representative of every translated shape."""
    out = {}
    for name, copies in GROUPS.items():
        values = set()
        for i in copies:
            offset, mask = 256*(i//256), i % 256
            values.add(sum(h[offset+w] for w in range(256) if w & mask == mask))
        need(len(values) == 1, "translates")
        out[name], = values
    return out


def lift_column(copies):
    """Change in raw histograms when the shape count increases by one."""
    col = [0]*512
    for i in copies:
        offset, mask = 256*(i//256), i % 256
        for w in range(256):
            if w & mask == w:
                col[offset+w] += (-1)**((w ^ mask).bit_count())
    return col


def check_locks(h, locks):
    columns = {k: lift_column(v) for k, v in GROUPS.items() if int(k[1:]).bit_count() > 5}
    need(len(columns) == 70 and len(locks) == 11, "published lock count")
    for label, proof in locks.items():
        measured = set(label.split())
        need(len(measured) == 5 and measured <= set(SIX), "lock shapes")
        for kind, sign in (("lower", 1), ("upper", -1)):
            lam = [0]*512
            for name, v in proof[kind].items():
                lam[256*"HV".index(name[0])+int(name[1:])] = v
            need(min(lam) >= 0 and dot(lam, h) == 0, "nonnegative weights")
            row = [sign*f-t for f, t in zip(COST, lam)]
            need(all(dot(row, col) == 0 for k, col in columns.items()
                     if k not in measured), "lock identity")


def support(a, baseline, obs, num):
    ab = word_hist(a)
    m = profile(ab)
    changes = {k: m[k]-v for k, v in baseline.items() if m[k] != v}
    need(all(int(k[1:]).bit_count() >= 6 for k in changes), "low-order difference")
    need(changes == obs["moment_numerators"] and obs["denominator"] == 1, ("table", num))
    val = dot(COST, ab)
    need(val != 149 and val == 149+obs["delta_down"], ("loss", num))
    return val, sum(1 << j for j, name in enumerate(SIX) if name in changes)


def check_lower(all_supports):
    need(len(SIX) == 52, "available shapes")
    masks = [sum(1 << i for i in c) for c in combinations(range(52), 4)]
    sizes = [len(masks)]
    for i in CORE:
        masks = [x for x in masks if x & all_supports[i]]
        sizes.append(len(masks))
    need(sizes == [270725, 58849, 16235, 3915, 1515, 360, 160, 67, 5, 1, 0], sizes)
    print("remaining four-shape subsets:", sizes)


def main(quench, research):
    design = quench/"six-site-combinations"
    base = source(quench)
    h0 = word_hist(base)
    baseline = profile(h0)
    need(dot(COST, h0) == 149, "target count")
    check_locks(h0, read(design/"locking_weights.json"))
    old = read(design/"obstructions.json")
    good = {i for i, row in enumerate(old, 1)
            if all(a % row["denominator"] == 0 for a in row["moment_numerators"].values())}
    need(len(old) == 43 and len(good) == 30 and BAD <= good, "original tables")
    records = {i: row for i, row in enumerate(old, 1)}
    for j, changes in enumerate(read(research/"plaquette-consistency/joint.json")["extra"], 44):
        records[j] = {"denominator": 1, "moment_numerators": changes, "delta_down": 2}
    existing = read(research/"global-witnesses/flips.json")
    extra = read(ROOT/"additional.json")
    need(not existing.keys() & extra.keys(), "duplicate certificates")
    images = {int(i): v for i, v in (existing | extra).items()}
    need(set(images) == (good-BAD) | {44, 45}, "complete list")
    supports = {}
    for num, ids in sorted(images.items()):
        val, bits = support(flip(base, ids), baseline, records[num], num)
        supports[num] = bits
        print(num, "flips", len(ids), "downhill", val, "six", bits.bit_count())
    check_lower(supports)
    print("23 old and 2 new full images; 11 sufficient sets; global minimum = 5")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=ROOT.parent)
    parser.add_argument("--research", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    main(args.quench, args.research)
