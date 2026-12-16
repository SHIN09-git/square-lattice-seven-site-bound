"""Integer replay for all five-shape choices, Python 3.10+, stdlib only.

Uses geometry + snapshot decoder from ../global-minimum/verify.py.
"""
from argparse import ArgumentParser
from itertools import combinations
from math import comb
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"global-minimum"))

from verify import (COST, GROUPS, H, SIX, V, check_locks, dot, flip, lift_column,
                    need, profile, read, source, word_hist)


HIGH = {k: lift_column(copies) for k, copies in GROUPS.items()
        if int(k[1:]).bit_count() >= 6}
COEF = {k: dot(COST, v) for k, v in HIGH.items()}
BONDS = [(0, 0, H), (0, 1, H), (0, 0, V), (1, 0, V)]
# First entry on each row is negated; edge numbers match plaquette-consistency.
CUTS = {
    "P1": [(1, 158), (0, 165), (0, 197), (0, 229),
           (2, 225), (2, 229), (2, 237), (3, 42)],
    "P2": [(0, 90), (1, 193), (1, 197), (1, 209),
           (2, 118), (3, 69), (3, 197), (3, 229)]
}


def check_cuts():
    pts = sorted({(x+u, y+v) for x, y, s in BONDS for u, v in s})
    need(len(pts) == 12, "plaquette geometry")
    for i in range(4096):
        words = [sum(((i >> pts.index((x+u, y+v))) & 1) << j
                     for j, (u, v) in enumerate(s)) for x, y, s in BONDS]
        for terms in CUTS.values():
            e, w = terms[0]
            need(int(words[e] == w) <= sum(words[a] == q for a, q in terms[1:]),
                 "pointwise inequality")


def mask(names):
    return sum(1 << SIX.index(s) for s in set(names) if s in SIX)


def chosen(label):
    names = set(label.split())
    need(len(names) == 5 and names <= set(SIX), "measurement set")
    return mask(names)


def weights(proof, h, measured, goal, mode=None, relax=False):
    """Every row is a nonnegative affine function of the unknown moments."""
    scale, terms = proof
    need(type(scale) is int and scale > 0, "scale")
    w = [0]*512
    for symbol, val in terms.items():
        need(type(val) is int and val > 0, "positive multiplier")
        if symbol in CUTS:
            for j, (edge, word) in enumerate(CUTS[symbol]):
                w[256*(edge//2)+word] += val if j else -val
        elif symbol != "branch":
            need(symbol[0] in "HV" and 0 <= int(symbol[1:]) < 256, "word")
            w[256*"HV".index(symbol[0])+int(symbol[1:])] += val
    branch = terms.get("branch", 0)
    need(not branch or mode, "unjustified extra row")
    b = dot(w, h)
    if mode == "negative":
        b -= branch
    for k, col in HIGH.items():
        if k in measured and not (relax and k == 'H235'):
            continue
        c = dot(w, col)
        if mode == "negative" and k == "H125":
            c -= branch
        if mode == "nonnegative" and k == "H125":
            c += branch
        target = COEF[k]*goal if goal else int(k == "H235")
        if relax and k == "H235":
            need(c <= scale*target, ("one-sided coefficient", k, c, target))
        else:
            need(c == scale*target, ("coefficient", k, c, target))
    need(0 <= b < scale*(2 if goal else 1), ("bound", b, scale))


def upper_sets(h, original, new):
    check_cuts()
    check_locks(h, original)
    need(all(v % 2 == 0 for v in COEF.values()), "even changes")
    real = {chosen(k) for k in original}
    integer, p1, p2 = real.copy(), real.copy(), real.copy()
    all_keys = set(real)
    replacements = []
    for label, proof in new.items():
        measured = set(label.split())
        key = chosen(label)
        need(key not in all_keys, "repeated measurement set")
        all_keys.add(key)
        used = set().union(*(set(w) & set(CUTS) for q, w in proof.values()))
        need(len(used) <= 1, "at most one cut per proof")
        relax = not used
        if relax:
            need("H235" in measured, "one-sided case")
            integer.add(key)
        if "P1" not in used:
            p2.add(key)
        if "P2" not in used:
            p1.add(key)
        if set(proof) == {"lower_negative", "lower_nonnegative", "upper"}:
            weights(proof["lower_negative"], h, measured, 1, "negative", relax)
            weights(proof["lower_nonnegative"], h, measured, 1, "nonnegative", relax)
            weights(proof["upper"], h, measured, -1, relax=relax)
        elif set(proof) == {"guard"}:
            weights(proof["guard"], h, measured, 0)
            need("V250" in measured and "H235" not in measured, "guard set")
            replacements.append(mask((measured-{"V250"}) | {"H235"}))
        else:
            need(set(proof) == {"lower", "upper"}, "two bounds")
            weights(proof["lower"], h, measured, 1, relax=relax)
            weights(proof["upper"], h, measured, -1, relax=relax)
    need(len(replacements) == 3 and set(replacements) <= integer-real, "guard application")
    result = real, integer, p1, p2, all_keys
    need([len(x) for x in result] == [11, 16, 19, 21, 24], "set counts")
    return result


def old_tables(h, obs):
    """All old rows have integer objective but need not have integer words."""
    real, integer, p1, p2 = [], [], [], []
    for row in obs:
        d = row["denominator"]
        z = row["moment_numerators"]
        need(type(d) is int and d >= 1 and set(z) <= HIGH.keys(), "old record")
        need(all(type(v) is int and v for v in z.values()), "moment differences")
        hp = [d*t+sum(HIGH[k][i]*v for k, v in z.items()) for i, t in enumerate(h)]
        need(min(hp) >= 0, "nonnegative word count")
        diff = dot(COST, hp)-149*d
        need(diff != 0 and diff % d == 0, "changed integer answer")
        real.append(mask(z))
        if all(t % d == 0 for t in hp):
            integer.append(mask(z))
            for which, accepted in (("P1", p1), ("P2", p2)):
                terms = CUTS[which]
                vals = [hp[256*(e//2)+w] for e, w in terms]
                if vals[0] <= sum(vals[1:]):
                    accepted.append(mask(z))
    need((len(real), len(integer)) == (43, 30), "original list")
    return real, integer, p1, p2


def full_images(a, h, research):
    old = read(research/"global-witnesses/flips.json")
    others = read(research/"global-minimum/additional.json")
    fresh = read(ROOT/"images.json")
    images = {int(k): v for k, v in (old | others | fresh).items()}
    need(len(images) == len(old)+len(others)+len(fresh) == 35, "distinct image ids")
    need(len(old)+len(others) == 25 and sorted(map(int, fresh)) == list(range(46, 56)),
         "image batches")
    baseline = profile(h)
    out = []
    for i, ids in sorted(images.items()):
        hp = word_hist(flip(a, ids))
        v = dot(COST, hp)
        need(v != 149, ("unchanged answer", i))
        dz = {k for k, z in profile(hp).items() if z != baseline[k]}
        need(dz <= HIGH.keys(), ("low-order change", i))
        out.append(mask(dz))
        if str(i) in fresh:
            print("image", i, "flips", len(ids), "value", v, "support", out[-1].bit_count())
    return out


def main(quench, research):
    a = source(quench)
    h = word_hist(a)
    need(dot(COST, h) == 149, "baseline")
    need(profile(h)["H235"] == 5472 and profile(h)["H125"] == 5132, "thresholds")
    design = quench/"six-site-combinations"
    locks = upper_sets(h, read(design/"locking_weights.json"), read(ROOT/"locks.json"))
    real, integer, p1, p2 = old_tables(h, read(design/"obstructions.json"))
    global_changes = full_images(a, h, research)
    need(len(SIX) == 52 and len(HIGH) == 70, "family size")
    count = 0
    alive = []
    for q in combinations(range(52), 5):
        key = sum(1 << j for j in q)
        count += 1
        if all(key & t for t in global_changes[:25]):
            alive.append(key)
    need(count == comb(52, 5) == 2598960 and len(alive) == 191, "first filter")
    joint = {key for key in alive if all(key & t for t in global_changes[25:])}
    only1 = {key for key in joint if all(key & t for t in p1)}
    only2 = {key for key in joint if all(key & t for t in p2)}
    discrete = {key for key in joint if all(key & t for t in integer)}
    relaxed = {key for key in discrete if all(key & t for t in real)}
    need((relaxed, discrete, only1, only2, joint) == locks, "necessary vs sufficient sets")
    print("all subsets", count, "after prior images", len(alive))
    print("real / integer / +P1 / +P2 / both or full grid:", *(len(x) for x in locks))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=ROOT.parent)
    parser.add_argument("--research", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    main(args.quench, args.research)
