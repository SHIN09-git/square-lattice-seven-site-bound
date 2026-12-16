"""Exact affine-hull and sparsity certificate. Python 3.10+, stdlib only."""
from argparse import ArgumentParser
from fractions import Fraction as Q
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"five-classification"))
from classify import COEF, HIGH
from verify import COST, SIX, dot, flip, need, profile, read, source, word_hist


OTHER = [k for k in HIGH if k not in SIX]
NAMES = OTHER+SIX
C = [COEF[k] for k in NAMES]
D = [[HIGH[k][i] for k in NAMES] for i in range(512)]


def idx(name):
    j = int(name[1:])
    need(0 <= j < 256, "word")
    return 256*"HV".index(name[0])+j


def combine(weights):
    row = [0]*512
    for s, v in weights.items():
        need(type(v) is int and v > 0, "positive multiplier")
        row[idx(s)] = v
    return row


def missing_words(h, p):
    # 32 words absent for every nonnegative real table with these low moments.
    w = combine(p["base"])
    need(len(p["base"]) == 32 and dot(w, h) == 0, "base value")
    need(all(dot(w, v) == 0 for v in HIGH.values()), "base linear identity")
    fixed = {idx(s) for s in p["base"]}
    need(len(fixed) == 32, "distinct words")
    q, z = p["interior"]
    need(type(q) is int and q > 0 and z.keys() <= HIGH.keys(), "interior")
    need(all(type(x) is int for x in z.values()), "interior numerators")
    hp = [q*t+sum(HIGH[k][i]*v for k, v in z.items()) for i, t in enumerate(h)]
    need(all(x == 0 if i in fixed else x > 0 for i, x in enumerate(hp)), "strict point")
    # A second family is strictly smaller than 1 for every real table.
    forced = fixed.copy()
    for s, (scale, terms) in p["extra"].items():
        i = idx(s)
        need(i not in forced and type(scale) is int and scale > 0, "new word")
        w = combine(terms)
        w[i] += scale
        need(dot(w, h) == scale-1 and all(dot(w, v) == 0 for v in HIGH.values()),
             ("integer-only identity", s))
        forced.add(i)
    need(len(forced) == 40, "integer zeros")
    return fixed, forced


def rref(rows, width=None):
    a = [[Q(v) for v in r] for r in rows]
    pivots = []
    if width is None:
        width = len(a[0])
    for j in range(width):
        i = len(pivots)
        choice = next((k for k in range(i, len(a)) if a[k][j]), None)
        if choice is None:
            continue
        a[i], a[choice] = a[choice], a[i]
        f = a[i][j]
        a[i] = [x/f for x in a[i]]
        for k, row in enumerate(a):
            if k != i and row[j]:
                a[k] = [x-row[j]*v for x, v in zip(row, a[i], strict=True)]
        pivots.append(j)
    return a[:len(pivots)], pivots


def rank(rows):
    return len(rref(rows)[1])


def family(fixed):
    """Eliminate seven/eight-site columns first; retain all six-site freedom."""
    a, pivots = rref([D[i] for i in sorted(fixed)])
    v = C.copy()
    for r, i in zip(a, pivots, strict=True):
        v = [y-v[i]*x for y, x in zip(v, r, strict=True)]
    n = len(OTHER)
    need(not any(v[:n]), "loss does not factor through six-site data")
    R = [r[n:] for r, i in zip(a, pivots, strict=True) if i >= n]
    return v[n:], R, len(pivots)


def components(R):
    """Connected components of parameters and affected coordinates."""
    blocks = []
    for i, row in enumerate(R):
        coords = {j for j, x in enumerate(row) if x}
        need(coords, "zero parameter")
        params, keep = [i], []
        for old, cols in blocks:
            if coords & cols:
                params.extend(old)
                coords |= cols
            else:
                keep.append((old, cols))
        blocks = keep+[(params, coords)]
    return blocks


def best_block(v, R, params, cols):
    # At any support minimum the vanishing-coordinate equations span
    # parameter space. Enumerate their square nonsingular submatrices.
    d = len(params)
    answers = set()
    coords = sorted(cols)
    for selected in combinations(coords, d):
        rows = [[R[i][j] for i in params]+[-v[j]] for j in selected]
        a, pivots = rref(rows, d)
        if len(pivots) < d:
            continue
        t = [row[-1] for row in a]
        y = tuple(v[j]+sum(x*R[i][j] for i, x in zip(params, t, strict=True))
                  for j in coords)
        answers.add(y)
    need(answers, "block has no basis")
    best = min(sum(x != 0 for x in y) for y in answers)
    return [{j: x for j, x in zip(coords, y, strict=True) if x}
            for y in answers if sum(x != 0 for x in y) == best]


def classify_support(fixed, rank_expected, dim_six, sizes, records):
    v, R, dim = family(fixed)
    need(dim == rank_expected and len(R) == 52-dim_six, "affine dimensions")
    pure = {j: x for j, x in enumerate(v) if x and not any(r[j] for r in R)}
    solutions = [pure]
    details = []
    for params, cols in components(R):
        choices = best_block(v, R, params, cols)
        solutions = [a | b for a in solutions for b in choices]
        details.append((len(params), len(cols), len(choices[0]), len(choices)))
    canonical = {tuple(sorted((SIX[j], x) for j, x in s.items())) for s in solutions}
    need(all(set(s) <= set(SIX) and all(type(x) is int and x for x in s.values())
             for s in records), "coefficient data")
    need(canonical == {tuple(sorted(s.items())) for s in records}, "all minimal formulas")
    bits, count = sizes
    need(len(records) == len(canonical) == count and all(len(r) == bits for r in records),
         "support size/count")
    print("affine dimension", 70-dim, "six-site dimension", dim_six,
          "fixed nonzero coefficients", len(pure))
    print("nontrivial (parameter count, coordinates, cost, ways):",
          [q for q in details if q[2]])
    print("sparsest decoders:", len(records), "using", bits, "shapes")


def image_rank(a, h, forced, research, formulas):
    batches = [
        read(research/"global-witnesses/flips.json"),
        read(research/"global-minimum/additional.json"),
        read(research/"five-classification/images.json"),
        read(research/"exact-spectrum/images.json"),
        read(ROOT/"images.json")
    ]
    baseline = profile(h)
    rows = []
    absent = {i for i, c in enumerate(h) if not c}
    for batch in batches:
        for label, flips in batch.items():
            hp = word_hist(flip(a, flips))
            obs = profile(hp)
            need(all(k in HIGH or x == baseline[k] for k, x in obs.items()), "low order")
            dz = [obs[k]-baseline[k] for k in NAMES]
            need(all(dot(r, dz) == x-y for r, x, y in zip(D, hp, h, strict=True)), "lift")
            actual = dot(COST, hp)
            for m in formulas:
                answer = 149+sum(t*(obs[k]-baseline[k]) for k, t in m.items())
                need(answer == actual, ("image", label, "formula"))
            rows.append(dz)
            absent.intersection_update(i for i, c in enumerate(hp) if not c)
    need(absent == forced, "no other forced zeros")
    need(len(rows) == 54 and rank(rows) == 40 and rank([r[18:] for r in rows]) == 35,
         "complete-image dimensions")
    print("54 actual images: rank 40, six-site projection rank 35, exactly 40 absent words")


def main(quench, research):
    a = source(quench)
    h = word_hist(a)
    need(dot(COST, h) == 149 and len(OTHER) == 18 and len(SIX) == 52, "input")
    p = read(ROOT/"proof.json")
    fixed, forced = missing_words(h, p)
    classify_support(fixed, 24, 39, (28, 6), p["real"])
    classify_support(forced, 30, 35, (20, 2), p["integer"])
    image_rank(a, h, forced, research, p["real"]+p["integer"])
    vals = profile(h)
    for i, m in enumerate(p["integer"], 1):
        print("integer formula", i, "intercept", 149-sum(v*vals[k] for k, v in m.items()))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=ROOT.parent)
    parser.add_argument("--research", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    main(args.quench, args.research)
