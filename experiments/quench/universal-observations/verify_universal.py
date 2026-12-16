"""Optimal nonadaptive observations. Python 3.10+, no optimizer."""
from argparse import ArgumentParser
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"affine-decoders"))
sys.path.insert(0, str(ROOT.parent/"exact-spectrum"))
from verify_affine import HIGH, SIX, classify_support, idx, missing_words
from spectrum import pointwise, row
from verify import COST, dot, flip, need, profile, read, source, word_hist


def rounding(h, forced, rec, branch):
    """Upper and lower identities have the same linear center."""
    observed = set(rec["observed"])
    need(len(observed) == 20 and observed <= set(SIX) and "H235" not in observed,
         "rounding input")
    q, m = rec["scale"], rec["coefficients"]
    need(type(q) is int and q > 0 and m.keys() <= observed, "affine center")
    need(all(type(x) is int for x in m.values()), "center coefficients")
    if branch:
        need("H111" in observed, "branch observable")
    constants = {}
    for side, sign in (("lower", 1), ("upper", -1)):
        terms, zeros = rec[side]
        need({s for s in terms if s.startswith("P")} <= {"P2", "P4"}, "cuts")
        w = row(terms)
        for name, t in zeros.items():
            need(idx(name) in forced and type(t) is int, "zero-frequency row")
            w[idx(name)] += t
        u = terms.get("branch", 0)
        need(branch or not u, "unconditional branch")
        constants[side] = dot(w, h)-(u if branch == 1 else 0)
        for k, col in HIGH.items():
            lhs = dot(w, col)+(branch*u if k == "H111" else 0)
            rhs = sign*(q*int(k == "H235")-m.get(k, 0))
            need(lhs == rhs, ("rounding identity", k, lhs, rhs))
    a, b = constants["lower"], constants["upper"]
    need(0 <= a+b < q and rec["constant"] == b, "width")
    print("branch", branch, "q, a, b:", q, a, b)
    return frozenset(observed)


def optimal_inputs(h, research):
    p = read(research/"affine-decoders/proof.json")
    _, forced = missing_words(h, p)
    classify_support(forced, 30, 35, (20, 2), p["integer"])
    pointwise()
    t = read(ROOT/"rounding.json")
    need(len(t) == 3, "rounding rules")
    affine = p["integer"]
    options = {frozenset(s): (s, []) for s in affine}
    keys = [rounding(h, forced, rec, b) for rec, b in zip(t, (0, -1, 1), strict=True)]
    need(keys[1] == keys[2], "same inputs in both branches")
    for a, key, rules in ((affine[1], keys[0], t[:1]), (affine[0], keys[1], t[1:])):
        need(set(a)-key == {"H235"}, "only one missing input to affine formula")
        options[key] = (a, rules)
    need(len(options) == 4, "distinct input sets")
    return options


def decode(dz, formula, rules):
    """dz contains only the measured six-site changes, relative to the anchor."""
    x = dz.copy()
    if rules:
        r = rules[0] if len(rules) == 1 or dz["H111"] <= 0 else rules[1]
        total = r["constant"]+sum(z*dz[k] for k, z in r["coefficients"].items())
        x["H235"] = total // r["scale"]  # floor, also for negative numerators
    return 149+sum(z*x[k] for k, z in formula.items())


def check_images(a, h, options):
    data = read(ROOT/"witnesses.json")
    baseline = profile(h)
    records = {}
    branches = set()
    for label, text in data["pixels"].items():
        need(len(text) % 4 == 0, "four hex digits per flip")
        ids = [int(text[j:j+4], 16) for j in range(0, len(text), 4)]
        hp = word_hist(flip(a, ids))
        m = profile(hp)
        need(all(k in HIGH or v == baseline[k] for k, v in m.items()), "low moments")
        y = dot(COST, hp)
        dz = {k: m[k]-baseline[k] for k in SIX}
        records[int(label)] = y, dz
        branches.add(dz["H111"] <= 0)
        for obs, (aff, rules) in options.items():
            need(decode({k: dz[k] for k in obs}, aff, rules) == y,
                 ("recovered answer", label))
    need(len(records) == 61 and branches == {True, False}, "image coverage")
    supports = []
    for i, j in data["pairs"]:
        yi, x = records[i]
        yj, z = records[j]
        need(yi != yj, ("same result", i, j))
        d = frozenset(k for k in SIX if x[k] != z[k])
        need(d, "empty support")
        supports.append(d)
    need(len(supports) == 32, "pair count")
    return frozenset(supports)


@lru_cache(None)
def hitting(edges):
    """Return the minimum cardinality and ALL minimizers."""
    if not edges:
        return 0, {frozenset()}
    chosen = min(edges, key=lambda e: (len(e), sorted(e)))
    best, ways = 53, set()
    for k in sorted(chosen):
        n, opts = hitting(frozenset(e for e in edges if k not in e))
        if n+1 < best:
            best, ways = n+1, set()
        if n+1 == best:
            ways.update(s | {k} for s in opts)
    return best, ways


def main(quench, research):
    a = source(quench)
    h = word_hist(a)
    need(dot(COST, h) == 149 and profile(h)["H111"] == 5342, "anchor")
    options = optimal_inputs(h, research)
    lower, survivors = hitting(check_images(a, h, options))
    need(lower == 20 and survivors == set(options), "lower meets upper")
    print("61 complete images, 32 pairs: minimum 20, exactly four input sets")
    common = set.intersection(*(set(x) for x in survivors))
    print("common", sorted(common))
    for obs, (_, rules) in options.items():
        print("rounded" if rules else "affine", sorted(obs-common))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=ROOT.parent)
    parser.add_argument("--research", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    main(args.quench, args.research)
