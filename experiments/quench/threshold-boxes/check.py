"""Certificate for maximal threshold boxes at the anchor image. Python stdlib."""
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"five-classification"))

from classify import COEF, CUTS, HIGH, check_cuts, main as classify
from verify import COST, SIX, dot, flip, need, profile, read, source, word_hist


def certificate(h, rules, proof, which):
    """Prove G>=-b/q by nonnegative complete-word, plaquette and branch rows."""
    q, terms = proof if isinstance(proof, list) else (1, proof)
    need(type(q) is int and q > 0, "scale")
    w = [0]*512
    for name, t in terms.items():
        need(type(t) is int and t > 0, "positive multiplier")
        if name in CUTS:
            for j, (edge, word) in enumerate(CUTS[name]):
                w[256*(edge//2)+word] += t if j else -t
        elif name != "branch":
            need(name[0] in "HV" and 0 <= int(name[1:]) < 256, "word")
            w[256*"HV".index(name[0])+int(name[1:])] += t
    value = dot(w, h)
    branch = terms.get("branch", 0)
    need(not branch or which in ("lower_negative", "lower_nonnegative"), "branch")
    if which == "lower_negative":
        value -= branch
        branch *= -1
    for k, col in HIGH.items():
        lhs = dot(w, col)+(branch if k == "H125" else 0)
        target = int(k == "H235") if which == "guard" else COEF[k]*(-1 if which == "upper" else 1)
        r = q*target-lhs
        if k not in rules:
            need(r == 0, ("unmeasured", k, r))
        elif rules[k] == "+":
            need(r >= 0, ("need nonnegative", k, r))
        elif rules[k] == "-":
            need(r <= 0, ("need nonpositive", k, r))
        else:
            need(rules[k] == "=", "unknown rule")
    need(0 <= value < q*(1 if which == "guard" else 2), "strict bound")


def sufficiency(h, signs, base, replacement):
    check_cuts()
    need(all(v % 2 == 0 for v in COEF.values()), "even differences")
    need(set(signs) == set(base) and len(signs) == 24, "labels")
    need(replacement.keys() <= signs.keys(), "new weights")
    proved, deferred = [], []
    for label, text in signs.items():
        rules = dict(zip(label.split(), text, strict=True))
        need(len(rules) == 5 and set(rules) <= set(SIX) and set(text) <= set("+-="),
             "five conditions")
        proof = base[label].copy()
        if label in replacement:
            tag = "lower_negative" if "lower_negative" in proof else "lower"
            need(tag in proof, "replacement tag")
            proof[tag] = replacement[label]
        for tag, row in proof.items():
            certificate(h, rules, row, tag)
        if set(proof) == {"guard"}:
            need("H235" not in rules and "V250" in rules, "guard setup")
            deferred.append({k: v for k, v in rules.items() if k != "V250"} | {"H235": "+"})
        else:
            need(set(proof) == {"upper", "lower"} or
                 set(proof) == {"upper", "lower_negative", "lower_nonnegative"},
                 "both sides")
            proved.append(rules)
    need(len(deferred) == 3 and all(d in proved for d in deferred), "guard transfer")


def images(a, h, research):
    batches = read(research/"global-witnesses/flips.json")
    batches |= read(research/"global-minimum/additional.json")
    baseline = profile(h)
    out = {}
    for idx, flips in batches.items():
        hp = word_hist(flip(a, flips))
        dz = {k: v-baseline[k] for k, v in profile(hp).items() if baseline[k] != v}
        need(dz.keys() <= HIGH.keys() and dot(COST, hp) != 149, "image check")
        out[int(idx)] = dz
    return out


def sharpness(signs, img):
    # A single count moved by exactly 1, all four other measured counts unchanged.
    checks = 0
    for label, text in signs.items():
        names = label.split()
        for k, sign in zip(names, text, strict=True):
            for step in ((-1,) if sign == "+" else (1,) if sign == "-" else (-1, 1)):
                need(any(dz.get(k) == step and all(t == k or not dz.get(t) for t in names)
                         for dz in img.values()), ("missing adjacent example", label, k, step))
                checks += 1
    need(checks == 123, "number of directed boundary tests")
    print("all", checks, "adjacent boundary tests have actual images")


def main(quench, research, quick):
    if not quick:
        classify(quench, research)
    a = source(quench)
    h = word_hist(a)
    p = read(ROOT/"boxes.json")
    signs = {s: item["signs"] for s, item in p.items()}
    counts = profile(h)
    for s, item in p.items():
        need([counts[k] for k in s.split()] == item["anchor"], "anchor counts")
    base = read(quench/"six-site-combinations/locking_weights.json")
    base |= read(research/"five-classification/locks.json")
    sufficiency(h, signs, base, read(ROOT/"additional_weights.json"))
    sharpness(signs, images(a, h, research))
    eq = [s.count("=") for s in signs.values()]
    need(eq.count(0) == 21 and eq.count(1) == 3, "box types")
    need(sum(2**(5-v) for v in eq) == 720, "exact or threshold rules")
    print("24 maximal boxes; 21 pure one-sided; 720 exact-or-tight-threshold rules")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=ROOT.parent)
    parser.add_argument("--research", type=Path, default=ROOT.parent)
    parser.add_argument("--quick", action="store_true", help="assume prior exact classification")
    args = parser.parse_args()
    main(args.quench, args.research, args.quick)
