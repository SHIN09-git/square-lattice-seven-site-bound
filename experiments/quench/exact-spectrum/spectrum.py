"""Sharp spectrum for the specified five-site observations, integer replay."""
from argparse import ArgumentParser
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/"five-classification"))

from classify import BONDS, COEF, CUTS, HIGH
from verify import COST, dot, flip, need, profile, read, source, word_hist

ALL_CUTS = {
    **CUTS,
    "P3": [(3, 58), (0, 165), (0, 169), (0, 173),
           (1, 138), (1, 154), (2, 193), (2, 225)],
    "P4": [(1, 14), (0, 165), (0, 173), (2, 193),
           (2, 197), (3, 10), (3, 14), (3, 30)],
    "P5": [(2, 129), (0, 129), (0, 193), (0, 225),
           (1, 10), (1, 138), (3, 154), (3, 186)]
}


def pointwise():
    pts = sorted({(x+u, y+v) for x, y, s in BONDS for u, v in s})
    need(len(pts) == 12, "plaquette size")
    positive = dict.fromkeys(ALL_CUTS, 0)
    for i in range(4096):
        w = [sum(((i >> pts.index((x+u, y+v))) & 1) << j
                 for j, (u, v) in enumerate(s)) for x, y, s in BONDS]
        for name, terms in ALL_CUTS.items():
            z = sum((1 if t else -1)*int(w[e] == q) for t, (e, q) in enumerate(terms))
            need(z >= 0, "pointwise inequality")
            if name in ("P4", "P5"):
                need(z in (0, 1), "new cuts are indicators")
            positive[name] += z > 0
    need(positive["P4"] == positive["P5"] == 96, "new cut sizes")


def row(terms):
    w = [0]*512
    for name, v in terms.items():
        need(type(v) is int and v > 0, "positive weight")
        if name in ALL_CUTS:
            for j, (e, q) in enumerate(ALL_CUTS[name]):
                w[256*(e//2)+q] += v if j else -v
        elif name != "branch":
            need(name[0] in "HV" and 0 <= int(name[1:]) < 256, "word index")
            w[256*"HV".index(name[0])+int(name[1:])] += v
    return w


def dual(h, terms, allowed, num, den, target, mode=0):
    # Weighted sum equals target + num/den * (new loss count - 149).
    need((set(terms) & set(ALL_CUTS)) <= set(allowed), "unavailable cut")
    w, branch = row(terms), terms.get("branch", 0)
    need(not branch or mode, "branch scope")
    constant = dot(w, h) - (branch if mode == 1 else 0)
    need(constant == target, "constant")
    for name, v in HIGH.items():
        coef = dot(w, v) + (mode*branch if name == "H95" else 0)
        need(den*coef == num*COEF[name], ("column", name))


def primal(h, q, z):
    need(type(q) is int and q >= 1 and set(z) <= HIGH.keys(), "test record")
    need(all(type(v) is int for v in z.values()), "numerators")
    hp = [q*t+sum(HIGH[k][i]*v for k, v in z.items()) for i, t in enumerate(h)]
    need(min(hp) >= 0 and dot(COST, hp) == 133*q, "raw table at 133")
    return {k: dot(row({k: 1}), hp) for k in ALL_CUTS}


def main(quench, research):
    a = source(quench)
    h = word_hist(a)
    need(dot(COST, h) == 149 and len(HIGH) == 70, "baseline")
    need(profile(h)["H95"] == 5455, "branch threshold")
    need(all(c % 2 == 0 for c in COEF.values()), "parity")
    pointwise()
    p = read(ROOT/"weights.json")
    dual(h, p["rawLower"], [], 1, 2, 8)
    dual(h, p["upper"], [], -1, 2, 6)
    dual(h, p["lower"], ["P4", "P5"], 1, 2, 7)
    dual(h, p["nonpositive"], ["P4"], 1, 1, 15, -1)
    dual(h, p["positive"], ["P4"], 1, 1, 12, 1)
    print("certified bounds: raw 133..161; P4 + P5 135..161; integer + P4 135..161")
    test = primal(h, 1, p["raw133"])
    need([test[s] for s in ALL_CUTS] == [1, 0, 1, -1, 0], "integer counterexample")
    q, z = p["relaxed133"]
    need(q == 2 and z["H95"] == 1 and primal(h, q, z)["P4"] >= 0, "relaxed example")
    print("integer counterexample cuts:", test, "; P4 alone allows fractional 133")
    values = {149}
    baseline = profile(h)
    batches = [
        (read(research/"global-witnesses/flips.json"), {2, 15, 27}),
        (read(research/"global-minimum/additional.json"), {3}),
        (read(ROOT/"images.json"), set(range(56, 65)))
    ]
    for records, ids in batches:
        for i in sorted(ids):
            hp = word_hist(flip(a, records[str(i)]))
            need(all(k in HIGH or count == baseline[k] for k, count in profile(hp).items()),
                 "low-order mismatch")
            y = dot(COST, hp)
            need(y not in values, "repeated answer")
            print("image", i, "flips", len(records[str(i)]), "downhill", y)
            values.add(y)
    need(values == set(range(135, 162, 2)), "missing values")
    print("exact global possibilities:", sorted(values))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--quench", type=Path, default=ROOT.parent)
    parser.add_argument("--research", type=Path, default=ROOT.parent)
    args = parser.parse_args()
    main(args.quench, args.research)
