"""Recheck the minimum-cardinality proof and test the frozen set on the other terminal samples."""
import argparse
import csv
import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path

import numpy as np

from local_model import GEOMETRY, GROUPS, LIFT, LOSS, LOW, NAMES, SIX, interval, model_inputs, moments, observed_indices


HERE = Path(__file__).resolve().parent
TARGET = (128, 80, 0)
PICKED = ("H95", "H119", "H189", "H207", "H238")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def check_original(data_dir, plan, hist, down):
    parts = [[], [], []]
    for name in ("trajectories.npz", "size-check.npz"):
        with np.load(data_dir/name, allow_pickle=False) as z:
            assert z["times"][-1] == 16384
            for a, b in zip(parts, (z["plan"], z["hist"][:, -1],
                                    z["obs"][:, -1, list(z["obs_names"]).index("down")])):
                a.append(b)
    for items, archived in zip(parts, (plan, hist, down)):
        np.testing.assert_array_equal(np.concatenate(items), archived)


def verify_obstructions(words):
    original = words.ravel().astype(np.int64)
    m = moments(original)
    assert int(original @ LOSS) == 149
    all_masks, integer_masks = [], []
    for row in json.loads((HERE/"obstructions.json").read_text(encoding="utf-8")):
        den = row["denominator"]
        changed = row["moment_numerators"]
        assert set(changed) <= set(NAMES) and den > 0
        u = np.array([changed.get(name, 0) for name in NAMES], dtype=np.int64)
        new = den*original + LIFT @ u
        assert min(new) >= 0
        delta = int((new-den*original) @ LOSS)
        assert delta != 0 and delta == row["delta_down"]*den
        m1 = moments(new)
        assert np.array_equal(m1[LOW], den*m[LOW])
        for j, (_, copies) in enumerate(GROUPS):
            np.testing.assert_array_equal(m1[copies] - den*m[copies], np.full(len(copies), u[j]))
        for copies in GEOMETRY.values():
            assert np.all(m1[copies] == m1[copies[0]])
        mask = sum(1 << j for j in range(52) if u[j] != 0)
        assert mask != 0
        all_masks.append(mask)
        if np.all(new % den == 0):
            integer_masks.append(mask)
    return all_masks, integer_masks


def survivors(k, masks):
    # One actual alternative table suffices for every candidate that misses its support.
    candidates = np.fromiter((sum(1 << j for j in s) for s in combinations(range(52), k)),
                             dtype=np.uint64, count=comb(52, k))
    for mask in masks:
        candidates = candidates[(candidates & np.uint64(mask)) != 0]
    return [tuple(SIX[j] for j in range(52) if (int(mask) >> j) & 1) for mask in candidates]


def search_certificate(words):
    masks, integer_masks = verify_obstructions(words)
    assert not survivors(4, integer_masks)
    # A short alternative proof uses only nine of the integral tables.
    # The first four supports are disjoint, leaving 3*5*3*6 choices.
    disjoint = [masks[j-1] for j in (1, 2, 3, 14)]
    rest = [masks[j-1] for j in (11, 27, 22, 13, 15)]
    assert all(m in integer_masks for m in disjoint + rest)
    assert all(a & b == 0 for a, b in combinations(disjoint, 2))
    choices = [sum(choice) for choice in product(
        *[[1 << j for j in range(52) if m & (1 << j)] for m in disjoint])]
    assert len(choices) == 270
    for obstruction, expected_left in zip(rest, (120, 50, 14, 6, 0)):
        choices = [s for s in choices if s & obstruction]
        assert len(choices) == expected_left
    five = survivors(5, masks)
    assert five and five[0] == PICKED
    m = moments(words)
    weights = json.loads((HERE/"locking_weights.json").read_text(encoding="utf-8"))
    assert set(weights) == {" ".join(shapes) for shapes in five}
    winners = []
    for shapes in five:
        base, lift, _ = model_inputs(m[LOW], shapes, m[observed_indices(shapes)])
        # No floating-point solver is needed for either of these two implications.
        # For nonnegative word counts w=base+lift@u, sign*LOSS@w >= (sign*LOSS-lambda)@base.
        for sign, key in ((1, "lower"), (-1, "upper")):
            lam = np.zeros(512, dtype=np.int64)
            for token, value in weights[" ".join(shapes)][key].items():
                assert token[0] in "HV" and 0 <= int(token[1:]) < 256 and value >= 0
                lam[(256 if token[0]=="V" else 0)+int(token[1:])] = value
            known = sign*LOSS - lam
            assert np.all(known @ lift == 0) and int(known @ base) == sign*149
        lo, hi, continuous = interval(m[LOW], shapes, m[observed_indices(shapes)])
        assert lo == hi == 149
        winners.append(dict(shapes=" ".join(shapes), down_lo=lo, down_hi=hi,
                            continuous_min_dual=continuous[0], continuous_min_primal=continuous[1],
                            continuous_max_primal=continuous[2], continuous_max_dual=continuous[3]))
    print(f"{len(integer_masks)} integral countertables cover all {comb(52, 4):,} four-shape choices.")
    print(f"{len(masks)} countertables leave {len(five)} of {comb(52, 5):,} five-shape choices; "
          "each survivor gives 149.")
    return winners


def transfer(plan, hist, down):
    rows = []
    for sample, words, true_count in zip(plan, hist, down):
        length, code, rep = map(int, sample)
        m = moments(words)
        assert int(words.ravel() @ LOSS) == true_count
        for copies in GEOMETRY.values():
            assert np.all(m[copies] == m[copies[0]])
        row = dict(L=length, T_over_Tc=code/100, replica=rep, design=int(tuple(sample)==TARGET),
                   bonds=2*length**2, down=int(true_count))
        for label, shapes in (("five", ()), ("selected", PICKED), ("six", SIX)):
            ix = observed_indices(shapes)
            lo, hi, _ = interval(m[LOW], shapes, m[ix])
            row[label+"_lo"], row[label+"_hi"] = lo, hi
        assert (row["five_lo"] <= row["selected_lo"] <= row["six_lo"] <= true_count
                <= row["six_hi"] <= row["selected_hi"] <= row["five_hi"])
        rows.append(row)
        if rep == 0:
            print(f"Verified L={length}, T/Tc={code/100:g}, first replica.", flush=True)
    return rows


def summarize(rows):
    cells = defaultdict(list)
    for r in rows:
        if not r["design"]:
            cells[r["L"], r["T_over_Tc"]].append(r)
    summary = []
    for (length, temp), group in cells.items():
        out = dict(L=length, T_over_Tc=temp, n=len(group))
        for model in ("five", "selected", "six"):
            ends = [(r[model+"_lo"], r[model+"_hi"]) for r in group]
            n = len(group)
            out[model+"_unique"] = sum(lo == hi for lo, hi in ends)
            out[model+"_mean_radius_pp"] = float(sum(
                Fraction(50*(hi-lo), row["bonds"]) for (lo, hi), row in zip(ends, group)) / n)
            out[model+"_mean_midpoint_error_pp"] = float(sum(
                Fraction(50*abs(hi+lo-2*row["down"]), row["bonds"])
                for (lo, hi), row in zip(ends, group)) / n)
        summary.append(out)
    return summary


def compare_ties(rows, hist, winners):
    all_rows, totals = [], []
    for group_id, winner in enumerate(winners, 1):
        selected = tuple(winner["shapes"].split())
        records = []
        for base, words in zip(rows, hist):
            if base["design"]:
                continue
            if selected == PICKED:
                lo, hi = base["selected_lo"], base["selected_hi"]
            elif base["five_lo"] == base["five_hi"]:
                lo = hi = base["five_lo"]
            else:
                m = moments(words)
                lo, hi, _ = interval(m[LOW], selected, m[observed_indices(selected)])
            assert (base["five_lo"] <= lo <= base["six_lo"] <= base["down"]
                    <= base["six_hi"] <= hi <= base["five_hi"])
            records.append(dict(set_id=group_id, L=base["L"], T_over_Tc=base["T_over_Tc"],
                                replica=base["replica"], down=base["down"], lo=lo, hi=hi,
                                unique=int(hi==lo),
                                new_unique=int(hi==lo and base["five_hi"]>base["five_lo"]),
                                narrower=int(hi-lo < base["five_hi"]-base["five_lo"])))
        all_rows.extend(records)
        totals.append(dict(set_id=group_id, shapes=winner["shapes"], n=len(records),
                           unique=sum(r["unique"] for r in records),
                           new_unique=sum(r["new_unique"] for r in records),
                           narrower=sum(r["narrower"] for r in records)))
        print(f"Audited held-out results for fixed set {group_id}/{len(winners)}.", flush=True)
    return all_rows, totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-data", type=Path, help="Directory of the two original quench NPZ archives.")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--certificate-only", action="store_true")
    args = parser.parse_args()
    with np.load(HERE/"terminal_counts.npz", allow_pickle=False) as z:
        plan, hist, down = z["plan"], z["hist"].astype(np.int64), z["down"]
        assert int(z["sweeps"]) == 16384
    assert len(plan) == 168 and len(set(map(tuple, plan))) == 168
    if args.source_data:
        check_original(args.source_data, plan, hist, down)
    index, = np.flatnonzero((plan == TARGET).all(axis=1))
    winners = search_certificate(hist[index])
    reflected = hist[index, ::-1]
    m = moments(reflected)
    lo, hi, _ = interval(m[LOW], PICKED, m[observed_indices(PICKED)])
    assert int(reflected.ravel() @ LOSS) == 149 and (lo, hi) == (133, 158)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/"minimum_sets.csv", winners)
    if not args.certificate_only:
        rows = transfer(plan, hist, down)
        write_csv(args.output/"sample_bounds.csv", rows)
        write_csv(args.output/"heldout_summary.csv", summarize(rows))
        alternatives, totals = compare_ties(rows, hist, winners)
        write_csv(args.output/"all_sets_transfer.csv", alternatives)
        write_csv(args.output/"all_sets_summary.csv", totals)
        print("Verified the design case and all 167 held-out terminal configurations.")
