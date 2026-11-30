"""Analyze exact local counts from square-lattice Kawasaki trajectories.

Run from this directory: python analyze.py --data data --output results
Simulation dependencies are unnecessary for the analysis.
"""
import argparse
import csv
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verify import STENCILS, energy_change


ORDER = np.array([k.bit_count() for k in range(256)])
EVEN_LOW = np.flatnonzero((ORDER % 2 == 0) & (ORDER <= 6))
PROPER = np.arange(255)
EVEN_WORD = ORDER % 2 == 0
FLAG = np.array([energy_change(tuple((x >> j) & 1 for j in range(8))) < 0
                 for x in range(256)], dtype=np.int64)
C = 5 / 64
BOOT_SEED = 920261130
BOOT_DRAWS = 5000


def walsh(values):
    """Unnormalized Walsh transform along the 256-word axis, in integer arithmetic."""
    a = np.array(values, dtype=np.int64, copy=True, order="C")
    for half in (1, 2, 4, 8, 16, 32, 64, 128):
        pairs = a.reshape(*a.shape[:-1], -1, 2, half)
        left = pairs[..., 0, :].copy()
        right = pairs[..., 1, :].copy()
        pairs[..., 0, :] = left + right
        pairs[..., 1, :] = left - right
    return a


COEF = walsh(FLAG)


def top_bounds(moments, masks):
    """Bounds on the *sum* of eight-spin products, one orientation at a time.

    Only the specified lower-order moments are passed to this function. Masks
    are either the 127 even proper subsets, or all 255 proper subsets.
    """
    a = np.zeros((*moments.shape[:-1], 256), dtype=np.int64)
    a[..., masks] = moments
    d = walsh(a)
    return -d[..., EVEN_WORD].min(axis=-1), d[..., ~EVEN_WORD].min(axis=-1)


def predict(mom6, mom7):
    """Inputs are observed moment sums, with separate horizontal/vertical rows."""
    low = (mom6 @ COEF[EVEN_LOW]).sum(axis=-1)
    limits = []
    for moments, masks in ((mom6, EVEN_LOW), (mom7, PROPER)):
        lower, upper = top_bounds(moments, masks)
        limits.append((lower.sum(axis=-1), upper.sum(axis=-1)))
    return low, limits


def validate_local():
    assert FLAG.sum() == 44 and COEF[-1] == 20 and not np.any(COEF[ORDER % 2 == 1])
    np.testing.assert_array_equal(walsh(COEF), 256 * FLAG)
    for sites in STENCILS:
        incident = {frozenset(((x, y), (x+dx, y+dy))) for x, y in sites
                    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))}
        assert len(incident) == 23
    # Two extremal word distributions with identical proper moments; both
    # predictors must accept the same input and return the full feasible range.
    fixture = np.stack([EVEN_WORD, ~EVEN_WORD]).astype(np.int64)
    m = walsh(fixture)
    np.testing.assert_array_equal(m[0, PROPER], m[1, PROPER])
    for masks in (EVEN_LOW, PROPER):
        lo, hi = top_bounds(m[:, masks], masks)
        np.testing.assert_array_equal(lo, [-128, -128])
        np.testing.assert_array_equal(hi, [128, 128])
    # A concentrated table has the opposite behavior, including with even inputs alone.
    one = np.zeros(256, dtype=np.int64)
    one[7] = 5
    for masks in (EVEN_LOW, PROPER):
        assert top_bounds(walsh(one)[masks], masks) == (-5, -5)


def initial_expectations(n):
    """Exact expectations for a uniformly shuffled lattice with n/2 atoms of each type."""
    def word_probability(k):
        return Fraction(comb(n//2, k) * comb(n//2, 8-k), comb(n, 8) * comb(8, k))
    p = sum(word_probability(int(k)) for k in ORDER[FLAG == 1])
    q = sum(((-1)**k) * comb(8, k) * word_probability(k) for k in range(9))
    assert q == Fraction(105, (n-1)*(n-3)*(n-5)*(n-7))
    return p, q


def verify_images(data):
    """Rebuild every published image's oriented histograms by coordinate indexing."""
    with np.load(data/"snapshots.npz", allow_pickle=False) as z, \
         np.load(data/"trajectories.npz", allow_pickle=False) as raw:
        grids, plan, hist = z["grids"], raw["plan"], raw["hist"]
        length = grids.shape[-1]
        yy, xx = np.indices((length, length))
        for row, code in enumerate(z["temp_codes"]):
            sample, = np.flatnonzero((plan == [length, code, int(z["replica"])]).all(axis=1))
            for column, instant in enumerate(z["times"]):
                time_index, = np.flatnonzero(raw["times"] == instant)
                grid = grids[row, column]
                assert grid.sum() == length**2 // 2
                for direction, sites in enumerate(STENCILS):
                    word = sum(grid[(yy+dy) % length, (xx+dx) % length].astype(np.int64) << j
                               for j, (dx, dy) in enumerate(sites))
                    np.testing.assert_array_equal(np.bincount(word.ravel(), minlength=256),
                                                  hist[sample, time_index, direction])
        print(f"Verified both oriented histograms from each of {grids.shape[0]*grids.shape[1]} saved grids.")


def analyze(plan, obs_names, obs, hist):
    n = (plan[:, 0].astype(np.int64)**2)[:, None]
    counts = dict(zip(obs_names, obs.transpose(2, 0, 1)))
    m = walsh(hist)
    np.testing.assert_array_equal(m[..., 0], np.broadcast_to(n[..., None], m.shape[:-1]))
    np.testing.assert_array_equal((hist @ FLAG).sum(axis=-1), counts["down"])
    top = m[..., -1].sum(axis=-1)
    np.testing.assert_array_equal(top, 2*(n - counts["t_walls"]))
    low, ((lo6, hi6), (lo7, hi7)) = predict(m[..., EVEN_LOW], m[..., PROPER])
    np.testing.assert_array_equal(256*counts["down"], low + COEF[-1]*top)
    assert np.all((lo6 <= lo7) & (lo7 <= top) & (top <= hi7) & (hi7 <= hi6))

    # Separate check of the bounds from the rarest *observed* words of each
    # parity. This check can see the full histogram; the predictor above cannot.
    for scale, cells, lo, hi in ((128, hist.astype(np.int64) + hist[..., ::-1], lo6, hi6),
                                 (256, hist, lo7, hi7)):
        np.testing.assert_array_equal(top-lo, scale*cells[..., EVEN_WORD].min(axis=-1).sum(axis=-1))
        np.testing.assert_array_equal(hi-top, scale*cells[..., ~EVEN_WORD].min(axis=-1).sum(axis=-1))

    p = counts["down"] / (2*n)
    wall = counts["walls"] / (2*n)
    p_low = low / (256*2*n)
    # Bits 1,2,3,4 are the four neighbors of the first endpoint.
    mt_sum = m[..., 30].sum(axis=-1)
    np.testing.assert_array_equal(mt_sum, 2*(n - 2*counts["t_negative"]))
    mt = mt_sum / (2*n)
    closure = p_low + C*mt**2
    result = dict(p=p, unlike=wall, box_m2=counts["box_numerator"]/(n*64**2),
                  m_t=mt, q8=top/(2*n), p_low=p_low,
                  ae_low=np.abs(p_low - p), ae_clipped=np.abs(np.clip(p_low, 0, wall) - p),
                  p_ind=closure, ae_ind=np.abs(closure-p))
    for order, (lo, hi) in ((6, (lo6, hi6)), (7, (lo7, hi7))):
        lower = p_low + C*lo/(2*n)
        upper = p_low + C*hi/(2*n)
        mid = (lower + upper)/2
        assert np.all((0 <= lower) & (lower <= p) & (p <= upper) & (upper <= wall))
        result.update({f"p{order}_lo": lower, f"p{order}_hi": upper,
                       f"ae_mid{order}": np.abs(mid - p), f"radius{order}": (upper-lower)/2,
                       f"exact{order}": (hi == lo).astype(int)})
    projected = np.clip(p_low, result["p6_lo"], result["p6_hi"])
    result.update(p_project6=projected, ae_project6=np.abs(projected-p))
    assert np.all(result["ae_project6"] <= result["ae_low"])
    return result


def pooled_rows(plan, times, hist):
    """Sum replica counts before bounding the mean, discarding replica labels."""
    for length, code in np.unique(plan[:, :2], axis=0):
        pick = (plan[:, 0] == length) & (plan[:, 1] == code)
        cells = hist[pick].sum(axis=0, dtype=np.int64)
        m = walsh(cells)
        low, limits = predict(m[..., EVEN_LOW], m[..., PROPER])
        n_bonds = 2*int(length)**2*int(pick.sum())
        p = (cells @ FLAG).sum(axis=-1) / n_bonds
        endpoints = [(low/256 + C*k)/n_bonds for pair in limits for k in pair]
        l6, u6, l7, u7 = endpoints
        assert np.all((l6 <= l7) & (l7 <= p) & (p <= u7) & (u7 <= u6))
        for j, instant in enumerate(times):
            yield [length, code/100, instant, pick.sum(), n_bonds, p[j],
                   *(x[j] for x in endpoints), (u6[j]-l6[j])/2, (u7[j]-l7[j])/2]


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        for row in rows:
            writer.writerow([format(float(v), ".12g") if isinstance(v, (float, np.floating)) else v
                             for v in row])


def summarize(plan, times, metrics, output):
    summary_metrics = ("p", "unlike", "box_m2", "q8", "ae_low", "ae_clipped", "ae_ind",
                       "ae_mid6", "radius6", "ae_mid7", "radius7", "ae_project6")
    write_csv(output/"per_trajectory.csv", ["L", "T_over_Tc", "replica", "sweeps", *metrics],
              ([length, code/100, rep, instant, *(v[i, j] for v in metrics.values())]
               for i, (length, code, rep) in enumerate(plan) for j, instant in enumerate(times)))
    rows = []
    for length in np.unique(plan[:, 0]):
        for code in np.unique(plan[:, 1]):
            pick = np.flatnonzero((plan[:, 0] == length) & (plan[:, 1] == code))
            pick = pick[np.argsort(plan[pick, 2])]
            np.testing.assert_array_equal(plan[pick, 2], np.arange(len(pick)))
            # Each bootstrap draw selects complete trajectories. Reuse the same
            # replica weights across temperatures for their shared initial states.
            rng = np.random.default_rng([BOOT_SEED, int(length)])
            draws = rng.integers(0, len(pick), size=(BOOT_DRAWS, len(pick)))
            weights = np.stack([(draws == i).sum(axis=1) for i in range(len(pick))], axis=1)/len(pick)
            cols = []
            for key in summary_metrics:
                values = metrics[key][pick]
                ci = np.quantile(weights @ values, [0.025, 0.975], axis=0)
                cols.extend([values.mean(axis=0), ci[0], ci[1]])
            for j, instant in enumerate(times):
                rows.append([length, code/100, instant, len(pick), *(v[j] for v in cols),
                             *(metrics[k][pick, j].sum() for k in ("exact6", "exact7"))])
    cols = [key + suffix for key in summary_metrics for suffix in ("", "_ci025", "_ci975")]
    write_csv(output/"summary.csv", ["L", "T_over_Tc", "sweeps", "replicas", *cols,
                                    "exact6_count", "exact7_count"], rows)


def run(data, output):
    validate_local()
    plans, batches, pooled = [], [], []
    archives = [data/"trajectories.npz"]
    if (data/"size-check.npz").exists():
        archives.append(data/"size-check.npz")
    times = None
    for archive in archives:
        with np.load(archive, allow_pickle=False) as z:
            if times is not None:
                np.testing.assert_array_equal(times, z["times"])
            plan, times, hist = z["plan"], z["times"], z["hist"]
            batches.append(analyze(plan, z["obs_names"], z["obs"], hist))
            pooled.extend(pooled_rows(plan, times, hist))
            plans.append(plan)
    plan = np.concatenate(plans)
    metrics = {k: np.concatenate([batch[k] for batch in batches]) for k in batches[0]}
    if (data/"snapshots.npz").exists():
        verify_images(data)
    output.mkdir(parents=True, exist_ok=True)
    summarize(plan, times, metrics, output)
    write_csv(output/"pooled.csv", ["L", "T_over_Tc", "sweeps", "replicas", "bonds", "p",
              "p6_lo", "p6_hi", "p7_lo", "p7_hi", "radius6", "radius7"], pooled)
    print(f"Integer identities and interval containment verified on {len(plan)*len(times)} records.")
    print("Initial random-mixture expectations by size (downhill, eight-spin):")
    for length in np.unique(plan[:, 0]):
        p, q = initial_expectations(int(length)**2)
        print(f"  L={length}: {float(p):.9f}, {float(q):.4g}")
    print(f"Wrote summary, per-trajectory and pooled CSV tables in {output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    run(args.data, args.output)
