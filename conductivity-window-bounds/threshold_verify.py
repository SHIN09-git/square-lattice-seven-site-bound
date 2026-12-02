"""Check the conductivity threshold at 6690, the fixed-family cutoff, and the existence cutoff."""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction as F
from functools import cache
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import block_energy as blocks
import finite_conductivity as fine
import one_third
import quadratic_pixels as quad
import rounded_seed as seed
import rounded_transfer as transfer
import rounded_verify
import verify

HERE = Path(__file__).resolve().parent
BRIDGE = HERE / "threshold_bounds.csv"
SMALL_EXAMPLES = HERE / "threshold_examples.csv"
TARGET = F(1, 25000)


def gap(upper):
    assert upper > 0
    return (1 / upper - upper) / 4


@cache
def fine_basis():
    p, h = 4, 8
    extensions = np.stack(
        [fine.quantize(fine.local_trial(p, h, k)[1], fine.EXTENSION_SCALE) for k in range(16)]
    )
    return fine.exact_local_matrices(p, h, extensions)


def fine_trial(image):
    p, h = 4, 8
    _, solution = fine.solve_image(image, p, h)
    trace = fine.quantize(solution.reshape(len(image), len(image), -1), 2 * p * fine.TRACE_FACTOR)
    return fine.exact_energy(image, p, fine.encode_trace(trace), *fine_basis())


@cache
def weights():
    with np.load(seed.CERTIFICATE) as z:
        return transfer.edge_weights(z["profile"], nonnegative=False)


@cache
def solver(modes):
    return blocks.Blocks(modes)


def bridge_trial(side, method):
    if method == "fine":
        return fine_trial(seed.pair(side)[0])
    if method.startswith("quadratic-"):
        growth = float(method.split("-")[1])
        ticks = quad.mesh(side, 16, growth)
        return quad.run(ticks, quad.tile_codes(side, ticks), weights())
    mode, rate, resolution, halo = method.split("-")
    assert mode == "b3"
    ticks = blocks.mesh(side, float(rate), int(resolution))
    return blocks.solve_cell(ticks, blocks.patterns(side, ticks), solver(3), halo=int(halo))


def bridge_records():
    with BRIDGE.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(row["side"]) for row in rows] == list(range(54, rounded_verify.FIRST, 2))
    records = {}
    for r in rows:
        u = F(int(r["normalized_upper_num"]), int(r["normalized_upper_den"]))
        assert gap(u) > TARGET
        records[int(r["side"])] = r["trial"], u
    return records


def run_chunk(chunk):
    with threadpool_limits(limits=1):
        rows = []
        for side, method in chunk:
            u = bridge_trial(side, method)
            if gap(u) <= TARGET:
                raise ArithmeticError(f"Threshold not certified for L={side}")
            rows.append((side, method, u))
        return rows


def bridge(records, workers):
    jobs = [(n, method) for n, (method, _) in records.items()]
    chunks = [jobs[i::workers] for i in range(workers)]
    if workers == 1:
        rebuilt = run_chunk(jobs)
    else:
        with ProcessPoolExecutor(workers) as pool:
            rebuilt = [row for batch in pool.map(run_chunk, chunks) for row in batch]
    assert sorted(n for n, _, _ in rebuilt) == sorted(records)
    return sorted(rebuilt)


def small_fixed(side):
    assert side in (52, 54)
    with np.load(HERE / "threshold_small.npz") as z:
        p, forms, den = transfer.pixel_forms()
        ua, ub = (
            fine.exact_energy(im, p, z[tag + str(side)], forms, den)
            for tag, im in zip("AB", seed.pair(side))
        )
    low, high = gap(ua), -gap(ub)
    assert low <= high and ((0 < low <= high < TARGET) if side == 52 else (TARGET < low))
    return low, high


def precise():
    with np.load(HERE / "threshold_6690.npz") as archive:
        ticks = archive["ticks"]
        m = int(archive["modes"])
        assert (
            ticks.dtype == np.int64
            and ticks[0] == 0
            and ticks[-1] == 3345
            and np.all(np.diff(ticks) > 0)
        )
        required = {
            e
            for parts in transfer.patches(6690)
            for rect in parts
            for x in rect[:4]
            for e in (x // 2, (x + 1) // 2, (x - 1) // 2)
        }
        assert required.issubset(set(map(int, ticks)))
        pat = blocks.patterns(6690, ticks)
        ua, ub = (
            blocks.verify_field(ticks, c, solver(m), archive[tag])
            for c, tag in zip((pat, 511 - pat), "AB")
        )
        low, high = gap(ua), -gap(ub)
        assert TARGET < low <= high
        return ua, ub, low, high


def small_image(row):
    n = int(row["side"])
    kind = row["geometry"]
    if kind == "patches":
        args = [int(row[k]) for k in ("p", "q", "half_width", "half_height")]
        image = seed.pair_from_dimensions(n, *args)[0]
    elif kind == "cross":
        image = verify.enlarge(verify.CROSS, n // 4)
    elif kind == "six":
        image = verify.binary_image(("100000", "001110", "010101", "011111", "010101", "001110"))
    elif kind == "original":
        image = one_third.sample_pair(n)[0]
    else:
        raise ValueError(kind)
    return 1 - image if int(row["swap"]) else image


def check_examples():
    # At L=2 a half-filled image lies in one of three translation classes.
    from itertools import combinations

    seen = {}
    for pair in combinations(range(4), 2):
        im = np.zeros(4, dtype=np.uint8)
        im[list(pair)] = 1
        im = im.reshape(2, 2)
        key = verify.pair_counts(im)
        shape = min(np.roll(im, (j, i), axis=(0, 1)).tobytes() for i in range(2) for j in range(2))
        assert seen.setdefault(key, shape) == shape
    assert len(seen) == 3
    with SMALL_EXAMPLES.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["side"]) for r in rows] == list(range(4, 54, 2))
    pairs = []
    for r in rows:
        im = small_image(r)
        n = len(im)
        complement = 1 - im
        assert 2 * int(im.sum()) == n * n
        assert any(
            np.array_equal(im, np.roll(np.rot90(im), shift, axis=(0, 1)))
            for shift in ((j, i) for j in range(n) for i in range(n))
        )
        assert verify.pair_counts(im) == verify.pair_counts(complement)
        s = (n + 2) // 3
        assert verify.window_counts(im, s) == verify.window_counts(complement, s)
        u = fine_trial(im)
        assert gap(u) > TARGET
        pairs.append((n, u))
    return pairs


def audit_block_traces():
    """Evaluate both sides of a recursive split pointwise, independently of its matrices."""
    model = solver(3)
    m = model.modes
    span = 4 * model.p

    def trace(w, h, data, edge, offset=F(0)):
        corner = [F(0), *data[:3]]
        ia, ib = blocks.ENDS[edge]
        a, b = corner[ia] + offset, corner[ib] + offset
        length = (w, w, h, h)[edge]
        params = data[blocks.edge_indices(w, h, m)[0][edge]]
        q = params[0] if length > 1 else F(0)
        c = params[int(length > 1) : int(length > 1) + m]
        slope = params[1 + m :] if length > 1 else [F(0)] * m

        def anchor(j):
            t = F(j, length)
            return a + (b - a) * t + 4 * t * (1 - t) * q

        vals = []
        for j in range(length):
            amps = [a0 + F(2 * j + 1 - length, length) * b0 for a0, b0 in zip(c, slope)]
            for l in range(span):
                v = anchor(j) + F(l, span) * (anchor(j + 1) - anchor(j))
                if l:
                    v += sum(
                        F(int(z), blocks.MODE_SCALE) * amp
                        for z, amp in zip(model.shape_int[l - 1], amps)
                    )
                vals.append(v)
        return vals + [anchor(length)]

    for w, h in ((2, 3), (5, 2), (4, 3), (1, 5), (7, 4)):
        for horizontal in (True, False):
            length = w if horizontal else h
            if length < 2:
                continue
            maps, outer = model.restrictions(w, h, horizontal)
            values = np.array(
                [F((11 * j * j + 3 * j + 7) % 41 - 20) for j in range(maps[0].shape[1])],
                dtype=object,
            )
            parent = [trace(w, h, values[:outer], e) for e in range(4)]
            cut = length // 2
            start = (parent[0] if horizontal else parent[2])[cut * span]
            child = []
            for i, t in enumerate(maps):
                v = (t.astype(object) @ values) / length**2
                k = cut if not i else length - cut
                a, b = (k, h) if horizontal else (w, k)
                child.append([trace(a, b, v, e, start if i else F(0)) for e in range(4)])
            aligned = (0, 1) if horizontal else (2, 3)
            near, far = (2, 3) if horizontal else (0, 1)
            for e in aligned:
                assert child[0][e][:-1] + child[1][e] == parent[e]
            assert child[0][far] == child[1][near]
            assert child[0][near] == parent[near] and child[1][far] == parent[far]


def audit_elements():
    """Compare integer moment weights with a literal fine-tile sum, and check both partitions."""
    audit_block_traces()
    raw = weights()
    for w, h in ((1, 1), (1, 5), (4, 3), (5, 6)):
        for parity, c0, c1 in ((0, 6, 9), (1, 6, 9), (1, 15, 15), (0, 4, 12)):
            g = np.zeros((9, 9), dtype=object)

            def basis(w, x):
                return [(w - x) * (w - 2 * x), 4 * x * (w - x), x * (2 * x - w)]

            for j in range(h):
                for i in range(w):
                    code = (c0, c1)[(parity + i + j) % 2]
                    corners = [
                        np.outer(basis(h, j + y), basis(w, i + x)).ravel()
                        for x, y in transfer.CORNERS
                    ]
                    for e, (a, b) in enumerate(transfer.EDGES):
                        d = (corners[b] - corners[a]).astype(object)
                        g += int(raw[code, e]) * np.outer(d, d)
            den = w**4 * h**4 * transfer.WEIGHT_SCALE
            expected = [-(int(g[u, v]) * quad.PRECISION // den) for u, v in quad.PAIRS]
            got = quad.weight_table(np.array([[w, h, parity, c0, c1]]), raw)[0]
            assert np.array_equal(expected, got)
    for side in (26, 54, 98):
        im = seed.pair(side)[0]
        ticks = blocks.mesh(side, 3.0, 24)
        pat = blocks.patterns(side, ticks)
        fine_pat = sum(
            np.roll(im, (-j, -i), axis=(0, 1))[::2, ::2].astype(int) << (3 * j + i)
            for j in range(3)
            for i in range(3)
        )
        assert np.array_equal(
            np.repeat(np.repeat(pat, np.diff(ticks), axis=0), np.diff(ticks), axis=1), fine_pat
        )
        ticks = quad.mesh(side, 16, 2.8)
        codes = quad.tile_codes(side, ticks)
        fine_codes = sum(
            np.roll(im, (-j, -i), axis=(0, 1)).astype(int) << k
            for k, (i, j) in enumerate(transfer.CORNERS)
        )
        rows, cols = np.indices(im.shape)
        expanded = [
            np.repeat(np.repeat(c, np.diff(ticks), axis=0), np.diff(ticks), axis=1) for c in codes
        ]
        assert np.array_equal(np.where((rows + cols) % 2, expanded[1], expanded[0]), fine_codes)


def show(side, low, high):
    print(
        f"L={side}  gap x 1e5 in [{fine.display_endpoint(low, False)}, "
        f"{fine.display_endpoint(high, True)}]",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--all",
        action="store_true",
        help="also rebuild the entire finite bridge and verify the infinite tail",
    )
    mode.add_argument(
        "--bridge", action="store_true", help="rebuild just the finite bridge from 54 to 6690"
    )
    mode.add_argument(
        "--rebuild-6690",
        type=Path,
        metavar="FILE.npz",
        help="solve for fresh voltage witnesses on the stored mesh",
    )
    mode.add_argument(
        "--sides", nargs="+", type=int, help="verify named periods of the fixed family"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--write-bridge", type=Path, help="write the regenerated rational upper bounds to a CSV"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    records = bridge_records()
    with threadpool_limits(limits=1):
        if args.rebuild_6690:
            with np.load(HERE / "threshold_6690.npz") as archive:
                ticks = archive["ticks"]
                modes = int(archive["modes"])
                halo = int(archive["halo"])
            pat = blocks.patterns(6690, ticks)
            energies = []
            fields = {}
            for label, material in zip("AB", (pat, 511 - pat)):
                u, v = blocks.solve_cell(ticks, material, solver(modes), keep=True, halo=halo)
                energies.append(u)
                fields[label] = v
            show(6690, gap(energies[0]), -gap(energies[1]))
            np.savez_compressed(args.rebuild_6690, ticks=ticks, modes=modes, halo=halo, **fields)
            return
        if args.sides:
            for n in args.sides:
                if n in (52, 54):
                    show(n, *small_fixed(n))
                elif n == 6690:
                    show(n, *precise()[2:])
                elif n in records:
                    gap_n = gap(bridge_trial(n, records[n][0]))
                    assert gap_n > TARGET
                    print(n, "gap x 1e5 >=", fine.display_endpoint(gap_n, False))
                else:
                    parser.error("Named periods use the fixed family from 52 through 6690.")
            return
        if not args.bridge:
            audit_elements()
            for n in (52, 54):
                show(n, *small_fixed(n))
            ua, ub, lo, hi = precise()
            show(6690, lo, hi)
            print("6690 exact normalized upper bounds:", ua, ub, flush=True)
            pairs = check_examples()
            print(f"All {len(pairs)} smaller even periods have explicit witnesses. L=2 ruled out.")
        if args.all or args.bridge:
            rebuilt = bridge(records, args.workers)
            if args.write_bridge:
                with args.write_bridge.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(
                        ("side", "trial", "normalized_upper_num", "normalized_upper_den")
                    )
                    writer.writerows(
                        (n, method, u.numerator, u.denominator) for n, method, u in rebuilt
                    )
            n, _, u = max(rebuilt, key=lambda row: row[2])
            print(
                f"All {len(rebuilt)} even periods certified. Weakest bridge bound at {n}: "
                f"{fine.display_endpoint(gap(u), False)} x 1e-5",
                flush=True,
            )
        if args.all:
            with np.load(seed.CERTIFICATE) as archive:
                rounded_verify.verify(archive, False)


if __name__ == "__main__":
    main()
