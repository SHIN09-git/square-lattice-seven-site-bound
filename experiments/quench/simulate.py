"""Finite-temperature, equiatomic Kawasaki quenches on periodic square lattices.

Run: python simulate.py --output data --cache /path/to/scratch --workers 6
One sweep is L**2 random bond proposals, with replacement. Each trajectory owns
its PCG64 generator. Worker scheduling does not change the output.
"""
import argparse
import hashlib
import os
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import product
from pathlib import Path

import numpy as np
from numba import njit


MASTER_SEED = 20261130
TEMP_CODES = (50, 80, 150)  # 100 * T/Tc
SERIES = {"main": ((32, 64, 128), 16), "size-check": ((256, 512), 4)}
TIMES = np.array([0, 0.125, 0.25, 0.5] + [2**k for k in range(15)], dtype=np.float64)
IMAGE_TIMES = (0, 16, 256, 4096, 16384)
BATCH = 131072
HORIZONTAL = ((0, 0), (1, 0), (-1, 0), (0, -1), (0, 1),
              (2, 0), (1, -1), (1, 1))
STENCILS = (HORIZONTAL, tuple((y, x) for x, y in HORIZONTAL))
OBS = ("walls", "down", "t_negative", "t_walls", "box_numerator")


def neighbors(length):
    grid = np.arange(length**2, dtype=np.int32).reshape(length, length)
    return np.stack([np.roll(grid, shift, axis).ravel()
                     for shift, axis in ((-1, 1), (-1, 0), (1, 1), (1, 0))], axis=1)


def initial(length, replica):
    state = np.zeros(length**2, dtype=np.int8)
    state[len(state)//2:] = 1
    np.random.Generator(np.random.PCG64([MASTER_SEED, length, replica, 0])).shuffle(state)
    return state


def acceptance(temperature_code):
    # The Hamiltonian is J per unlike bond, equivalent to Ising coupling J/2.
    beta_j = np.log1p(np.sqrt(2.0)) / (temperature_code / 100)
    return np.exp(-beta_j * np.array([0, 2, 4, 6]))


@njit(cache=True, nogil=True)
def advance(state, adj, n_b, edges, coins, prob):
    wall_change = 0
    for k in range(len(edges)):
        edge = edges[k]
        i = edge >> 1
        j = adj[i, edge & 1]
        a, b = state[i], state[j]
        if a == b:
            continue
        di = n_b[i] if a == 0 else 4 - n_b[i]
        dj = n_b[j] if b == 0 else 4 - n_b[j]
        delta = 10 - 2 * (di + dj)
        if delta > 0 and coins[k] >= prob[delta // 2]:
            continue
        state[i], state[j] = b, a
        for direction in range(4):
            n_b[adj[i, direction]] += b - a
            n_b[adj[j, direction]] += a - b
        wall_change += delta
    return wall_change


def energy(grid):
    return sum(np.count_nonzero(grid != np.roll(grid, -1, axis)) for axis in (0, 1))


def validate_kernel():
    """Replay identical proposals against a reference that resums the whole energy."""
    rng = np.random.default_rng(1729)
    for length, code in ((4, 50), (8, 80), (8, 150)):
        adj = neighbors(length)
        state = initial(length, 11)
        ref = state.copy()
        n_b = state[adj].sum(axis=1).astype(np.int8)
        start_energy = energy(ref.reshape(length, length))
        ref_energy = start_energy
        cumulative = 0
        prob = acceptance(code)
        for _ in range(48):
            edges = rng.integers(0, 2*len(state), 64, dtype=np.int32)
            coins = rng.random(len(edges))
            cumulative += advance(state, adj, n_b, edges, coins, prob)
            for edge, coin in zip(edges, coins):
                i, j = edge // 2, adj[edge // 2, edge % 2]
                ref[i], ref[j] = ref[j], ref[i]
                candidate = energy(ref.reshape(length, length))
                delta = candidate - ref_energy
                if delta > 0 and coin >= prob[delta // 2]:
                    ref[i], ref[j] = ref[j], ref[i]
                else:
                    ref_energy = candidate
            np.testing.assert_array_equal(state, ref)
            np.testing.assert_array_equal(n_b, state[adj].sum(axis=1))
            assert start_energy + cumulative == ref_energy
    print("Identical-stream kernel check: 9,216 proposals match whole-energy recomputation.", flush=True)


def measure(state, length):
    grid = state.reshape(length, length)
    hist = []
    for stencil in STENCILS:
        word = np.zeros_like(grid, dtype=np.uint16)
        for bit, (dx, dy) in enumerate(stencil):
            value = np.roll(grid, (-dy, -dx), (0, 1)).astype(np.uint16)
            word |= value << bit
        hist.append(np.bincount(word.ravel(), minlength=256))

    n_b = sum(np.roll(grid, shift, axis) for shift, axis in ((-1, 1), (-1, 0), (1, 1), (1, 0)))
    degree = np.where(grid == 0, n_b, 4 - n_b)
    t_bit = n_b % 2  # four-neighbor product is -1 iff this bit is 1
    down = 0
    for axis in (0, 1):
        other = np.roll(grid, -1, axis)
        down += np.count_nonzero((grid != other) & (degree + np.roll(degree, -1, axis) >= 6))

    # All translated 8x8 boxes, wrapping around both axes.
    extended = np.pad(grid, ((0, 7), (0, 7)), mode="wrap")
    prefix = np.pad(extended.cumsum(axis=0, dtype=np.int32).cumsum(axis=1, dtype=np.int32),
                    ((1, 0), (1, 0)))
    count = prefix[8:, 8:] - prefix[:-8, 8:] - prefix[8:, :-8] + prefix[:-8, :-8]
    box_numerator = np.sum((2*count - 64).astype(np.int64)**2)
    count_type = np.uint16 if len(state) <= np.iinfo(np.uint16).max else np.uint32
    return (np.asarray(hist, dtype=count_type),
            np.array([energy(grid), down, t_bit.sum(), energy(t_bit), box_numerator], dtype=np.int64),
            n_b.ravel())


def trajectory(length, code, replica, cache):
    path = cache / f"L{length}_T{code}_r{replica:02d}.npz"
    if not path.exists():
        state = initial(length, replica)
        rng = np.random.Generator(np.random.PCG64([MASTER_SEED, length, replica, code, 1]))
        n = len(state)
        adj = neighbors(length)
        n_b = state[adj].sum(axis=1).astype(np.int8)
        walls = energy(state.reshape(length, length))
        prob = acceptance(code)
        hist, observables, images = [], [], []
        previous = 0
        for instant in TIMES:
            step = int(instant*n)
            for start in range(previous, step, BATCH):
                size = min(BATCH, step - start)
                edges = rng.integers(0, 2*n, size, dtype=np.int32)
                coins = rng.random(size)
                walls += advance(state, adj, n_b, edges, coins, prob)
            previous = step
            h, obs, n_b_direct = measure(state, length)
            np.testing.assert_array_equal(h.sum(axis=1), [n, n])
            np.testing.assert_array_equal(n_b, n_b_direct)
            assert int(state.sum()) == n//2 and walls == obs[0]
            hist.append(h)
            observables.append(obs)
            if length == 128 and replica == 0 and instant in IMAGE_TIMES:
                images.append(state.reshape(length, length).copy())
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, hist=hist, obs=observables, images=np.asarray(images, dtype=np.uint8))
        os.replace(temp, path)
    with np.load(path, allow_pickle=False) as saved:
        return saved["hist"], saved["obs"], saved["images"]


def run(output, cache, workers, series):
    validate_kernel()
    sizes, replicas = SERIES[series]
    plan = list(product(sizes, TEMP_CODES, range(replicas)))
    run_id = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]
    cache = cache / run_id
    cache.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    # Submit expensive sizes first. Array order in the archive is fixed by plan.
    results = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(trajectory, *key, cache): key for key in reversed(plan)}
        for count, job in enumerate(as_completed(jobs), start=1):
            results[jobs[job]] = job.result()
            if count == 1 or count % 12 == 0 or count == len(plan):
                elapsed = time.perf_counter() - started
                print(f"{count}/{len(plan)} trajectories complete ({elapsed:.1f} s).", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    archive = dict(plan=np.asarray(plan, dtype=np.int32), times=TIMES, obs_names=np.array(OBS),
                   hist=np.stack([results[k][0] for k in plan]),
                   obs=np.stack([results[k][1] for k in plan]), master_seed=MASTER_SEED)
    filename = "trajectories.npz" if series == "main" else "size-check.npz"
    np.savez_compressed(output/filename, **archive)
    if series == "main":
        np.savez_compressed(output/"snapshots.npz", times=IMAGE_TIMES, temp_codes=TEMP_CODES, replica=0,
                            grids=np.stack([results[128, code, 0][2] for code in TEMP_CODES]))
    print(f"Saved {len(plan)*len(TIMES)} snapshots of measurements in {output}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--series", choices=SERIES, default="main")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.cache is None:
        with tempfile.TemporaryDirectory(prefix="kawasaki-quench-") as directory:
            run(args.output, Path(directory), args.workers, args.series)
    else:
        run(args.output, args.cache, args.workers, args.series)
