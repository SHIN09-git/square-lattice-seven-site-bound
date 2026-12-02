"""Variational bounds on the actual pixel geometries in one_third.py."""

from fractions import Fraction as F
from functools import cache, lru_cache
from itertools import product
from math import lcm
from pathlib import Path

import numpy as np

from one_third import sample_pair
from verify import pair_counts, window_counts

# r is the square radius around a pixel junction, s = r**BETA.
BETA = F(311917, 1000000)
CERTIFICATE = Path(__file__).with_name("finite_trials.npz")
EXTENSION_SCALE = 2**25
TRACE_FACTOR = 2**21


def mulpoly(a, b):
    result = [F(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return result


def derivative(a):
    return [i * v for i, v in enumerate(a) if i]


def integral(a, b, power=0):
    total = F(0)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y:
                    total += F(x * y, i + j + power + 1)
    return total


def angular_basis(p):
    result = []
    for i in range(p + 1):
        poly = [F(1)]
        for j in range(p + 1):
            if j != i:
                poly = mulpoly(poly, [F(-j, i - j), F(p, i - j)])
        result.append(poly)
    return result


def radial_basis(h):
    from math import comb

    result = [[F(0), F(1)]]
    for k in range(h - 1):
        legendre = [F((-1) ** (k - j) * comb(k, j) * comb(k + j, j)) for j in range(k + 1)]
        result.append(mulpoly([0, 1, -1], legendre))
    return result


def gram(left, right, power):
    return np.array([[integral(a, b, power) for b in right] for a in left], dtype=object)


@cache
def sector_kernel(p, h):
    ang, rad = angular_basis(p), radial_basis(h)
    da, dr = list(map(derivative, ang)), list(map(derivative, rad))
    cross = np.kron(gram(dr, rad, 0), gram(ang, da, 1))
    matrix = (
        BETA * np.kron(gram(dr, dr, 1), gram(ang, ang, 0))
        - cross
        - cross.T
        + np.kron(gram(rad, rad, -1), gram(da, da, 0) + gram(da, da, 2)) / BETA
    )
    denominator = lcm(*(x.denominator for x in matrix.ravel()))
    numerators = np.array([int(x * denominator) for x in matrix.ravel()], dtype=object)
    return numerators.reshape(matrix.shape), denominator


def sector_ids(p, h):
    m = 8 * p
    for j, bit in enumerate((0, 1, 1, 3, 3, 2, 2, 0)):
        boundary = (p * j + np.arange(p + 1)) % m
        if j % 2 == 0:
            boundary = boundary[::-1]
        yield (m * np.arange(h)[:, None] + boundary).ravel(), bit


@cache
def local_trial(p, h, code):
    """Eliminate the center and radial bubble coefficients for a given boundary trace."""
    from scipy.linalg import solve

    numerator, den = sector_kernel(p, h)
    sector = np.asarray(numerator, dtype=float) / float(4 * den)
    m = 8 * p
    matrix = np.zeros((h * m, h * m))
    for indices, bit in sector_ids(p, h):
        matrix[np.ix_(indices, indices)] += (1 + 15 * ((code >> bit) & 1)) * sector
    edge = matrix[:m, :m]
    coupling = np.vstack((-edge.sum(axis=0), matrix[m:, :m]))
    internal = np.empty((1 + (h - 1) * m,) * 2)
    internal[0, 0] = edge.sum()
    internal[0, 1:] = internal[1:, 0] = -matrix[m:, :m].sum(axis=1)
    internal[1:, 1:] = matrix[m:, m:]
    # Use boundary differences v[1:] - v[0] so a constant never costs energy.
    extension = solve(internal, -coupling[:, 1:], assume_a="pos")
    reduced = edge[1:, 1:] + coupling[:, 1:].T @ extension
    reduced = (reduced + reduced.T) / 2
    stiffness = np.empty_like(edge)
    stiffness[1:, 1:] = reduced
    stiffness[0, 1:] = stiffness[1:, 0] = -reduced.sum(axis=0)
    stiffness[0, 0] = reduced.sum()
    return stiffness, extension


def boundary_layout(p):
    """Walk from the lower-left corner around a square joining four pixel centers."""
    d = 2 * p
    xy = [(i, 0) for i in range(d)] + [(d, i) for i in range(d)]
    xy += [(d - i, d) for i in range(d)] + [(0, d - i) for i in range(d)]
    x, y = np.array(xy).T
    label = x % d + np.where(y % d == 0, 0, d - 1 + y % d)
    return x, y, x // d, y // d, label


def tile_geometry(image, p):
    n = len(image)
    x, _, ox, oy, label = boundary_layout(p)
    row, col = np.indices((n, n))
    nodes = (((row[..., None] + oy) % n) * n + (col[..., None] + ox) % n) * (4 * p - 1) + label
    east = np.roll(image, -1, axis=1)
    codes = image + 2 * east + 4 * np.roll(image, -1, axis=0) + 8 * np.roll(east, -1, axis=0)
    return nodes.reshape(n * n, 8 * p), codes.ravel(), x


@lru_cache(maxsize=1)
def fft_inverse(n, p, h):
    """Invert the translation-invariant, all-one reference material in Fourier space."""
    from scipy.fft import fftfreq, rfftfreq

    _, _, ox, oy, label = boundary_layout(p)
    dim = 4 * p - 1
    reference = 4 * local_trial(p, h, 0)[0]
    symbol = np.zeros((n, n // 2 + 1, dim, dim), dtype=complex)
    fx, fy = rfftfreq(n)[None, :], fftfreq(n)[:, None]
    xdiff, ydiff = ox[None, :] - ox[:, None], oy[None, :] - oy[:, None]
    for dy, dx in product((-1, 0, 1), repeat=2):
        ii, jj = np.where((xdiff == dx) & (ydiff == dy))
        block = np.zeros((dim, dim))
        np.add.at(block, (label[ii], label[jj]), reference[ii, jj])
        phase = np.exp(2j * np.pi * (dx * fx + dy * fy))
        symbol += phase[:, :, None, None] * block
    symbol[0, 0] += 1 / dim
    return np.linalg.inv(symbol)


def solve_image(image, p, h, tol=2e-10):
    from scipy.fft import irfft2, rfft2
    from scipy.sparse.linalg import LinearOperator, cg

    n, dim = len(image), 4 * p - 1
    nodes, codes, bx = tile_geometry(image, p)
    node_ids = nodes.ravel()
    count = n * n * dim
    groups = [(np.flatnonzero(codes == c), local_trial(p, h, int(c))[0]) for c in np.unique(codes)]

    def local_force(values):
        out = np.empty(nodes.shape)
        for where, block in groups:
            out[where] = values[where] @ block
        return out

    def scatter(values):
        return np.bincount(node_ids, weights=values.ravel(), minlength=count)

    def action(v):
        return scatter(local_force(v[nodes])) + np.mean(v)

    inverse = fft_inverse(n, p, h)

    def precondition(v):
        freq = rfft2(v.reshape(n, n, dim), axes=(0, 1))
        sol = np.einsum("...ij,...j->...i", inverse, freq)
        return irfft2(sol, s=(n, n), axes=(0, 1)).ravel()

    affine = np.broadcast_to(bx / (2 * p), nodes.shape)
    rhs = -scatter(local_force(affine))
    rhs -= rhs.mean()
    op = LinearOperator((count, count), matvec=action, dtype=float)
    pre = LinearOperator((count, count), matvec=precondition, dtype=float)
    solution, status = cg(op, rhs, M=pre, rtol=tol, atol=0, maxiter=180)
    if status:
        raise ArithmeticError(f"CG status {status}")
    values = solution[nodes] + affine
    values -= values[:, 0, None]
    energy = np.sum(values * local_force(values)) / n**2
    return energy, solution


def quantize(values, scale):
    rounded = np.rint(values * scale)
    if not np.isfinite(rounded).all() or np.abs(rounded).max() > 2**31 - 1:
        raise ValueError("Trial parameters do not fit into a signed 32-bit array.")
    return rounded.astype(np.int32)


def encode_trace(values):
    # Lag two puts checkerboard corners of the same type next to each other.
    packed = values.astype(np.int64)
    packed[:, 2:] = packed[:, 2:] - packed[:, :-2]
    packed[2:] = packed[2:] - packed[:-2]
    if np.abs(packed).max() > 2**31 - 1:
        raise OverflowError("Encoded trace exceeds int32.")
    return packed.astype(np.int32)


def decode_trace(packed):
    if packed.dtype != np.int32:
        raise ValueError("A trace must consist of signed 32-bit integers.")
    values = packed.astype(np.int64)
    for parity in (0, 1):
        values[parity::2] = np.cumsum(values[parity::2], axis=0)
    for parity in (0, 1):
        values[:, parity::2] = np.cumsum(values[:, parity::2], axis=1)
    if np.abs(values).max() > 2**31 - 1:
        raise ValueError("Decoded nodal values exceed the witness range.")
    return values


def exact_local_matrices(p, h, extensions):
    """Integer numerators of feasible local energy forms, with one common denominator."""
    kernel, denominator = sector_kernel(p, h)
    m, q = 8 * p, EXTENSION_SCALE
    outer = np.vstack((np.zeros((1, m - 1), dtype=np.int64), q * np.eye(m - 1, dtype=np.int64)))
    matrices = []
    for code in range(16):
        ext = extensions[code]
        if ext.shape != (1 + (h - 1) * m, m - 1) or ext.dtype != np.int32:
            raise ValueError("Invalid local extension dimensions or dtype.")
        # Trace differences have the first boundary value subtracted. ext[0] gives c.
        maps = np.vstack((outer - ext[0], ext[1:])).astype(object)
        matrix = np.zeros((m - 1, m - 1), dtype=object)
        for indices, bit in sector_ids(p, h):
            transform = maps[indices]
            matrix += (1 + 15 * ((code >> bit) & 1)) * (transform.T @ (kernel @ transform))
        matrices.append(matrix)
    return matrices, 4 * denominator * q**2


def integer_gram(vectors):
    """Accumulate sums of outer products exactly, using bounded int64 chunks."""
    cols = vectors.shape[1]
    total = np.zeros((cols, cols), dtype=object)
    if not vectors.size:
        return total
    largest = int(np.abs(vectors).max())
    chunk = (2**63 - 1) // max(1, largest**2)
    if chunk == 0:
        v = vectors.astype(object)
        return v.T @ v
    for start in range(0, len(vectors), chunk):
        part = vectors[start : start + chunk]
        total += (part.T @ part).astype(object)
    return total


def exact_energy(image, p, packed, matrices, denominator):
    n, dim = len(image), 4 * p - 1
    if packed.shape != (n, n, dim):
        raise ValueError("Trace size differs from the specified sample.")
    trace = decode_trace(packed).ravel()
    nodes, codes, bx = tile_geometry(image, p)
    # The affine field increases by one over a pixel width, also across the torus seam.
    local = trace[nodes] + TRACE_FACTOR * bx
    differences = local[:, 1:] - local[:, 0, None]
    numerator = 0
    for code, matrix in enumerate(matrices):
        covariance = integer_gram(differences[codes == code])
        numerator += sum((matrix * covariance).ravel())
    return F(int(numerator), denominator * (2 * p * TRACE_FACTOR) ** 2 * n**2)


def build_witness(p, h, sides, dest):
    payload = {"orders": np.array([p, h]), "sides": np.array(sides)}
    payload["extensions"] = np.stack(
        [quantize(local_trial(p, h, code)[1], EXTENSION_SCALE) for code in range(16)]
    )
    for n in sides:
        for name, image in zip(("A", "B"), sample_pair(n)):
            _, solution = solve_image(image, p, h)
            trace = quantize(solution.reshape(n, n, -1), 2 * p * TRACE_FACTOR)
            packed = encode_trace(trace)
            assert np.array_equal(decode_trace(packed), trace)
            payload[f"{name}{n}"] = packed
    np.savez_compressed(dest, **payload)


def display_endpoint(value, round_up):
    """Round outward to six decimal places in units of 10**-5."""
    scaled = value * 10**11
    integer = (
        -((-scaled.numerator) // scaled.denominator)
        if round_up
        else scaled.numerator // scaled.denominator
    )
    whole, part = divmod(abs(integer), 10**6)
    return f"{'-' if integer < 0 else ''}{whole}.{part:06d}"


def verify_witness(path, sides=None):
    for tiny_side in (2, 4, 6, 8):
        tiny, complement = sample_pair(tiny_side)
        assert np.array_equal(tiny, np.indices(tiny.shape).sum(axis=0) % 2)
        assert np.array_equal(complement, np.roll(tiny, 1, axis=1))
    with np.load(path, allow_pickle=False) as data:
        stored = list(map(int, data["sides"]))
        if sides is None:
            sides = stored
        if not set(sides).issubset(stored):
            raise ValueError(f"The certificate contains these sides: {stored}")
        p, h = map(int, data["orders"])
        matrices, denominator = exact_local_matrices(p, h, data["extensions"])
        for n in sides:
            images = sample_pair(n)
            a, b = images
            assert np.array_equal(a, a.T[:, (-np.arange(n)) % n]) and 2 * int(a.sum()) == n * n
            assert np.array_equal(b, 1 - a) and pair_counts(a) == pair_counts(b)
            window = (n + 2) // 3
            assert window_counts(a, window) == window_counts(b, window)
            if n == 12:
                assert window_counts(a, 5) == window_counts(b, 5)
            ua, ub = (
                exact_energy(image, p, data[f"{name}{n}"], matrices, denominator)
                for name, image in zip(("A", "B"), images)
            )
            assert ua > 0 and ub > 0 and ua * ub >= 1
            lower, upper = (1 / ua - ua) / 4, (ub - 1 / ub) / 4
            ka, kb = (float(ua / ub) ** 0.5) / 4, (float(ub / ua) ** 0.5) / 4
            target = F(1, 25000)
            if lower > target:
                status = "B-A > 1/25000"
            elif upper < -target:
                status = "A-B > 1/25000"
            elif -target < lower and upper < target:
                status = "|B-A| < 1/25000"
            else:
                status = "threshold undecided"
            print(f"L={n}  kA~{ka:.12f}  kB~{kb:.12f}  gap~{kb - ka:.12g}", flush=True)
            print(f"  exact U_A={ua}\n  exact U_B={ub}", flush=True)
            print(
                f"  certified gap x 1e5: [{display_endpoint(lower, False)}, "
                f"{display_endpoint(upper, True)}]  {status}",
                flush=True,
            )


def main():
    import argparse
    from time import perf_counter

    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rebuild", type=Path, metavar="FILE.npz", help="solve and verify a fresh witness"
    )
    mode.add_argument(
        "--estimate", action="store_true", help="run the exploratory floating-point solver"
    )
    mode.add_argument(
        "--verify",
        type=Path,
        default=CERTIFICATE,
        metavar="FILE.npz",
        help="verify stored rational trials; only NumPy is required",
    )
    parser.add_argument("--sides", nargs="+", type=int, help="sample sides to generate or verify")
    parser.add_argument("--orders", nargs=2, type=int, default=(7, 14))
    args = parser.parse_args()
    if not (args.rebuild or args.estimate):
        verify_witness(args.verify, args.sides)
        return
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        sides = args.sides or [96, 98, 112, 128, 10, 12]
        if args.rebuild:
            build_witness(*args.orders, sides, args.rebuild)
            verify_witness(args.rebuild)
            return
        for n in sides:
            energies = []
            for image in sample_pair(n):
                t = perf_counter()
                energy, _ = solve_image(image, *args.orders)
                energies.append(energy)
                print(
                    n,
                    args.orders,
                    format(energy, ".12f"),
                    f"{perf_counter() - t:.1f}s",
                    flush=True,
                )
            ua, ub = energies
            print(
                "gap bracket",
                (1 / ua - ua) / 4,
                (ub - 1 / ub) / 4,
                "estimate",
                ((ub / ua) ** 0.5 - (ua / ub) ** 0.5) / 4,
                flush=True,
            )


if __name__ == "__main__":
    main()
