"""Binary samples and an exact upper-energy certificate for the one-third window.

Run with NumPy to verify the stored witness. To produce another witness, run
python one_third.py --rebuild trial.npz (also requires SciPy).
"""

import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np

from verify import pair_counts, window_counts


HERE = Path(__file__).resolve().parent
CERTIFICATE = HERE / "one_third_trial.npz"
MESH_DENOMINATOR = 1024
POTENTIAL_DENOMINATOR = 2**23


def signed_distance(values, center, period):
    return (values - center + period // 2) % period - period // 2


def patches(x, y, period, px, py):
    """Coordinates use a common integer unit. Return membership and high-phase halves."""
    for turn in range(4):
        u = signed_distance(x, px, period)
        v = signed_distance(y, py, period)
        for _ in range(turn):
            u, v = v, -u
        inside = (16 * abs(u) < period) & (16 * abs(v) < period)
        yield inside, (u > 0)
        px, py = -py, px


def doubled_center(side):
    if side < 2 or side % 2:
        raise ValueError("The periodic checkerboard needs a positive even side.")
    return 2 * (7 * side // 32) + 1, 2 * ((side + 2) // 4)


def phase_pair_at(side, x, y):
    """Return the phases at one site using Python integers, even for extremely large cells."""
    px, py = doubled_center(side)
    for inside, high in patches(2*x, 2*y, 2*side, px, py):
        if inside:
            return int(high), 1 - int(high)
    value = (x + y) % 2
    return value, 1 - value


def sample_pair(side):
    """Pixel centers are (x, y). Window matching below side 96 needs a separate check."""
    px, py = doubled_center(side)
    y, x = np.indices((side, side), dtype=np.int64)
    image = ((x + y) % 2).astype(np.uint8)
    for inside, high in patches(2 * x, 2 * y, 2 * side, px, py):
        image[inside] = np.broadcast_to(high, image.shape)[inside]
    return image, 1 - image


def mesh_ticks():
    # A 1/32 grid with dyadic refinement around every interface in both coordinates.
    ticks = set(range(0, MESH_DENOMINATOR + 1, 32))
    interface_units = (5, 6, 7, 8, 9, 10, 22, 23, 24, 25, 26, 27)
    for unit, offset, direction in product(interface_units, (1, 2, 4, 8, 16), (-1, 1)):
        ticks.add(32 * unit + direction * offset)
    return np.array(sorted(ticks), dtype=np.int64)


def macro_material(ticks):
    """Four times normalized conductivity; every interface is a mesh edge."""
    twice_mid = ticks[1:] + ticks[:-1]
    x, y = twice_mid[None, :], twice_mid[:, None]
    period = 2 * MESH_DENOMINATOR
    levels = np.full((len(twice_mid), len(twice_mid)), 4, dtype=np.int64)
    for inside, high in patches(x, y, period, 7 * period // 32, 8 * period // 32):
        levels[inside] = np.broadcast_to(np.where(high, 16, 1), levels.shape)[inside]
    return levels


def element_nodes(n):
    row, column = np.indices((n, n)) * 2
    side = 2 * n
    return np.stack([
        ((row + j) % side) * side + (column + i) % side
        for j, i in product(range(3), repeat=2)
    ], axis=-1)


def exact_trial_integrals(potential):
    """Integrate energy and the elementwise squared Hessian using integer quadrature."""
    ticks = mesh_ticks()
    width = np.diff(ticks)
    n = len(width)
    if potential.shape != (2*n, 2*n) or potential.dtype != np.int32:
        raise ValueError("The witness must contain this grid's signed 32-bit nodal values.")
    p = POTENTIAL_DENOMINATOR
    levels = macro_material(ticks)
    nodes = element_nodes(n)
    values = potential.ravel()[nodes].astype(np.int64).reshape(n, n, 3, 3)
    # Subtracting an elementwise constant leaves both derivatives unchanged.
    values = values - values[:, :, 0:1, 0:1]
    values += (p // (2*MESH_DENOMINATOR)) * width[None, :, None, None] * np.arange(3)
    common = int(max(width))
    assert np.all(common % width == 0)
    weight_x = (levels * width[:, None] * (common // width[None, :])).astype(object)
    weight_y = (levels * width[None, :] * (common // width[:, None])).astype(object)
    hxx_weight = (width[:, None] * (common // width[None, :])**3).astype(object)
    hyy_weight = hxx_weight.T
    hxy_weight = (128 * common * (common // width[:, None]) * (common // width[None, :])).astype(object)
    quadrature = (7, 32, 12, 32, 7)
    # At j/4, basis[j] is 8 times the Lagrange basis, deriv[j] its unscaled derivative.
    basis = np.array([[8-6*j+j*j, 8*j-2*j*j, j*j-2*j] for j in range(5)])
    deriv = np.array([[j-3, 4-2*j, j-1] for j in range(5)])
    deriv2 = np.array([4, -8, 4])
    energy_sum = hessian_sum = 0

    def field(y_basis, x_basis):
        # int32 inputs imply |intermediate| < 2**42. Square using Python integers.
        return np.einsum("...ij,i,j->...", values, y_basis, x_basis).astype(object)

    for y, x in product(range(5), repeat=2):
        dx, dy = field(basis[y], deriv[x]), field(deriv[y], basis[x])
        xx, yy, xy = field(basis[y], deriv2), field(deriv2, basis[x]), field(deriv[y], deriv[x])
        energy = weight_x * dx**2 + weight_y * dy**2
        hessian = hxx_weight * xx**2 + hyy_weight * yy**2 + hxy_weight * xy**2
        weight = quadrature[x] * quadrature[y]
        energy_sum += weight * sum(energy.ravel())
        hessian_sum += weight * sum(hessian.ravel())
    energy = Fraction(int(energy_sum), 4 * 8**2 * 90**2 * common * p**2)
    hessian = Fraction(int(hessian_sum) * MESH_DENOMINATOR**2, 8**2 * 90**2 * common**3 * p**2)
    return energy, hessian


def generate_trial():
    """Only candidate generation uses a floating-point linear solver."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    ticks = mesh_ticks()
    width = np.diff(ticks) / MESH_DENOMINATOR
    n = len(width)
    b = macro_material(ticks) / 4
    stiffness = np.array([[7, -8, 1], [-8, 16, -8], [1, -8, 7]])
    mass = np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]])
    x_kernel = np.kron(mass, stiffness)
    y_kernel = np.kron(stiffness, mass)
    x_weight = b * width[:, None] / (90 * width[None, :])
    y_weight = b * width[None, :] / (90 * width[:, None])
    local = x_weight[:, :, None, None] * x_kernel + y_weight[:, :, None, None] * y_kernel
    nodes = element_nodes(n)
    rows = np.broadcast_to(nodes[:, :, :, None], local.shape)
    cols = np.broadcast_to(nodes[:, :, None, :], local.shape)
    count = (2*n)**2
    matrix = coo_matrix((local.ravel(), (rows.ravel(), cols.ravel())), shape=(count, count)).tocsr()
    affine = width[None, :, None] * np.tile([0.0, 0.5, 1.0], 3)
    rhs = np.zeros(count)
    np.add.at(rhs, nodes.ravel(), -np.einsum("yxij,yxj->yxi", local, affine).ravel())
    solution = np.zeros(count)
    solution[1:] = spsolve(matrix[1:, 1:], rhs[1:])
    return np.rint(solution.reshape(2*n, 2*n) * POTENTIAL_DENOMINATOR).astype(np.int32)


def check_samples():
    large = 2**52
    assert phase_pair_at(large, 7*large//32, large//4) == (0, 1)
    assert phase_pair_at(large, 7*large//32 + 1, large//4) == (1, 0)
    for side in (96, 98, 112, 128):
        a, b = sample_pair(side)
        for x, y in product(range(-1, side, 7), range(-1, side, 5)):
            assert phase_pair_at(side, x, y) == (a[y, x], b[y, x])
        rotation = (-np.arange(side)) % side
        assert np.array_equal(a, a.T[:, rotation])
        assert 2 * int(a.sum()) == side**2
        window = (side + 2) // 3
        a_windows = window_counts(a, window)
        assert a_windows == window_counts(b, window)
        assert pair_counts(a) == pair_counts(b)
        print(f"L={side}, s={window}: {len(a_windows)} oriented patterns; "
              f"all {side**2} windows and all {side**2} pair offsets matched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", type=Path, metavar="FILE.npz",
                        help="solve for a fresh quantized trial and save it to FILE.npz")
    args = parser.parse_args()
    if args.rebuild:
        potential = generate_trial()
    else:
        with np.load(CERTIFICATE, allow_pickle=False) as data:
            potential = data["potential"]
    upper, hessian = exact_trial_integrals(potential)
    assert hessian < 28**2
    blocks = 2**25
    min_periods = 2**26
    interior = (1 + Fraction(256, min_periods)) * upper
    assert interior < 1
    correction = Fraction(56, blocks)
    finite_upper = interior + 2 * correction + correction**2
    assert finite_upper < Fraction(12499, 12500)
    if args.rebuild:
        np.savez_compressed(args.rebuild, potential=potential)
    gap = (1 / upper - upper) / 4
    assert gap > Fraction(1, 25000)
    print(f"Grid {potential.shape}; exact normalized trial energy U = {upper} = {float(upper):.12f}")
    print(f"Exact elementwise squared Hessian = {hessian} < 28^2")
    print(f"Liminf of physical conductivity gap >= {gap} = {float(gap):.12g}")
    print(f"For every even L >= {2*blocks*min_periods}, normalized A conductivity <= "
          f"{finite_upper} < 12499/12500; physical gap > 1/25000")
    check_samples()


if __name__ == "__main__":
    main()
