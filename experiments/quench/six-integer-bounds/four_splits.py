"""Four small split certificates (NumPy only). Run from the installed folder."""
from fractions import Fraction
from math import ceil, floor
from pathlib import Path
import argparse

import numpy as np

# Row index in trajectories.npz; time index; orientation; allowed nonzero q;
# twice a feasible real x; lower and negative-upper constraints for x[0].
CASES = [
    (23, 4, 0, 1, [-1, -1, -1, -1, -1, 1, -1, 1, -1],
     (2, 2, [14, 62, 81, 97]), (2, 3, [118, 158, 158, 161, 193, 233])),
    (36, 5, 1, 1, [-1, 1, 0, -1, 1, 0, -1, -1, 0],
     (2, 2, [14, 22, 97, 121]), (3, 3, [18, 67, 158, 158, 158, 161, 224, 241])),
    (38, 7, 0, 1, [1, -1, 1, 1, -1, -1, 1, -1, 1],
     (2, 3, [2, 7, 67, 124, 124, 185]), (2, 2, [131, 158, 236, 241])),
    (120, 10, 1, -1, [-1, 1, -1, 1, 1, 1, 1, 3, 2],
     (2, -3, [86, 139, 184, 190, 197, 225]), (2, -3, [10, 30, 46, 113, 113, 197])),
]


def check(quench):
    assert __debug__
    archive = np.load(quench / "data/trajectories.npz", allow_pickle=False)
    words = range(256)
    parity = np.array([(-1)**w.bit_count() for w in words])
    z = np.array([[int((v & w) == v) for w in words] for v in words], dtype=np.int64)
    inv = z * parity[:, None] * parity[None, :]
    assert np.array_equal(z @ inv, np.eye(256))
    d = inv[:, [w for w in words if w.bit_count() > 6]]
    c = np.array([-1]*8 + [2], dtype=np.int64)
    y = []
    for w in words:
        b = [(w >> i) & 1 for i in range(8)]
        outside = sum(a != b[0] for a in b[2:5]) + sum(a != b[1] for a in b[5:8])
        y.append(int(b[0] != b[1] and outside > 3))
    assert np.array_equal(np.array(y) @ d, 10*c)
    assert np.array_equal(d + d[::-1], np.outer(parity, c))
    # h is a convenient integer origin; certificates constrain every table h+Dx.
    for i, j, o, q, double, left, right in CASES:
        pair = archive["hist"][i, j].astype(np.int64)
        h = pair[o]
        for k, row in enumerate(pair):
            u = row + row[::-1]
            assert u[parity == 1].min() == int(k == o and q == -1)
            assert u[parity == -1].min() == int(k == o and q == 1)
        assert int(c @ double) == 2*q and np.min(2*h + d @ double) >= 0
        bounds = []
        for sign, (a, b, rows) in zip([1, -1], [left, right]):
            # Sum of h'[rows] plus b q equals h[rows].sum() + sign*a*x_0.
            assert (d[rows].sum(axis=0)+b*c).tolist() == [sign*a]+[0]*8
            bounds.append(sign * Fraction(b*q-int(h[rows].sum()), a))
        assert bounds[0] <= bounds[1] and ceil(bounds[0]) > floor(bounds[1])
        print(tuple(map(int, archive["plan"][i])), int(archive["times"][j]), "sweeps:",
              int((pair @ y).sum()), "only; alternate q forces x_0 in",
              "["+str(bounds[0])+", "+str(bounds[1])+"]")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--quench", type=Path, default=Path(__file__).resolve().parents[1])
    check(parser.parse_args().quench)
