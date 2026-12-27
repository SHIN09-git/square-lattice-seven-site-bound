"""A finite two-torus check for the three-temperature lower-bound family."""
from itertools import product
from math import prod
import numpy as np
from temperature import COLOR, LABELS, ORIENT, value
from tori import bins, deck, all_pairs


def pair(H, R, a, heights):
    assert len(heights) == 3 and min(heights) >= 0 and R >= 3
    assert 8*(4*a+2*R) <= H and 4*sum(heights)+6*R <= H
    L = 2*H
    F = np.zeros((L, L), dtype=np.int8)
    W = np.zeros_like(F)
    for alpha, beta in product(range(2), repeat=2):
        x, y = alpha*H, beta*H
        F[y:y+H, x:x+H] = (-1)**alpha
        for i, other in enumerate(product((-1, 1), repeat=3)):
            z = [(-1)**alpha, (-1)**beta, *other]
            start = x+R+i*(4*a+2*R)
            row = y+R
            for k, height in enumerate(heights):
                signs = [*z, ORIENT[k]*prod(z)]
                for u, v in product(range(4), repeat=2):
                    view = (slice(row+v, row+4*height, 4), slice(start+u, start+4*a, 4))
                    F[view] = 0
                    target = W if LABELS[k][COLOR[v][u]] == 5 else F
                    target[view] = value(k, signs, u, v)
                row += 4*height+2*R
    assert (W[:, :H] == -W[:, H:]).all() and (W[:H] == -W[H:]).all()
    assert not np.any(F[:H, :H]-F[:H, H:]-F[H:, :H]+F[H:, H:])
    assert F.sum() == W.sum() == 0 and (abs(F)+abs(W) == 1).all()
    return F+W, F-W


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O.")
    a, b = pair(113, 3, 2, (7, 9, 6))
    assert all_pairs(a) == all_pairs(b)
    ma, mb = deck(a, 5), deck(b, 5)
    assert np.array_equal(ma, mb)
    print("L", len(a), "shifts", a.size, "masks", len(ma))
    print("Histograms:", bins(a).tolist(), bins(b).tolist())
    from finite_design import CASES, difference
    assert (bins(a)-bins(b)).tolist() == difference(2, (7, 9, 6))
    for L, width, heights in CASES[:3]:
        a, b = pair(L//2, 3, width, heights)
        assert (bins(a)-bins(b)).tolist() == difference(width, heights)
        assert np.array_equal(deck(a, 5), deck(b, 5))
        print("Direct count and masks verified:", L)
