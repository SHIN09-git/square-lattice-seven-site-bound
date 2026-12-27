"""Two exactly certified local-table directions at the independent spin moments."""
from collections import Counter
from fractions import Fraction as Q
import numpy as np

from two_orders import GEOMETRY, LOSS, Certified, constraints
from audit_orders import zero

# Each dictionary key is the first occurrence in H0..H255, V0..V255.
# Values are spin-product means in units of 1/1800.
BETTER = {7: 1}
WORSE = {24: -10, 81: -1, 82: 1, 84: -1, 88: -1, 112: 1, 137: -1, 138: 1,
         140: -1, 152: -1, 168: 1, 200: 1, 208: 1, 300: 1, 308: -1, 356: 1, 420: -1}
MASS = 14400


def moments(direction, step):
    lookup = {q: ids[0] for pts, ids in GEOMETRY.items() for q in ids}
    assert all(lookup[i] == i and (i % 256).bit_count() in (2, 3) for i in direction)
    out = np.zeros(512, dtype=np.int64)
    for pos in range(512):
        orientation, mask = divmod(pos, 256)
        if mask.bit_count() > 3:
            continue
        # (1-X)/2 is the indicator that the bit is one.
        num = MASS
        sub = mask
        while sub:
            c = direction.get(lookup[256*orientation+sub], 0)
            num += 8*step*c*(-1)**sub.bit_count()
            sub = (sub-1) & mask
        out[pos], rem = divmod(num, 1 << mask.bit_count())
        assert rem == 0
    return out


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    zero()
    counts = Counter(len(pts) for pts in GEOMETRY)
    assert (counts[2], counts[3]) == (12, 46)
    assert sum(LOSS) == 88
    systems = {k: constraints(k) for k in (2, 3)}
    for name, ray in (("better", BETTER), ("worse", WORSE)):
        for step in (1, 2):
            supplied = moments(ray, step)
            result = []
            for indices, mat in systems.values():
                b = supplied[indices]
                result += [Certified(mat, LOSS).optimum(b), -Certified(mat, -LOSS).optimum(b)]
            if name == "better":
                assert result == [0, 10800, step, 10800-Q(98, 45)*step]
            else:
                assert result == [0, 10800-30*step, Q(84, 29)*step, 10800-30*step]
            print(name, step, *result)


if __name__ == "__main__":
    main()
