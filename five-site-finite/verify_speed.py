"""Check the time-cut identity and signed boundary coefficient, no optimizer."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "five-site-transport"))
from verify_cycles import CYCLES, ST, pix, rows, check

if not __debug__:
    raise RuntimeError("assertions must be enabled")


def gap(L, R, A):
    a, rho, d = 8*A, 4*((R+3)//4), 4*(L//48)
    assert L % 2 == 0 and R >= 3 and A > 0
    assert 34*(a+2*R) <= L//2 and d > 7*rho
    return (3264*A-1224)*(d-7*rho)


def effect(A):
    a = 8*A
    total = 0
    for r, j, o in product(range(-2, a+2), range(4), range(2)):
        shape = [(r+(v-u if o else u-v), j+(u if o else v)) for u, v in ST]

        def down(z):
            bits = [pix(z, x, y) if 0 <= x < a else y % 2 for x, y in shape]
            return int(bits[0] != bits[1] and
                       sum(v != bits[0] for v in bits[2:5]) +
                       sum(v != bits[1] for v in bits[5:]) >= 4)
        total += sum(down(p)-down(q) for _, p, q in rows())
    return total


def slot_counts(R, w):
    # For every possible set of offsets on the F support, group translations
    # by residue of the anchor and by the exact subset meeting a slot.
    for mask in range(1, 1 << (R+1)):
        got = {}
        for y in range(-R, w):
            meet = sum((mask & (1 << i)) for i in range(R+1) if 0 <= y+i < w)
            if meet:
                key = (meet, y % 4)
                got[key] = got.get(key, 0) + 1
        yield mask, got


def audit():
    check()
    for R in (3, 4, 5, 8, 9):
        rho = 4*((R+3)//4)
        for extra in (4, 12, 28):
            for (mask, short), (_, long) in zip(slot_counts(R, rho), slot_counts(R, rho+extra)):
                for j in range(4):
                    key = mask, j
                    short[key] = short.get(key, 0) + extra//4
                assert short == long
    print("slot identities checked through span nine")
    for _, fs, gs in CYCLES:
        n = len(fs)
        for x in range(n):
            for y in range(n):
                assert sum((fs[(t+l) % n] == fs[x]) *
                           (int(gs[t % n] == gs[y])-int(gs[(t-1) % n] == gs[y]))
                           for l, t in product(range(n), range(6))) == 0
    for A in (1, 2, 3, 4):
        z = effect(A)
        assert z == 2176*A-816
        print("width coefficient:", A, z)
    assert 4*3264 == 6*2176 and 4*1224 == 6*816
    for L in (958, 1024, 4094, 65536, 1048576):
        A = (L-408)//544
        print("R=3", L, "gap", gap(L, 3, A), "denominator", 4*L*L)


if __name__ == "__main__":
    audit()
