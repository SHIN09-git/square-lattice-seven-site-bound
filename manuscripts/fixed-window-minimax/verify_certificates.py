"""Independent integer window and template checks; standard library only."""
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import re


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
W = 1 << 16
FULL = W - 1
PATCH_EDGES = tuple((x+4*y, x+1+4*y) for x in range(3) for y in range(4)) + tuple(
                    (x+4*y, x+4*(y+1)) for x in range(4) for y in range(3))
PLAQUETTE = ((5, 6), (9, 10), (5, 9), (6, 10))


def walsh(values):
    step = 1
    while step < len(values):
        for i in range(0, len(values), 2*step):
            for j in range(i, i+step):
                a, b = values[j], values[j+step]
                values[j], values[j+step] = a+b, a-b
        step *= 2
    return values


def symmetries():
    images = []
    for rotation, flip in product(range(4), range(2)):
        perm = []
        for k in range(16):
            x, y = k % 4, k // 4
            if flip:
                x = 3-x
            for _ in range(rotation):
                x, y = 3-y, x
            perm.append(x+4*y)
        images.append(perm)
    assert len({tuple(p) for p in images}) == 8
    return images


def bit_image(perm):
    dest = [0]*W
    for w in range(1, W):
        bit = w & -w
        dest[w] = dest[w-bit] | (1 << perm[bit.bit_length()-1])
    return dest


def cut(w, col):
    bits = 0
    for y in range(4):
        for x in range(3):
            bits |= ((w >> (4*y+x+col)) & 1) << (3*y+x)
    return min(bits, bits ^ 4095)


def patch_energy(w):
    return sum(((w >> a) ^ (w >> b)) & 1 for a, b in PATCH_EDGES)


def centre_score(w):
    e = patch_energy(w)
    return sum(bool(((w >> a) ^ (w >> b)) & 1) and
               patch_energy(w ^ ((1 << a) | (1 << b))) < e for a, b in PLAQUETTE)


def coefficients():
    data = json.loads((ROOT / "five-site-minimax/dual.json").read_text(encoding="utf-8"))
    den = data["den"]
    M, plus, minus = ({int(k): v for k, v in data[name].items()}
                      for name in ("M", "T+", "T-"))
    assert type(den) is int and den > 0
    assert all(type(v) is int for d in (M, plus, minus) for v in d.values())
    assert all(0 <= m < W and m.bit_count() in (0, 2, 4) for m in M)
    assert all(0 <= t < 2048 for d in (plus, minus) for t in d)
    return den, M, plus, minus


def assert_tight_faces(tight, transforms):
    def orbit(seed):
        seen = set()
        for T in transforms:
            w = T[seed]
            for dx, dy in product(range(4), repeat=2):
                v = sum(((w >> i) & 1) << (((i%4+dx)%4)+4*((i//4+dy)%4))
                        for i in range(16))
                seen.update((v, v ^ FULL))
        return seen

    seeds = (("0101/1111/1010/0000", "1110/1101/0100/1000",
              "0111/1101/0010/1000", "0011/1100/0011/1100"),
             ("1111/1111/0000/0000", "0101/1101/1010/1000"))
    orbits = [[orbit(sum(int(v) << i for i, v in enumerate(row.replace("/", ""))))
               for row in group] for group in seeds]
    for groups, eq in zip(orbits, tight):
        assert set().union(*groups) == eq
        assert sum(map(len, groups)) == len(eq)
        for remainder in (0x0fff, 0x7777):
            assert len({w & remainder for w in eq}) == len(eq)

    def character_average(group, m):
        return Fraction(sum(1 - 2*((w & m).bit_count() % 2) for w in group), len(group))

    for A, B in product(*orbits):
        assert any(abs(character_average(A, m)-character_average(B, m)) >= 1
                   for m in (3, 15, 51, 90))


def all_windows():
    den, M, plus, minus = coefficients()
    walsh_M = walsh([M.get(i, 0) for i in range(W)])
    transforms = [bit_image(perm) for perm in symmetries()]
    ends = [(cut(w, 0), cut(w, 1)) for w in range(W)]
    tplus = [plus.get(a, 0) - plus.get(b, 0) for a, b in ends]
    tminus = [minus.get(a, 0) - minus.get(b, 0) for a, b in ends]
    tight = [set(), set()]
    slacks = [None, None]
    # Direct test of every 4x4 window. No orbit representative shortcuts here.
    for w in range(W):
        ys = centre_score(w)
        sym = [table[w] for table in transforms]
        base = sum(walsh_M[u] for u in sym)
        gaps = (base + sum(tplus[u] for u in sym) - den*(8*ys-4),
                den*(8*ys+4) - base + sum(tminus[u] for u in sym))
        for i, gap in enumerate(gaps):
            if gap == 0:
                tight[i].add(w)
            else:
                assert gap*16 >= den
                slacks[i] = gap if slacks[i] is None else min(slacks[i], gap)
    assert [len(g) for g in tight] == [88, 72]
    values = [Fraction(s, den) for s in slacks]
    assert values == [Fraction(753, 10000), Fraction(2987, 40000)]
    assert_tight_faces(tight, transforms)
    print(f"{W} windows, exact tight counts 88/72, least positive slacks {values[0]} and {values[1]}")


def published_cycles():
    source = (HERE / "README.md").read_text(encoding="utf-8")
    for D, f, g in re.findall(r"^\| (\d+) \| ([\d, ]+) \| ([\d, ]+) \|$", source, re.M):
        yield int(D), *(tuple(map(int, s.split(", "))) for s in (f, g))


def cycle_moments():
    cycles = list(published_cycles())
    assert len(cycles) == 16 and sum(len(f) for _, f, _ in cycles) == 34
    joint, bare = [0]*W, [0]*256
    for D, f, g in cycles:
        inv = 255 ^ D
        assert len(f) == len(g) in (2, 3)
        assert all(v & D == v for v in f) and all(v & inv == v for v in g)
        for t, a, b in product(range(len(f)), range(2), range(2)):
            p = f[t] ^ g[t] ^ (a*D) ^ (b*inv)
            q = f[(t+1) % len(f)] ^ g[t] ^ (a*D) ^ (b*inv)
            bare[p] += 1
            bare[q] -= 1
            for c, e in product(range(2), repeat=2):
                guard = ((c*D) ^ (e*inv)) << 8
                joint[p | guard] += 1
                joint[q | guard] -= 1
    assert all(not v for w, v in enumerate(walsh(bare)) if w.bit_count() <= 5)
    nchecked = sum(1 for w in range(W) if w.bit_count() <= 5)
    walsh(joint)
    assert nchecked == 6885 and all(not v for w, v in enumerate(joint) if w.bit_count() <= 5)
    violated = sum(v != 0 for w, v in enumerate(joint) if w.bit_count() == 6)
    assert violated == 672
    print(f"136 foreground and 544 joint rows; {nchecked} equal joint moments; {violated} unequal at order six")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions must be enabled.")
    all_windows()
    cycle_moments()
