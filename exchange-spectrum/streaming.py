"""Independent complete-grid count, using one integer per row, including L=16384."""
from functools import lru_cache
from math import prod
from temperature import value, ORIENT
from finite_design import CASES, difference


def rows(L, a, heights, sign):
    H = L//2
    full = (1 << H)-1
    tile = (1 << (4*a))-1

    @lru_cache(None)
    def core(kind, beta, phase):
        row = full << H
        for alpha in (0, 1):
            for c in range(8):
                fixed = [(-1)**alpha, (-1)**beta, *((-1)**((c >> i) & 1) for i in (2, 1, 0))]
                signs = [*fixed, prod(fixed)*ORIENT[kind]*sign]
                bits = sum(int(value(kind, signs, x, phase) < 0) << x for x in range(4))
                chunk = bits * (tile//15)
                offset = H*alpha + 3 + c*(4*a+6)
                row = (row & ~(tile << offset)) | (chunk << offset)
        return row

    grid = []
    for beta in (0, 1):
        half = []
        for i, b in enumerate(heights):
            half += [full << H]*3
            half += [core(i, beta, k % 4) for k in range(4*b)]
            half += [full << H]*3
        assert len(half) <= H
        grid.extend(half+[full << H]*(H-len(half)))
    assert sum(x.bit_count() for x in grid)*2 == L*L
    return grid


def histogram(grid):
    L = len(grid)
    full = (1 << L)-1
    def east(u):
        return (u >> 1) | ((u & 1) << (L-1))
    def west(u):
        return ((u << 1) & full) | (u >> (L-1))
    scores = [0]*7
    def add(unlike, others):
        # Add six masks in three bit planes; no carries pass between sites.
        low = middle = high = 0
        for mask in others:
            carry = low & mask
            low ^= mask
            high ^= middle & carry
            middle ^= carry
        for i in range(7):
            keep = unlike
            for j, bit in enumerate((low, middle, high)):
                keep &= bit if (i >> j) & 1 else full ^ bit
            scores[i] += keep.bit_count()
    for i, u in enumerate(grid):
        v, w, z = grid[(i+1) % L], grid[i-1], grid[(i+2) % L]
        r, l, down, up = u ^ east(u), u ^ west(u), u ^ v, u ^ w
        add(r, (l, up, down, east(r), east(up), east(down)))
        add(down, (r, l, up, v ^ east(v), v ^ west(v), v ^ z))
    return scores


def main():
    if not __debug__:
        raise RuntimeError("Run without -O.")
    for L, a, heights in CASES:
        p, m = [histogram(rows(L, a, heights, sign)) for sign in (1, -1)]
        assert [i-j for i, j in zip(p, m)] == difference(a, heights)
        print(L, p, m, flush=True)


if __name__ == "__main__":
    main()
