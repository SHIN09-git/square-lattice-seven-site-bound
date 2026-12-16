#!/usr/bin/env python3
"""Exact 128^3 and 256^3 binary masks, TV witnesses and energy inequalities.

Pure standard library. No fast-math, external solver or random seed.
Optional --raw DIR writes one byte per voxel in x, y, z order, z fastest.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement, permutations, product
from math import factorial
from pathlib import Path

# halfwidth floor, positive transverse centres, interior holes of A,
# lexicographic core cut for a<=b<=c: (n*c+b+a,c,b,a) <= cut
SPECS = {
    128: (15, (32,), {(0, 2, 2)}, 18, (912, 48, 44, 4)),
    256: (10, (16, 48, 80), {(2, 4, 6), (2, 4, 8)}, 8, (790, 84, 83, 35)),
}


def gate_centres(L):
    _, centres, *_ = SPECS[L]
    both = sorted(set(centres) | {-c for c in centres})
    return [(x, y) for x, y in product(both, repeat=2)
            if L == 128 or min(abs(x), abs(y)) < 80]


def geometry(L):
    r0, centres, holes, n, cut = SPECS[L]
    h = L // 2
    R = cut[0] // n
    assert max(centres) + r0 <= R < h
    gates = gate_centres(L)
    M = len(gates)
    assert M == {128: 4, 256: 32}[L]
    assert min(max(abs(x-u), abs(y-v)) for x, y in gates
               for u, v in gates if (x, y) != (u, v)) > 2*r0
    # Nearest transverse centre in the positive (absolute) octant.
    poles = [(u, v) for u, v in gates if min(u, v) > 0]
    rho = [[min(max(abs(x-u), abs(y-v)) for u, v in poles)
            for y in range(h+1)] for x in range(h+1)]
    # Common table represented by two bits per absolute voxel.
    T = [[bytearray(h+1) for j in range(h+1)] for i in range(h+1)]
    edits = set()
    counts = Counter()
    for a, b, c in combinations_with_replacement(range(h+1), 3):
        rep = a, b, c
        perm = set(permutations(rep))
        weight = len(perm) * 2**sum(0 < j < h for j in rep)
        tube = (rho[a][b] <= min(r0, h-c)
                or rho[a][c] <= min(r0, h-b)
                or rho[b][c] <= min(r0, h-a))
        core = c > 0 and (n*c+b+a, c, b, a) <= cut
        if rep in holes:
            assert core and not tube
        A = (tube or core) and rep not in holes
        B = (tube or core) and c < h
        if c > R and B:
            # A B-high voxel beyond the core is in a taper of its outer axis.
            assert c < h and rho[a][b] <= min(r0, h-c)
        if A != B:
            assert (c == h and tube) or rep in holes
            for p in perm:
                edits.update(product(*({j, (-j) % L} for j in p)))
        for x, y, z in perm:
            T[x][y][z] = int(A) + 2*int(B)
        counts[A, B] += weight
    assert counts[True, False] == counts[False, True] == 3*M
    assert counts[True, True] == counts[False, False] == L**3//2-3*M
    assert len(edits) == 6*M
    assert (h, gates[0][0] % L, gates[0][1] % L) in edits
    abscoord = [min(q, L-q) for q in range(L)]
    # Expand reflection and check actual byte counts independently of orbit sizes.
    rows = [[bytes(t+t[-2:0:-1]) for t in row] for row in T]
    raw = b''.join(rows[i][j] for i in abscoord for j in abscoord)
    assert len(raw) == L**3
    A, B = (raw.translate(bytes((i >> k) & 1 for i in range(256))) for k in [0, 1])
    assert A.count(1) == B.count(1) == L**3//2
    assert raw.count(1) == raw.count(2) == 3*M
    assert all(raw[(x*L+y)*L+z] in (1, 2) for x, y, z in edits)
    return A, B, edits


def witness(L, A, B, edits, K):
    offsets = list(product((0, 1), repeat=3))
    if K == 6:
        offsets = offsets[1:-1]
    assert K == len(offsets)
    origins = {tuple((x-y) % L for x, y in zip(point, off))
               for point in edits for off in offsets}
    assert len(origins) == K*len(edits)
    def words(grid):
        return Counter(tuple(grid[((x+i) % L*L+(y+j) % L)*L+(z+k) % L]
                             for i, j, k in offsets) for x, y, z in origins)
    P, Q = words(A), words(B)
    assert {sum(w) for w in P} == {K//2+1, K-1}
    assert {sum(w) for w in Q} == {K//2, K}
    # Every other origin agrees, so these sparse differences are exact.
    tv = F(sum(abs(P[k]-Q[k]) for k in P.keys() | Q.keys()), 2*L**3)
    assert tv == F(K*len(edits), L**3) < F(1, 10000)
    return tv


def log_upper(x, bound):
    """Prove log(x)<bound via an exp Taylor sum with positive omitted terms."""
    assert x > 0 and bound > 0
    assert sum(bound**j/factorial(j) for j in range(25)) > x
    return bound


def fields(L):
    r0, _, _, n, cut = SPECS[L]
    M = len(gate_centres(L))
    r = r0+F(1, 2)
    d = L//2-cut[0]//n-F(1, 2)
    resist = 1+F(5, 6)*(2-1/r)+(L-2*r)/(4*r**2)
    H = L*resist/M
    if L == 128:
        assert d+1 < 32
        ln1 = log_upper(2*d, F(10, 3))
        I = M*(9+F(16, 3)*(d-F(1, 2)+ln1)-2*(d+1)**2/d)
    else:
        assert L == 256 and 16 < d+1 < 48
        ln1 = log_upper(30, F(7, 2))
        ln2 = log_upper(d/15, F(7, 10))
        area = (160+2*(d+1))**2-4*32**2
        I = (M*(9+F(16, 3)*(16-F(3, 2)+ln1))
             + F(2, 3)*(8*(d-15)+648*ln2)-area/(2*d))
    beta = (L**2/(2*d)+I)/L
    assert H > 1 and beta > 1
    return H, beta


def bounds(L, contrast):
    assert contrast > 1
    H, beta = fields(L)
    C = F(1+contrast, 2)
    lo = (H+C-2)/(H*C-1)
    hi = (beta*C-1)/(contrast*(beta+C-2))
    return lo, hi


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O: the assertions are the checks.')
    for L in SPECS:
        A, B, edits = geometry(L)
        print('L', L, 'high each', L**3//2, 'edits', len(edits))
        for tag, grid in [('A', A), ('B', B)]:
            print(tag, sha256(grid).hexdigest())
            if args.raw:
                args.raw.mkdir(exist_ok=True, parents=True)
                (args.raw / f'{tag}{L}.raw').write_bytes(grid)
        for K in (6, 8):
            print('D', K, witness(L, A, B, edits, K))
        print('H, beta', *fields(L))
        for i, contrast in enumerate([500, 1000, 10000, 10**6]):
            lo, hi = bounds(L, contrast)
            rat = {128: ['1.16', '2', '17.3', '1700'],
                   256: ['1.44', '2.69', '25.2', '2506']}[L][i]
            gap = {128: ['0.00213', '0.00676', '0.01103', '0.01151'],
                   256: ['0.01346', '0.02635', '0.03865', '0.04004']}[L][i]
            assert lo > hi*F(rat) and lo-hi > F(gap)
            print(contrast, 'lo', lo, 'hi', hi,
                  'ratio >', rat, 'gap >', gap)
    print('PASS')


if __name__ == '__main__':
    main()
