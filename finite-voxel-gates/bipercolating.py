#!/usr/bin/env python3
"""Both phases connected and winding in all three directions, on both sides."""
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from itertools import combinations_with_replacement, permutations, product
from pathlib import Path
from argparse import ArgumentParser

from verify import SPECS, gate_centres, log_upper, fields


def parameters(L):
    # Z, m, n, lexicographic cutoff, B-only buds (all signed permutations).
    if L == 128:
        return 8, 5, 46, (2496, 50, 36, 16), {(0, 52, 52)}
    assert L == 256
    return 5, 1, 13, (1246, 92, 28, 22), {(3, 44, 95), (3, 52, 95)}


def changes(L, Z):
    plus = {(0, Z, Z+1)}
    if L == 128:
        plus |= {(1, 48, j) for j in range(50, 53)}
        plus |= {(1, b, 52) for b in range(49, 53)}
        minus = {(17, 17, 52), (0, 39, 50), (6, 37, 50)}
        minus |= {(a, 38, 50) for a in range(1, 6)}
    else:
        plus |= {(4, 44, j) for j in range(93, 96)}
        plus |= {(2, 52, j) for j in range(92, 96)}
        minus = {(0, 10, 95)} | {(a, 36-a, 93) for a in range(1, 8)}
    return plus, minus


def build(L):
    h = L//2
    r0 = SPECS[L][0]
    gates = gate_centres(L)
    M = len(gates)
    poles = [(u, v) for u, v in gates if min(u, v) > 0]
    rho = [[min(max(abs(x-u), abs(y-v)) for u, v in poles)
            for y in range(h+1)] for x in range(h+1)]
    Z, m, n, cut, buds = parameters(L)
    R = cut[0]//n
    assert min(min(p) for p in poles)-r0 > Z
    assert max(max(p) for p in poles)+r0 <= R
    plus, minus = changes(L, Z)
    counts = Counter()
    cells = {}
    edits = set()
    for a, b, j in combinations_with_replacement(range(h+1), 3):
        rep = a, b, j
        weight = 2**sum(0 < i < h for i in rep)*[0, 1, 3, 6][len(set(rep))]
        tube = (rho[a][b] <= min(r0, h-j) or rho[a][j] <= min(r0, h-b)
                or rho[b][j] <= min(r0, h-a))
        core = (n*j+m*b+a, j, b, a) <= cut and (j <= Z or b > Z)
        wire = a == 0 and ((b == 0 and j >= Z+4)
                           or (b == 1 and j-Z in (1, 3, 4))
                           or (b == 2 and j-Z in (1, 2, 3)))
        if rep in plus:
            assert not (core or tube or wire)
            core = True
        if rep in minus:
            assert core and not tube
            core = False
        if rep in buds:
            assert not (core or tube or wire)
        A = tube or core or wire
        B = (tube and j < h) or core or wire or rep in buds
        if j > R and B:
            assert (a == b == 0) or (j < h and rho[a][b] <= min(r0, h-j))
        if b <= Z and j > Z+4:
            assert B == (a == b == 0)
        counts[A, B] += weight
        cells[rep] = int(A)+2*int(B)
        if A != B:
            for p in set(permutations(rep)):
                edits.update(product(*({q, (-q) % L} for q in p)))
    assert counts[True, True] == counts[False, False] == L**3//2-3*M
    assert counts[True, False] == counts[False, True] == 3*M
    assert len(edits) == 6*M
    return cells, edits


def topology(L, cells):
    # A connected path INSIDE the ordered chamber is sufficient.
    h = L//2
    Z = parameters(L)[0]
    for bit in 1, 2:
        for value in 0, bit:
            start = (0, 0, 0) if value else (h, h, h)
            assert cells[start] & bit == value
            queue = [start]
            seen = {start}
            for x, y, z in queue:
                for v in ((x-1, y, z), (x+1, y, z), (x, y-1, z),
                          (x, y+1, z), (x, y, z-1), (x, y, z+1)):
                    if v not in seen and v in cells and cells[v] & bit == value:
                        seen.add(v)
                        queue.append(v)
            assert len(seen) == sum(col & bit == value for col in cells.values())
            print('bit, high, reached', bit, bool(value), len(seen))
    # Half paths; reflect at coordinate 0 to finish. Axis here is z.
    high = [(0, 0, j) for j in range(Z+1)]
    high += [(0, 1, Z), (0, 1, Z+1), (0, 2, Z+1), (0, 2, Z+2),
             (0, 2, Z+3), (0, 1, Z+3), (0, 1, Z+4)]
    high += [(0, 0, j) for j in range(Z+4, h+1)]
    low = [(h, h, j) for j in range(h+1)]
    for path, value in ((high, 3), (low, 0)):
        assert all(cells[tuple(sorted(p))] == value for p in path)
        assert all(sum(abs(x-y) for x, y in zip(p, q)) == 1
                   for p, q in zip(path, path[1:]))


def expand(L, cells):
    h = L//2
    table = [[bytearray(h+1) for _ in range(h+1)] for _ in range(h+1)]
    for p, col in cells.items():
        for a, b, j in set(permutations(p)):
            table[a][b][j] = col
    rows = [[bytes(t+t[-2:0:-1]) for t in row] for row in table]
    abscoord = [min(q, L-q) for q in range(L)]
    raw = b''.join(rows[i][j] for i in abscoord for j in abscoord)
    M = len(gate_centres(L))
    assert raw.count(1) == raw.count(2) == 3*M
    assert raw.count(0) == raw.count(3) == L**3//2-3*M
    return [raw.translate(bytes((i >> k) & 1 for i in range(256))) for k in [0, 1]]


def witness(L, A, B, edits, K):
    O = list(product((0, 2), repeat=3))
    if K == 6:
        O = O[1:-1]
    D = {tuple((x-y) % L for x, y in zip(p, o)) for p in edits for o in O}
    assert len(D) == K*len(edits)
    def words(grid):
        return Counter(tuple(grid[((x+i) % L*L+(y+j) % L)*L+(z+k) % L]
                             for i, j, k in O) for x, y, z in D)
    P, Q = words(A), words(B)
    assert {sum(w) for w in P} == {K//2+1, 0}
    assert {sum(w) for w in Q} == {K//2, 1}
    assert not P.keys() & Q.keys()
    tv = F(sum((P-Q).values()), L**3)
    assert tv == F(3*K, 262144) < F(1, 10000)
    return tv


def base_energy(L):
    # All fields and corrections here are rational upper bounds.
    Z, _, n, cut, _ = parameters(L)
    d = L//2-cut[0]//n-F(1, 2)
    M = len(gate_centres(L))
    if L == 128:
        assert d == F(19, 2)
        ln1 = log_upper(2*d, F(3))
        I = M*(9+F(16, 3)*(d-F(1, 2)+ln1)-2*(d+1)**2/d)
    else:
        assert d == F(65, 2)
        ln1 = log_upper(30, F(7, 2))
        ln2 = log_upper(d/15, F(4, 5))
        area = (160+2*(d+1))**2-4*32**2
        I = (M*(9+F(16, 3)*(16-F(3, 2)+ln1))
             + F(2, 3)*(8*(d-15)+648*ln2)-area/(2*d))
    beta = (L**2/(2*d)+I)/L
    D = L//2-Z-F(9, 2)
    alpha = (D-F(19, 2))/Z
    ln3 = log_upper(D/F(19, 2), F(17, 10) if L == 128 else F(13, 5))
    extra = (1/(2*D)+4*(1+alpha**2/3)/alpha**2
             *((D+alpha/2)*ln3-alpha*Z))/L
    return beta+extra, D


def bounds_both(L, c):
    H = fields(L)[0]
    beta0, D = base_energy(L)
    C = F(1+c, 2)
    beta = beta0+F(c-1, 2*D*L)
    p = 1+F(c-1, L**2)
    assert beta > p and C > p
    return (H+C-2)/(H*C-1), (beta*C-p*p)/(c*(beta+C-2*p))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit('Run without -O: the assertions are the checks.')
    for L in SPECS:
        cells, edits = build(L)
        print('L', L, 'high each', L**3//2, 'edits', len(edits))
        topology(L, cells)
        A, B = expand(L, cells)
        for tag, grid in [('A', A), ('B', B)]:
            print(tag, sha256(grid).hexdigest())
            if args.raw:
                args.raw.mkdir(exist_ok=True, parents=True)
                (args.raw / f'common-{tag}{L}.raw').write_bytes(grid)
        for K in (6, 8):
            print('D', K, witness(L, A, B, edits, K))
        print('beta0, D', *base_energy(L))
        for i, c in enumerate([1000, 10000, 10**5, 10**6]):
            lo, hi = bounds_both(L, c)
            rat = {128: ['1.52', '12.17', '70', '135'],
                   256: ['2.51', '23.35', '213', '1192']}[L][i]
            gap = {128: ['0.00464', '0.01074', '0.01137', '0.01143'],
                   256: ['0.02527', '0.03852', '0.03989', '0.04003']}[L][i]
            assert lo > hi*F(rat) and lo-hi > F(gap)
            print(c, 'lo', lo, 'hi', hi, 'ratio >', rat, 'gap >', gap)
    print('PASS')


if __name__ == '__main__':
    main()
