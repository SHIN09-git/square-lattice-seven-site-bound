#!/usr/bin/env python3
"""Uniform interface, neck and shoulder tolerance on the very same four masks."""
from itertools import permutations
from hashlib import sha256

import numpy as np

from verify import (F, HALF, PARAM, DIGEST, base, below, build, check_shell,
                    expand, geom, high_cycles, low_certificate, options)

# Omit the 24 variable gates from these manufacturing slots.
# L: Q, wall erasures, wall additions, independent common cubic switches
SPECS = {128: (8, 2880, 1680, 41), 256: (14, 13728, 11856, 253)}
WITNESSES = {
    6: [(1, 4, 5), (3, 3, 0), (4, 8, 3), (5, 1, 4), (7, 6, 7), (8, 5, 1)],
    8: [(0, 2, 5), (1, 0, 6), (2, 7, 1), (3, 4, 7), (5, 6, 0), (6, 8, 4),
        (7, 1, 8), (8, 5, 2)]
}


def slots(L, A, B):
    h, P, Z, C, W, r0 = geom(L)
    R = PARAM[L][3]
    Q, nminus, nplus, switches = SPECS[L]
    x, y, z = np.indices(A.shape, dtype=np.int16)
    a, b, j = np.sort((x, y, z), axis=0)
    panel = (a >= 2) & (a < Z) & (b > Z) & (b <= P-Q) & (j > b) & (j <= R)
    inside = below(L, a, b, j)
    minus = panel & inside & ~below(L, a, b, j+1) & ((a+b) % 2 == 0)
    plus = panel & ~inside & below(L, a, b, j-1) & ((a+b) % 2 == 1)
    neck = (h-j >= 1) & (h-j <= 3)
    chip = neck & (a >= P) & (b == P+h-j)
    thick = neck & (((a == W-1) & (b == W)) | ((a == W) & (b == W+1)))
    remove = minus | chip
    add = plus | thick
    assert np.all((A & B)[remove]) and not np.any((A | B)[add])
    active = remove | add
    assert (a[active] > 0).all() and (j[active] < h).all()
    assert [8*int(t.sum()) for t in (minus, plus, chip, thick)] == [nminus, nplus, 360, 288]
    # Contact supports used by the shifted tube and potential.
    def tube(i, k, l):
        return np.maximum(abs(k-P), abs(l-P)) <= np.minimum(r0, h-i)
    tx = tube(x, y, z)
    assert not np.any(tx & minus)
    assert np.all((x == j)[tx & chip])
    assert ((y >= P) & (z >= P) &
            (np.maximum(y, z) == P+h-x))[tx & chip].all()
    assert np.all(((x <= R) & (np.maximum(y, z) > Z))[plus & (x > C+1)])
    assert not np.any(plus & (x > R))
    assert np.all((np.maximum(y, z) <= W+1)[thick & (x > C+1)])
    assert int((thick & (x > C+1)).sum())*8 == 96
    # Actual balanced, full-cubic, non-empty switch family: 48-site orbits.
    def reps(mask):
        return [tuple(p) for p in np.argwhere(mask & (x < y) & (y < z))]
    erode = reps(chip) + reps(minus)
    grow = reps(thick) + reps(plus)
    assert len(reps(chip)) == len(reps(thick)) == 6
    assert len(grow) == switches <= len(erode)
    all_on = np.zeros_like(A)
    for r, s in zip(erode, grow):
        for p in (r, s):
            for v in permutations(p):
                assert not all_on[v]
                all_on[v] = True
    assert np.all(active[all_on]) and 8*int(all_on.sum()) == 96*switches
    assert int((all_on & chip).sum()) == int((all_on & thick).sum()) == 36
    return remove, add, all_on


def witnesses(L, A, B, active):
    change = np.argwhere(A != B)
    assert len(change) == 24
    for k, offsets in WITNESSES.items():
        starts = {tuple((q-o) % L) for q in change for o in offsets}
        assert len(starts) == 24*k
        aw, bw = set(), set()
        for x, y, z in starts:
            idx = [((x+i) % L, (y+j) % L, (z+l) % L) for i, j, l in offsets]
            assert not any(active[t] for t in idx)
            aw.add(tuple(int(A[t]) for t in idx))
            bw.add(tuple(int(B[t]) for t in idx))
        assert not aw & bw
        # q is the extra mismatch count, not total edits per specimen.
        q = (L**3-1)//(10000*k)-24
        assert (q+24)*k*10000 < L**3 <= (q+25)*k*10000
        assert q == {(128, 6): 10, (128, 8): 2, (256, 6): 255, (256, 8): 185}[L, k]
        print('common D', k, '=', F(24*k, L**3), 'independent q threshold', q)


def bounds(L, c):
    h, P, Z, C, W, r0 = geom(L)
    Q, ne, ng, switches = SPECS[L]
    r = r0 + HALF
    H = (1+F(5, 3)+F(5, 3)*(HALF-1/(2*r-1))+(L-2*r)/(2*r-1)**2)*L/4
    b0, D = base(L, collar=1)
    volume = 10*D + 96
    beta = b0+(c-1)*volume/(4*D*D*L)
    p = 1+(c-1)*volume/(2*D*L*L)
    CA = F(c+1, 2) + F((c-1)*(ne+360), L**3)
    CB = F(c+1, 2) + F((c-1)*(ng+288), L**3)
    assert CA > 1 and H > 1 and CB > p and beta > p
    return (H+CA-2)/(H*CA-1), (beta*CB-p*p)/(c*(beta+CB-2*p))


def main():
    args = options()
    for L in PARAM:
        h, P, Z, C, W, r0 = geom(L)
        print('L', L)
        A, B = build(L)
        remove, add, toggles = slots(L, A, B)
        active = remove | add
        print('erasable, addable, all-on', *[8*int(m.sum()) for m in (remove, add, toggles)])
        f = expand(L, toggles)
        raw = [expand(L, X) for X in (A, B)]
        for tag, X, digest in zip('AB', raw, DIGEST[L]):
            assert sha256(X).hexdigest() == digest
            Y = X ^ f
            assert Y.sum() == L**3//2
            print('all-on', tag, sha256(Y).hexdigest())
            if args.raw:
                args.raw.mkdir(parents=True, exist_ok=True)
                (args.raw / f'on-{tag}{L}.raw').write_bytes(Y.tobytes())
        witnesses(L, *raw, expand(L, active))
        del raw, f, X, Y
        fixed_hi = (A & B) & ~remove
        fixed_lo = ~(A | B | add)
        check_shell(L, fixed_hi, fixed_lo)
        assert not active[h].any()
        high_cycles(L, A & ~remove, P)
        high_cycles(L, B & ~remove, W)
        low_certificate(L, fixed_lo, ~fixed_hi, args, stem='tolerant-flow')
        rows = {128: [('1.96', '0.00479'), ('6.48', '0.00760'),
                      ('15.38', '0.00824'), ('17.90', '0.00830')],
                256: [('1.26', '0.00114'), ('4.90', '0.00367'),
                      ('23.34', '0.00424'), ('38.48', '0.00430')]}[L]
        for c, (ratio, gap) in zip((2000, 10000, 100000, 1000000), rows):
            a, b = bounds(L, c)
            assert a > F(ratio)*b and a-b > F(gap)
            print(c, 'lo', a, 'hi', b, 'ratio >', ratio, 'gap >', gap)
    print('PASS')


if __name__ == '__main__':
    main()
