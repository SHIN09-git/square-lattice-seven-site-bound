#!/usr/bin/env python3
"""Finite checks for the accompanying two-budget M3 research note.

Python 3.10+ and NumPy. No checkout needed for the envelope tests.
python registered_probe.py
python registered_probe.py --repo /path/to/square-lattice-seven-site-bound
The optional comparison imports the original probes.py from that trusted checkout.
Full arrays are fixtures only. The directional certificate receives a point reader.
"""
from argparse import ArgumentParser
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
from pathlib import Path
import importlib.util
import numpy as np

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")
L, H, N, C, ELL = 256, 128, 256**3, 10**6, 201
MODES = {1: (10, 2), 3: (20, 7)}
QUERY = {1: (167159, 153046), 3: (455719, 480181)}
OUTER = set(product((-64, 64), repeat=2))
INNER = set(product((-8, 8), repeat=2))
ZERO = {(0, 0)}


class Abstain(Exception):
    """A required observation did not pass. No narrow interval is returned."""


def box(centres, r):
    return {(a+i, b+j) for a, b in centres
            for i, j in product(range(-r, r+1), repeat=2)}


def wire():
    first = [(x, 0, 0) for x in range(26)]
    first += [(25, 1, 0), (25, 2, 0), (26, 2, 0), (27, 2, 0), (27, 1, 0)]
    first += [(x, 0, 0) for x in range(27, H+1)]
    walk = first + [(L-x, y, z) for x, y, z in first[-2::-1]]
    assert walk[-1] == (L, 0, 0) and len(set(walk[:-1])) == len(walk)-1 == 264
    for u, v in zip(walk, walk[1:]):
        assert sum(abs(a-b) for a, b in zip(u, v)) == 1
    return walk[:-1]


def patch():
    # Reintegrate the published trial potential. Two-point Gauss on each
    # coordinate is exact through degree 3. Instead of radicals, use moments
    # of the affine derivatives in normalized [0,1]^2 coordinates.
    grid = list(map(F, (0, F(1, 2), 1, 2, 4)))
    deficit = [[0]*5, [246, 163, 54, 18, 0], [91, 74, 49, 18, 0],
               [25, 24, 22, 13, 0], [0]*5]
    v = [[min(t, F(1,2))-F(z, 1000) for z in row] for t, row in zip(grid, deficit)]
    sums = [F(0), F(0)]
    for i, j in product(range(4), repeat=2):
        h = grid[i+1]-grid[i]
        r, k = grid[j], grid[j+1]-grid[j]
        a = (v[i+1][j]-v[i][j])/h
        b = (v[i][j+1]-v[i][j])/k
        m = v[i+1][j+1]-v[i][j+1]-v[i+1][j]+v[i][j]
        axial = sum(t*(r/(n+1)+k/(n+2)) for n, t in
                    enumerate([a*a, 2*a*m/h, (m/h)**2]))
        radial = (r+k/2)*(b*b+b*m/k+(m/k)**2/3)
        sums[int(i == 0 and j > 0)] += 16*h*k*(axial+radial)
    assert sums == [F(3710003, 6000000), F(5887181, 100000)]
    return sums[0]+sums[1]/C


def regions(t):
    core = ZERO | box(INNER, 1)
    all_wires = box(ZERO, 1) | box(INNER, 2)
    D = all_wires | box(OUTER, t//2)
    ring = box(D, 1)-D
    assert len(core) == 37 and len(all_wires-core) == 72
    assert (len(D), len(ring)) == {2:(145,176), 7:(305,240)}[t]
    return core, all_wires, D, ring


def endpoints(mode):
    w, t = MODES[mode]
    R = 1+F(5,3)+F(5,3)*(F(1,2)-F(1,w))+F(L-w-1,w*w)
    la = (4/R+F(1,264))/L
    lb = (F(4,L)+F(1,264))/L
    J = F((ELL-1)**2, 12*ELL)
    ua = (4*patch()+F(1,ELL)+8*(1+J)/C+F(L*L-265,C))/L
    _, _, D, ring = regions(t)
    d, b = len(D), len(ring)
    JT = {2:F(1,6), 7:F(3,7)}[t]
    plateau = (1101+F(37*ELL-1101,C))/(ELL**2)
    ub = (plateau+72*(1+J)/C+
          (d-109+b*(1+JT)+F(L*L-d-b,t))/C)/L
    assert 0 < lb < ub < la < ua
    bounds = {1: ('11.33','3.659','3.162'), 3: ('26.15','2.537','1.976')}
    sep, wa, wb = map(F,bounds[mode])
    assert la/ub > sep and ua/la < wa and ub/lb < wb
    return (la,ua), (lb,ub)


def certify(read, mode):
    """One specimen. read(x,y,z) must report a reliable exact label in {0,1}."""
    w, t = MODES[mode]
    cache = {}
    def get(x,y,z):
        key = (x % L, y % L, z % L)
        if key not in cache:
            if (len(cache)+1)*100 >= mode*N:
                raise Abstain("budget")
            ans = read(*key)
            if ans not in (0,1):
                raise Abstain("unknown")
            cache[key] = int(ans)
        return cache[key]
    def require(ok, message):
        if not ok:
            raise Abstain(message)
    seam = {(y,z) for y,z in product(range(-H,H), repeat=2) if get(H,y,z)}
    require(seam in (ZERO | OUTER, ZERO | INNER), "seam")
    fast = (seam == ZERO | OUTER)
    for p in wire():
        require(get(*p), "central path")
    if fast:
        for i in range(-100,101):
            for y,z in box(ZERO,1)-ZERO:
                require(not get(H+i,y,z), "central collar")
        for y,z in OUTER:
            for i in range(-H,H):
                r = min(abs(i), w//2)
                for u,v in product(range(-r,r), repeat=2):
                    require(get(H+i,y+(1 if y>0 else -1)*u,
                                z+(1 if z>0 else -1)*v), "narrowed funnel")
    else:
        for y,z in INNER:
            for x in range(L):
                require(get(x,y,z), "straight path")
        core, patches, D, _ = regions(t)
        high = 0
        for i in range(-100,101):
            for y,z in patches:
                bit = get(H+i,y,z)
                if (y,z) in core:
                    high += bit
                else:
                    require(not bit, "wire collar")
        require(high <= 1101, "thickening budget")
        for i in (range(2) if t == 2 else range(-3,4)):
            for y,z in product(range(-H,H), repeat=2):
                bit = get(H+i,y,z)
                if (y,z) not in D:
                    require(not bit, "slab outside D")
    idx = int(not fast)
    assert len(cache) == QUERY[mode][idx] and len(cache)*100 < mode*N
    return endpoints(mode)[idx], len(cache)


# Test fixtures from the geometric definitions at 50e74285. Never supplied to certify().
def fixtures():
    x,y,z = np.ogrid[:H+1, :H+1, :H+1]
    a = np.minimum(np.minimum(x,y), z)
    j = np.maximum(np.maximum(x,y), z)
    b = x+y+z-a-j
    def within(p):
        # Exact lexicographic comparison with (861,105,42,21).
        key = (((8*p+a)*129+p)*129+b)*129+a
        return key <= ((861*129+105)*129+42)*129+21
    def funnel(u,v,w):
        return np.maximum(abs(v-64),abs(w-64)) <= np.minimum(27,H-u)
    base = ((j<26) | ((b>24)&within(j)) | ((b==0)&(j!=26)) |
            ((a==0)&(b==2)&(j==26)) | ((a==0)&(b>=1)&(b<=2)&(j==27)))
    cones = funnel(x,y,z)|funnel(y,x,z)|funnel(z,x,y)
    rails = (a==8)&(b==8)
    A = base | cones | (rails & (j<H))
    B = base | rails | (cones & (j<H))
    wall = (a>=2)&(a<24)&(b>24)&(b<=50)&(b<j)&(j<=107)
    erosion = wall & within(j) & ~within(j+1) & ((a+b)%2==0)
    growth = wall & ~within(j) & within(j-1) & ((a+b)%2==1)
    zone = (125<=j)&(j<=127)
    chips = zone & (a>=64) & (b==64+H-j)
    shoulders = zone & (((a==7)&(b==8)) | ((a==8)&(b==9)))
    drop, add = erosion | chips, growth | shoulders
    assert (drop.sum()*8,add.sum()*8) == (14088,12144)
    assert np.all((A&B)[drop]) and not np.any((A|B)[add])
    def reps(mask):
        return list(map(tuple, np.argwhere(mask & (x<y) & (y<z))))
    removes, adds = reps(chips)+reps(erosion), reps(shoulders)+reps(growth)
    assert len(adds) == 253 and len(removes) >= len(adds)
    assert removes[0] == (64,65,127) and adds[0] == (7,8,125)
    packed = (a*129+b)*129+j
    def changes(tuples):
        return np.isin(packed, [(p*129+q)*129+r for p,q,r in tuples])
    switched = changes(removes[:253]+adds)
    first = changes([removes[0],adds[0]])
    assert switched.sum()*8 == 24288 and first.sum()*8 == 96
    assert np.all((drop|add)[switched])
    folded = np.minimum(np.arange(L),L-np.arange(L))
    def full(mask):
        return mask[np.ix_(folded,folded,folded)].astype(np.uint8)
    for name, X in [('base',None), ('drop',drop), ('add',add),
                    ('all-on',switched), ('first',first)]:
        yield name, [full(M if X is None else M^X) for M in (A,B)]


DIGESTS = {
    'base': ('f78df54797facdc74fd3dfe4e2ccd825fc7d5b82be49510d667c8bfed8fb91b7',
             '8ea096ea36e5c8e4f0e6bd70250ccfcaae7f732c43b69c544ad2bd2e912b2086'),
    'all-on': ('cba869fd40732c9a7b0151bf5c4b9b4a0412d5d35d37dd712e8bedb67655c574',
               '98b79da3332cae0e8d592504d0e8a689223256d7b089906daf968863d2da2d38')
}


def original_probe(root):
    src = root/'probe-certificates'/'probes.py'
    spec = importlib.util.spec_from_file_location('original_detector', src)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.PATCH+m.PATCH_LOW/C == patch()
    return m


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, help='trusted pinned checkout for comparison')
    args = p.parse_args()
    original = original_probe(args.repo) if args.repo else None
    for mode in MODES:
        (la,ua),(lb,ub) = endpoints(mode)
        print(f'{mode}% cap: counts {QUERY[mode]}  A [{la}, {ua}]  B [{lb}, {ub}]')
        print(f'  display: widths {float(ua/la):.9f} {float(ub/lb):.9f}  separation {float(la/ub):.9f}')
    for name,pair in fixtures():
        assert np.sum(pair[0] != pair[1]) == 24
        for idx,mat in enumerate(pair):
            tag = name+'-'+'AB'[idx]
            if name in DIGESTS:
                assert sha256(mat).hexdigest() == DIGESTS[name][idx]
            if name not in ('drop','add'):
                assert mat.sum() == N//2
            buf = mat.tobytes()
            def read(x,y,z):
                nonlocal calls
                calls += 1
                return buf[(x*L+y)*L+z]
            for mode in MODES:
                calls = 0
                interval, count = certify(read, mode)
                assert count == calls == QUERY[mode][idx]
                assert interval == endpoints(mode)[idx]
            print(tag, 'both budgets passed')
            if original and name in ('base','all-on','first'):
                calls = 0
                try:
                    (lo,hi),_,count,_ = original.certify(L,C,read)
                    assert name=='base' or (name=='first' and idx==1)
                    if name=='first':
                        assert hi/lo > 52
                    print('  original:',count,'width',float(hi/lo))
                except original.Abstain as e:
                    assert str(e)=='mixed shoulder' and (name=='all-on' or (name=='first' and idx==0))
                    print('  original: abstained',str(e),'after',calls)
            if name=='base':
                # Explicitly unknown labels and an axial misregistration must not pass.
                for wrong in [lambda x,y,z: None if (x,y,z)==(H,0,0) else read(x,y,z),
                              lambda x,y,z: read((x+1)%L,y,z)]:
                    try:
                        certify(wrong,1)
                    except Abstain:
                        continue
                    raise AssertionError("negative control accepted")
    print('PASS: discrete geometry, counts and rational bounds. See note for continuum proof.')


if __name__ == '__main__':
    main()
