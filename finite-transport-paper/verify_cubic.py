#!/usr/bin/env python3
"""Independent cubic voxel reconstruction and finite checks.

This verifier imports no repository code. It uses full Cartesian arrays,
open-box connected-component labels plus seam unions, independent energy
arithmetic and finite affected-origin histograms. Analytic field
admissibility is argued in the text, not formally verified here.
Python >=3.10; NumPy and SciPy; run without -O.
"""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product, permutations, combinations
from math import comb
import numpy as np
from scipy import ndimage

if not __debug__:
    raise SystemExit("Run without -O; assertions are part of this certificate.")

EXPECTED = {
    (128,1): ("dd738c9ef7b3f26bd3aceac5b1abe4b9e6865f40526f06ad658ddb3b5efb9844",
              "9f34303bea4d3d4334c233d4e50d5dd28d340e20f149bf80fc96bfa3396a1919"),
    (256,1): ("097470155f10c365bdb7c016abfd21d39aa9cf73df81ddc83bbebfd7e1531148",
              "64c60a275bc0bcaa09634d382b5e5d96bfd48b66ed5727760272661295ce663b"),
    (128,2): ("2be72607a5f5cb40c1bf17c115034c7d8f2b4e16c5677c0b6a56edc55cb2d38a",
              "f2f5731d5829e32fd2ec0dfb7ae705d04f11b5c154ee1efcbd1400341ea2dff7"),
    (256,2): ("d10c3c46b6d23a32680f73ee629ed215d829a42c55e9133b2f689ea886d4775c",
              "15d6a1df6b9efa96c3af2bfbbdeb713363d00896c304430da5593477b158d079")}
HALF = Q(1,2)

def digest(M):
    return sha256(M.tobytes(order='C')).hexdigest()

def orbit(L, *abc):
    return {tuple((s*v)%L for s,v in zip(signs, xyz))
            for xyz in permutations(abc) for signs in product((-1,1),repeat=3)}

def toggle(M, reps, value, expected=None):
    for p in reps:
        for pt in orbit(len(M),*p):
            if expected is not None:
                assert M[pt] == expected
            M[pt] = value

def centres(L):
    d = (-32,32) if L==128 else (-80,-48,-16,16,48,80)
    return [(x,y) for x,y in product(d,repeat=2) if not abs(x)==abs(y)==80]

def radii(L):
    return {128:15,256:10}[L]

def spec(L, family):
    # Z, m, n, lexicographic cutoff
    return {(128,1):(0,1,18,(912,48,44,4)),(256,1):(0,1,8,(790,84,83,35)),
            (128,2):(8,5,46,(2496,50,36,16)),(256,2):(5,1,13,(1246,92,28,22))}[L,family]

def cube_symmetry(M):
    # Adjacent transpositions and one coordinate inversion generate the group.
    assert np.array_equal(M, M.swapaxes(0,1))
    assert np.array_equal(M, M.swapaxes(1,2))
    assert np.array_equal(M[1:], M[:0:-1])

def tubes(L, P):
    h = L//2
    v = np.arange(L, dtype=np.int16)
    def dist(t): return np.minimum(abs(v-t%L), L-abs(v-t%L))
    rho = np.full((L,L), L, dtype=np.int16)
    for y,z in P:
        rho = np.minimum(rho, np.maximum(dist(y)[:,None], dist(z)[None,:]))
    x_tubes = (np.minimum(radii(L),dist(h))[:,None,None] >= rho)
    return x_tubes, rho

def build(L, family):
    h = L//2
    Z,m,n,T = spec(L,family)
    v = np.arange(L, dtype=np.int32)
    v = np.minimum(v,L-v)
    A = np.zeros((L,L,L),dtype=bool)
    y,z = v[:,None],v[None,:]
    for i,x in enumerate(v):
        a = np.minimum(x,np.minimum(y,z))
        j = np.maximum(x,np.maximum(y,z))
        b = x+y+z-a-j
        # Integer encoding of lexicographic order, using Python-int cutoff.
        N = h+1
        value = (((n*j+m*b+a).astype(np.int64)*N+j)*N+b)*N+a
        A[i] = value <= ((T[0]*N+T[1])*N+T[2])*N+T[3]
        if family==1:
            A[i] &= j>0
        else:
            A[i] &= (j<=Z)|(b>Z)
            A[i] |= (a==0) & (((b==0)&(j>=Z+4)) |
                              ((b==1)&np.isin(j-Z,(1,3,4))) |
                              ((b==2)&np.isin(j-Z,(1,2,3))))
    if family==2:
        add = [(0,Z,Z+1)]
        if L==128:
            add += [(1,48,t) for t in range(50,53)]+[(1,t,52) for t in range(49,53)]
            rem = [(17,17,52),(0,39,50),(6,37,50)]+[(t,38,50) for t in range(1,6)]
            buds = [(0,52,52)]
        else:
            add += [(4,44,t) for t in range(93,96)]+[(2,52,t) for t in range(92,96)]
            rem = [(0,10,95)]+[(t,36-t,93) for t in range(1,8)]
            buds = [(3,44,95),(3,52,95)]
        toggle(A,add,True,False)
        toggle(A,rem,False,True)
    P = centres(L)
    F, rho = tubes(L,P)
    for ax in range(3):
        A |= F.swapaxes(0,ax)
    B = A.copy()
    for y0,z0 in P:
        for p in ((h,y0,z0),(y0,h,z0),(y0,z0,h)):
            assert B[p]
            B[p] = False
    if family==2:
        toggle(B,buds,True,False)
    else:
        toggle(A,[(0,2,2)] if L==128 else [(2,4,6),(2,4,8)],False,True)
    for U,sha in zip((A,B),EXPECTED[L,family]):
        assert digest(U)==sha and 2*U.sum()==U.size
        cube_symmetry(U)
    assert int((A^B).sum())==6*len(P)
    assert not (F & ~A).any()
    # Where the B trial potential could vary, check every high cell.
    R = T[0]//n
    for i,x in enumerate(v):
        u = np.maximum(y,z)
        if family==2 and x>Z+4:
            assert np.array_equal(B[i][u<=Z],(u==0)[u<=Z])
        if x>R:
            test = B[i] & ((u>Z) if family==2 else True)
            assert not (test & ((rho > h-x)|(x==h))).any()
    return A,B

def connected(M):
    """Check a six-neighbour torus via labelled pieces of an *unwrapped* box.
    A common label on opposite faces at matching coordinates gives a
    primitive winding loop already in the open box plus one periodic edge.
    """
    labels, count = ndimage.label(M,structure=ndimage.generate_binary_structure(3,1))
    assert count>0
    edges = defaultdict(set)
    for axis in range(3):
        lo,hi = (np.take(labels,i,axis=axis).ravel() for i in (0,-1))
        assert ((lo==hi)&(lo!=0)).any(), ("winding",axis)
        mask = (lo!=0)&(hi!=0)&(lo!=hi)
        for a,b in zip(lo[mask],hi[mask]):
            edges[int(a)].add(int(b))
            edges[int(b)].add(int(a))
    seen = {1}
    todo = [1]
    while todo:
        new = edges[todo.pop()]-seen
        todo.extend(new)
        seen |= new
    assert len(seen)==count, (len(seen),count)
    return count

def all_intermediates(A,B):
    """Both colours in every intermediate voxel mask are connected and wind."""
    edited = np.argwhere(A^B)
    L = len(A)
    for phase in (A&B,~(A|B)):
        count = connected(phase)
        hit = np.zeros(len(edited),dtype=bool)
        for axis in range(3):
            for sign in (-1,1):
                z = edited.copy()
                z[:,axis] += sign
                hit |= phase[tuple((z%L).T)]
        assert hit.all(), ("unattached edits", edited[~hit][:6])
        print("    common phase:", int(phase.sum()),"sites;",count,"open-box pieces; all edits adjacent")

def tv(A,B,offsets):
    L = len(A)
    edit = np.argwhere(A^B)
    roots = (edit[:,None,:]-np.asarray(offsets)[None,:,:])%L
    roots = np.unique(roots.reshape(-1,3),axis=0)
    def hist(mask):
        words = np.zeros(len(roots),np.int32)
        for h in offsets:
            words = 2*words + mask[tuple(((roots+h)%L).T)]
        return Counter(map(int, words))
    return Q(sum((hist(A)-hist(B)).values()), L**3)

def check_stats(A,B,r):
    corners = list(product((0,r),repeat=3))
    for offsets in (corners[1:7],corners):
        d = tv(A,B,offsets)
        bound = Q(len(offsets)*int((A^B).sum()),A.size)
        assert d==bound
        print(f"    D{len(offsets)} = {d}")

def midpoint(A,B):
    assert len(A)==256
    h = 128
    # From B restore the two mixed orbits and withdraw one compensation orbit.
    C = B.copy()
    toggle(C,[(16,48,h),(16,80,h)],True,False)
    toggle(C,[(3,44,95)],False,True)
    cube_symmetry(C)
    assert int(C.sum())==C.size//2
    assert int((C^B).sum())==int((C^A).sum())==96
    assert not ((C^B)&(C^A)).any()
    P = [p for p in centres(256) if 16 in map(abs,p) and abs(p[0])!=abs(p[1])]
    assert len(P)==16 and not (tubes(256,P)[0]&~C).any()
    assert digest(C)=="0b4f5610f1a5bb8ff6564b1337efea826d3e588f2e56af096a7882a9b9680ed1"
    print("    C:",digest(C))
    check_stats(A,C,2)
    check_stats(C,B,2)
    # Enumerate the sizes of *all* complete signed-permutation edit orbits.
    def groups(W):
        remaining = set(map(tuple,np.argwhere(W)))
        sizes = []
        while remaining:
            g = orbit(256,*next(iter(remaining)))
            assert g<=remaining
            remaining -= g
            sizes.append(len(g))
        return sorted(sizes)
    up,down = groups(A&~B),groups(B&~A)
    assert up==[12,12,24,24,24] and down==[48,48]
    choices = lambda s: sum(sum(t)==48 for r in range(len(s)+1) for t in combinations(s,r))
    assert choices(up)*choices(down)==12
    print("    balanced midpoints:",comb(96,48)**2,"of which 12 have full cubic symmetry")
    return C

def small_edit(B):
    L = 256
    V = B.copy()
    toggle(V,[(16,16,128)],True,False)
    toggle(V,[(0,89,89)],False,True)
    assert V.sum()==V.size//2 and (V^B).sum()==24
    cube_symmetry(V)
    all_intermediates(V,B)
    assert not (tubes(L,list(product((-16,16),repeat=2)))[0]&~V).any()
    assert digest(V)=="aefd7de612f5b0fd21ec7c685e0b22ebaeb65a959bbb74a25817d56dce4a3a9e"
    print("    V:", digest(V), "D8 <=", Q(8*24,L**3))
    return V

def log_ceiling_check(x,upper):
    """Independent rational upper bound using log(y)=2 atanh((y-1)/(y+1))."""
    def log_bound(y):
        z = (y-1)/(y+1)
        assert 0<=z<=Q(1,3)
        s = sum(z**k/k for k in range(1,20,2))
        return 2*(s+z**21/(21*(1-z*z)))
    x = Q(x)
    power = 0
    while x>=2:
        x /= 2
        power += 1
    assert power*log_bound(Q(2))+log_bound(x)<upper
    return Q(upper)

def union_area(P,u):
    """Square union by a rational sweep of the actual cross sections."""
    xs = sorted({x+s*u for x,y in P for s in (-1,1)})
    area = 0
    for a,b in zip(xs,xs[1:]):
        intervals = sorted((y-u,y+u) for x,y in P if a>=x-u and b<=x+u)
        right = -1000
        for lo,hi in intervals:
            area += (b-a)*max(0,hi-max(lo,right))
            right = max(right,hi)
    return area

def fields(L,family):
    Z,m,n,T = spec(L,family)
    R = T[0]//n
    d = L//2-R-HALF
    P = centres(L)
    M = len(P)
    r = radii(L)+HALF
    # A one-channel axial, expanding and broad parts, respectively.
    resistance = 1 + Q(5,6)*(2-1/r)+(L-2*r)/(4*r*r)
    assert max(max(abs(x),abs(y)) for x,y in P) + d+1 < L//2
    # Independent assembly by F' = a*u+b, using rational square-union checks.
    if L==128:
        pieces = [(3*HALF,d+1,8*M,0, Q(10,3) if family==1 else Q(3))]
    else:
        pieces = [(3*HALF,Q(16),8*M,0,Q(7,2)),
                  (Q(16),d+1,8,640, Q(7,10) if family==1 else Q(4,5))]
    I = union_area(P,3*HALF)
    assert I==9*M
    for lo,hi,a,b,ell in pieces:
        for u in (lo, (lo+hi)/2, hi):
            assert union_area(P,u)-union_area(P,lo) == a*(u*u-lo*lo)/2+b*(u-lo)
        I += Q(2,3)*(a*(hi-lo)+(a+b)*log_ceiling_check((hi-1)/(lo-1),ell))
    I += (L**2-union_area(P,d+1))/(2*d)
    D = None
    if family==2:
        D = L//2-Z-9*HALF
        w = 19*HALF
        alpha = (D-w)/Z
        assert alpha>1 and w<=d
        assert min(max(abs(x),abs(y)) for x,y in P)-Z-HALF-1>=w
        log = log_ceiling_check(D/w, Q(17,10) if L==128 else Q(13,5))
        I += 1/(2*D) + 4*(1+alpha**2/3)*((D+alpha/2)*log-(D-w))/alpha**2
    expected = {(128,1):Q(325,48),(256,1):Q(3621529,226560),
                (128,2):Q(19598271851,2209374720),(256,2):Q(334223181579,19522859200)}
    assert I/L==expected[L,family]
    return L*resistance, I/L, D

def mixed(w,b,g):
    """Evaluate the quadratic at its critical point without determinant shorthand."""
    assert w>g and b>g
    t = (b-g)/(w+b-2*g)
    assert 0<t<1
    return w*t*t+2*g*t*(1-t)+b*(1-t)**2

def bounds(L,field,c,m):
    h,beta,D = field
    p = Q(1)
    if D is not None:
        beta += (c-1)/(2*D*L)
        p += Q(c-1,L**2)
    b = (1+c)*HALF
    return 1/mixed(h/m,b,Q(1)), mixed(beta,b,p)/c

def numbers(L,family):
    field = fields(L,family)
    print("    L*R, beta0, D:",*field)
    floors = {
       (1,128): [(500,"1.16",".00213"), (1000,"2",".00676"),
                 (10000,"17.3",".01103"), (10**6,"1700",".01151")],
       (1,256): [(500,"1.44",".01346"), (1000,"2.69",".02635"),
                 (10000,"25.2",".03865"), (10**6,"2506",".04004")],
       (2,128): [(1000,"1.52",".00464"), (10000,"12.17",".01074"),
                 (10**5,"70",".01137"), (10**6,"135",".01143")],
       (2,256): [(1000,"2.51",".02527"), (10000,"23.35",".03852"),
                 (10**5,"213",".03989"), (10**6,"1192",".04003")]}
    for c,ratio,gap in floors[family,L]:
        x,y = bounds(L,field,c,len(centres(L)))
        assert x>Q(ratio)*y and x-y>Q(gap)
        print(f"    c={c:7d} ratio >{ratio}, gap >{gap}, raw endpoints {x} {y}")
        if (family,L)==(2,256):
            if c==10**6:
                assert x/y>Q("34.52")**2
                assert (x-y)/(x+y) > Q("0.9983")
            for m,name in ((16,"C"),(4,"V")):
                z,t = bounds(L,field,c,m)
                assert t==y
                print(f"      {name}/B lower (decimal display only): {float(z/y):.9f}, exact K_{name} >= {z}")
                if c==10**6:
                    assert z>y*{16:596,4:149}[m]
                    assert z=={16:Q(441042709,22016021134),4:Q(441174805,88064087182)}[m]
    return field

def main():
    for family in (1,2):
        for L in (128,256):
            print("Family",family,"L",L)
            A,B = build(L,family)
            print("    A:",digest(A),"\n    B:",digest(B))
            check_stats(A,B,family)
            if family==2:
                all_intermediates(A,B)
                if L==256:
                    midpoint(A,B)
                    small_edit(B)
            numbers(L,family)
    print("PASS: cubic checks (not a formal proof of the continuum argument)")

if __name__=="__main__":
    main()
