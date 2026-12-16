#!/usr/bin/env python3
"""Independent secondary checks for selected planar and perturbation claims.

The pinned solver is used ONLY to propose integer nodal values. This file
checks the geometry, winding, windows, arithmetic and trial energies anew.
Run audit_planar.py --baseline /path/to/checkout-at-d3fc23a1 ; no -O.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from fractions import Fraction as Q
from hashlib import sha1, sha256
from itertools import product
from math import comb
import importlib.util
import json
import numpy as np
from scipy import ndimage

if not __debug__:
    raise SystemExit("Assertions required.")
L = 1024
N = L//2
Q0 = 1<<26

def verified_inputs(root):
    path = Path(__file__).with_name("BASELINE.txt")
    for line in path.read_text().splitlines():
        sha,name = line.split()
        data = (root/name).read_bytes()
        assert sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==sha, name
    print("Pinned input Git object IDs verified:",len(path.read_text().splitlines()))
    p = root/"finite-noise-gates"/"verify.py"
    spec = importlib.util.spec_from_file_location("pinned_proposal",p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.trial

def unfold(H):
    return np.pad(H,((0,N),(0,N)),mode="symmetric")

def d_pair(root):
    masks = json.loads((root/"finite-noise-gates"/"masks.json").read_text())["D1024"]
    def expand(M):
        idx = np.searchsorted(M['cuts'],np.arange(L),side='right')-1
        a = np.array([list(s) for s in M['bits']])=='1'
        R = a[np.ix_(idx,idx)]
        assert sha256(R.tobytes()).hexdigest()==M['sha256']
        return R
    return tuple(map(expand,masks))

def g(t):
    a,v = {240:(134,150),340:(44,40)}[t]
    x,y = np.ogrid[:N,:N]
    lanes = ((x<a)|((x==a)&(y<t+v))|(x==t-1))&(y>=t)&(y<511)
    def one(q):
        arm = lanes | ((x==q)&(y==511))
        return unfold(((x<t)&(y<t))|arm|arm.T)
    return one(1),one(t-1)

def pores(t):
    w,j,s = {308:(91,125,47),314:(84,165,43)}[t]
    T = N-t
    h = T+2
    c = h+w//2
    x,y = np.ogrid[:N,:N]
    wall = ((x>=h+1)&(x<h+w-1)&(y<511)) | (x==h-1) | (x==h+w)
    add = ((x>=h+w+2)&(x<t-1)&((x-h-w-2)+(y-t)*(t-h-w-3)<j))
    arm = (wall|add)&(y>=t)
    slit = ((x==0)&(y>=h)&(y<h+w)) | ((x<T)&((y==h)|(y==h+w-1)))
    core = (x<t)&(y<t)&~slit&~slit.T
    def one(q):
        block = arm | ((x==c)&(y==q))
        return unfold(core|block|block.T)
    return one(511),one(0),s

def snake(tag):
    if tag=='S':
        t,b,r = 230,1,229
        steps=[(354,340),(393,229),(432,418),(471,229)]
        widths=[(2,1),(3,1),(4,1),(5,2),(7,2),(10,4),(14,4),(20,7),
                (27,9),(39,14),(55,18),(77,27),(109,37),(154,54),(217,72),(218,28)]
    else:
        t,b,r = 240,4,80
        steps=[(244+2*i,238 if i%2==0 else 80) for i in range(133)]
        widths=[(5,1),(7,1),(10,1),(13,2),(18,2),(24,4),(33,4),
                (47,7),(59,131),(60,118)]
    arm = np.zeros((N,N),bool)
    arm[:t,:t] = True
    y = 511
    for width,height in widths:
        arm[:width,y-height:y] = True
        y -= height
    assert y==t
    C = arm.copy()
    C[b,-1] = True
    previous = 0
    for y,x in steps:
        arm[r,previous:y+1] = True
        arm[min(x,r):max(x,r)+1,y] = True
        previous,r = y,x
    arm[r,previous:511] = True
    A,B = arm.copy(),arm.copy()
    A[b,-1] = B[r,-1] = True
    return tuple(unfold(H|H.T) for H in (A,B,C))

def topology(M,cut):
    """Check high connectivity and winding; clip 3-by-3 lifted pores."""
    assert M.sum()==L*L//2 and np.array_equal(M,M[::-1]) and np.array_equal(M,M.T)
    H,highest = ndimage.label(M)
    groups = {k:{k} for k in range(1,highest+1)}
    for J in (H,H.T):
        for i,j in zip(J[0],J[-1]):
            if i*j:
                joined = groups[i]|groups[j]
                for a in joined: groups[a] = joined
    assert len(groups[1])==highest
    if cut:
        # Two paths in disjoint x-halves with coordinate-matched endpoints.
        # Closing them across the tile seam gives two disjoint y loops.
        # Exactly two mid-seam edges cut them and all other y windings.
        for W in (M,M.T):
            for half in (W[:N],W[N:]):
                P,_ = ndimage.label(half)
                assert ((P[:,0]!=0)&(P[:,0]==P[:,-1])).any()
            assert (W[:,N-1]&W[:,N]).sum()==2
    else:
        assert len(np.flatnonzero(M.all(0)))>=1
    tile = np.tile(~M,(3,3))
    labels,count = ndimage.label(tile)
    # Any lifted pore meeting the central tile must close inside the large box.
    ids = set(np.unique(labels[L:2*L,L:2*L]))-{0}
    assert ids.isdisjoint(set(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1]])))
    objects = ndimage.find_objects(labels)
    seen = set()
    all_shapes = []
    for i in sorted(ids):
        sl = objects[i-1]
        pore = labels[sl]==i
        coords = np.argwhere(pore)
        pt = tuple((coords[0]+[r.start for r in sl])%L)
        if pt in seen: continue
        seen.add(pt)
        # Equality is byte-wise after translating the bounding box, no digest.
        all_shapes.append((int(pore.sum()),pore.shape,np.packbits(pore).tobytes()))
    assert sum(i[0] for i in all_shapes)==L*L//2
    return sorted(all_shapes)

def runs(M):
    counts = Counter()
    for row in M:
        # Include the full-length cyclic run exactly once.
        xx = np.flatnonzero(row!=np.roll(row,1))
        if len(xx):
            lengths = np.diff(np.r_[xx,xx[0]+L])
            counts.update(zip(map(bool,row[xx]),map(int,lengths)))
        else:
            counts[bool(row[0]),L] += 1
    return counts

def windows(A,B,s):
    # Cancel unchanged origins; compare the rest as exact packed words.
    starts = set()
    for x,y in np.argwhere(A^B).tolist():
        starts.update(((x-i)%L,(y-j)%L) for i in range(s) for j in range(s))
    def hist(M):
        pad = np.pad(M,((0,s-1),(0,s-1)),mode='wrap')
        return Counter(np.packbits(pad[x:x+s,y:y+s]).tobytes() for x,y in starts)
    assert hist(A)==hist(B)
    print("    exact windows:",s,"affected origins",len(starts))

WITNESSES = {
    "G240": [(0,0),(475,952),(543,842),(304,777),(239,987),(805,908)],
    "G340": [(0,0),(225,737),(331,792),(227,784),(315,779),(381,432)],
    "H308": [(0,0),(506,69),(608,580),(93,510),(40,999),(95,508)],
    "H314": [(0,0),(428,974),(755,1002),(668,971),(816,850),(230,957)],
    "D1024": [(0,0),(164,928),(542,887),(211,724),(655,1005),(440,873)]}

def word_distance(A,B,pts):
    changes = np.argwhere(A^B)
    offsets = np.array(pts)
    roots = np.unique(((changes[:,None,:]-offsets)%L).reshape(-1,2),axis=0)
    samples = tuple(((roots[:,None,:]+offsets)%L).transpose(2,0,1))
    def hist(U):
        return Counter(map(tuple,U[samples]))
    return Q(sum((hist(A)-hist(B)).values()),L**2)

def legendre(M,D,n,trial,degree=2):
    """Fresh mesh and exact integration in shifted Legendre coordinates.
    No stiffness matrix and no quadrature from the baseline are used here.
    """
    H = M[:len(M)//2,:len(M)//2]
    assert np.array_equal(H,H.T)
    pos = np.r_[0,1+np.flatnonzero((H[:-1]!=H[1:]).any(axis=1)),len(H)]
    blocks = H[np.ix_(pos[:-1],pos[:-1])]
    dx = np.diff(pos)
    assert np.array_equal(blocks.repeat(dx,axis=0).repeat(dx,axis=1),H)
    if n==1:
        factor = [1]
    else:
        left = [(i+1)**3-i**3 for i in range(n//2)]
        factor = left + left[::-1]
    ds = np.outer(dx,factor).ravel().astype(np.int64)
    mat = blocks.repeat(n,axis=0).repeat(n,axis=1)
    V = trial(ds,mat,D,degree)
    assert V.dtype==np.int64 and V.shape==(len(ds)*degree+1,)*2
    assert (V[0]==0).all() and (V[-1]==Q0).all()
    W = V.tolist()
    weights = (15,5,3)  # 15/(2*j+1) for j=0,1,2
    def coeff(a,b,*tail):
        if degree==1:
            return (3*(a+b),3*(b-a),0)
        c, = tail
        return (a+4*b+c,3*(c-a),2*(a-2*b+c))
    total = defaultdict(int)
    for i,a in enumerate(map(int,ds)):
        for j,b in enumerate(map(int,ds)):
            u = degree*i
            v = degree*j
            U = [coeff(*row[v:v+degree+1]) for row in W[u:u+degree+1]]
            C = [coeff(*column) for column in zip(*U)]
            gx = sum(w*(s*s+3*t*t) for w,(_,s,t) in zip(weights,C))
            gy = sum(w*(s*s+3*t*t) for w,(_,s,t) in zip(weights,zip(*C)))
            total[a,b] += (b*b*gx+a*a*gy)*(D if mat[i,j] else 1)
    return sum(Q(4*z,a*b) for (a,b),z in total.items())/(15*(36*Q0)**2*D)

def report(P,D,n,trial,minimum,linear=False):
    x,y = P
    lo = Q(1,D)/legendre(~x,D,n,trial)
    hi = legendre(y,D,1 if linear else n,trial,1 if linear else 2)
    assert lo>Q(minimum)*hi
    print(f"    c={D}, ratio > {minimum}; exact bounds {lo} {hi}")

def possible_area(A,B,h):
    # For h<=1/2 split each cell into interior, shared edges and vertex tiles.
    # All labels in both masks over pixels incident to that tile must agree
    # for disagreement under independent perturbations to be impossible.
    H = A&B
    G = ~A&~B
    def count(neighbours):
        def all_one(T):
            return np.logical_and.reduce([np.roll(T,k,(0,1)) for k in neighbours])
        return int((~(all_one(H)|all_one(G))).sum())
    n0 = count([(0,0)])
    n1 = count([(0,0),(1,0)])+count([(0,0),(0,1)])
    n2 = count(list(product((0,1),repeat=2)))
    s = 2*h
    return n0*(1-s)**2+n1*s*(1-s)+n2*s*s

def perturb(A,B,gates,trial):
    h,target = ((Q(1,12000),Q(78323999,4500000)) if gates else (Q(1,6000),Q(26052001,1500000)))
    assert possible_area(A,B,h)==target and 6*target*10000<L**2
    print("    independent envelope area",target)
    if gates:
        def change(M,a):
            C = M[:N,:N].copy()
            C[35:235,256:384] = C[256:384,35:235] = a
            return unfold(C)
        A,B = change(A,False),change(B,True)
    scale = 4 if gates else 2
    def expanded(M):
        # Exactly the dilation by 1/scale, using whole subcell labels.
        return ndimage.maximum_filter(M.repeat(scale,0).repeat(scale,1),size=3,mode='wrap')
    worst = (~expanded(~A), expanded(B))
    for c,ratio in ([(10**5,"10.90"),(10**6,"14.12")] if gates else [(10**6,"5914")]):
        report(worst,c,6 if gates else 4,trial,ratio)

def iid():
    # Independent integer-binomial form. Count defects on the centre row only.
    def failure(p,spec):
        r,d,g,R,W,k,n,m = spec
        N = L-2*R
        u,v = p.numerator,p.denominator
        tail = Q(v**N - sum(comb(N,j)*u**j*(v-u)**(N-j) for j in range(26)),v**N)
        x = 2*p
        series = 4*(1+x)/(1-x)**3+4/(1-x)**2+1/(1-x)
        f = tail+2*p+N*p**3*series
        T = 2*(r+g)
        def no_clean(group_length,choices): return (1-(1-p)**group_length)**choices
        cost = 2*T+4*d+2*(R+k-r)+2*(W+d)+Q(N+2*W+100,m)
        return ((3*T-2)*p*p+2*no_clean(2*d,g)+2*no_clean(R+k-r,2*d)
               +2*no_clean(2*W,k)+comb(n,n-m+1)*f**(n-m+1)),cost
    for num,bound in enumerate(("0.9962","0.9837","0.9333"),1):
        p = Q(num,200)
        a,x = failure(p,(2,3,4,16,24,10,16,12))
        b,y = failure(p,(3,4,4,24,27,12,14,10))
        assert (x,y)==(233,285)
        assert 10**6/(x*y)>Q("15.05") and 1-2*(a+b)>Q(bound)
        print("    p",p,"success >",bound)

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,default=Path(__file__).resolve().parents[1])
    root = parser.parse_args().baseline
    trial = verified_inputs(root)
    for tag in ("G240","G340","H308","H314","S","Z","D1024"):
        if tag.startswith("G"):
            A,B = g(int(tag[1:]))
        elif tag.startswith("H"):
            A,B,s = pores(int(tag[1:]))
        elif tag=="D1024":
            A,B = d_pair(root)
        else:
            A,B,C = snake(tag)
            assert not (C&~A).any()
        a_sha,b_sha = (sha256(U.tobytes()).hexdigest() for U in (A,B))
        print(tag,a_sha,b_sha)
        if tag!="D1024":
            filename = {"G":"check.py","H":"pore_exchange.py","S":"serpentine.py","Z":"serpentine.py"}[tag[0]]
            source = (root/"percolating-gates"/filename).read_text()
            assert a_sha in source and b_sha in source
        assert (A^B).sum()==16 and A.sum()==B.sum()==L**2//2
        if tag in WITNESSES:
            assert word_distance(A,B,WITNESSES[tag])==Q(96,L*L)
        if tag!="D1024":
            shapes = [topology(X,not tag.startswith("H")) for X in (A,B)]
            if tag.startswith("H"):
                assert shapes[0]==shapes[1] and len(shapes[0])==15
                assert np.array_equal(A.all(0),B.all(0)) and A.all(0).sum()==4
                for U,V in ((A,B),(A.T,B.T)):
                    assert runs(U)==runs(V)
                windows(A,B,s)
                report((A,B),10**5,6,trial,"10.50" if tag=="H314" else "9.799")
                report((A,B),10**6,6,trial,"12.33" if tag=="H314" else "11.619")
                if tag=="H314":
                    report((A,B),10**5,8,trial,"10.64")
            else:
                assert all(len(sh)==3 for sh in shapes)
        if tag=="S": report((A,B),1000,2,trial,"10.15")
        if tag=="Z": report((C,B),10**6,4,trial,"1564",True)
        if tag=="G240":
            report((A,B),10**6,4,trial,"37.22")
            perturb(A,B,True,trial)
        if tag=="G340": report((A,B),10**4,4,trial,"10.41")
        if tag=="D1024":
            report((A,B),10**6,4,trial,"10570")
            perturb(A,B,False,trial)
    iid()
    print("PASS: selected planar and perturbation checks")

if __name__=="__main__":
    main()
