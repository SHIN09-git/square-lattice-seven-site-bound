"""D1024 i.i.d. full-grid defects: exact probability and routing inequalities."""
from math import comb
from fractions import Fraction as F
from edge import A, B, L, np
import argparse
if not __debug__: raise SystemExit("Run without -O")
# r, d, g, R, W, k, missing central halfwidth, track count n, selected m
SPECS=((2,3,4,16,24,10,0,16,12),
       (3,4,4,24,27,12,6,14,10))
M=25

def canonical(grid,b,swap):
    # t=0 on central seam, u=0 on one of two adjacent centre lines.
    return np.roll(grid.T if swap else grid,(L//2*(1-b),L//2*b),(0,1))

def lanes(b):
    r,d,g,R,W,k,h,n,m=SPECS[b]
    centers=list(range(-W+1,-h,3))+list(range(h+1,W,3))
    assert len(centers)==n
    covered=[j+i for j in centers for i in (-1,0,1)]
    assert covered==list(range(-W,-h))+list(range(h,W))
    return centers

def geometry(b):
    r,d,g,R,W,k,h,n,m=SPECS[b]
    assert r+g<R and R+k<L//2-W and 1<=m<=n
    for swap in (False,True):
        C=canonical((A,~B)[b],b,swap)
        def check(t,u):
            assert C[np.ix_(list(t),list(u))].all()
        check(range(-r-g,r+g),(-1,0))
        for s in (-1,1):
            def side(l,h):
                return range(l,h) if s==1 else range(-h,-l)
            check(side(r,R+k),range(-d,d))
            check(side(R,R+k),range(-W,W))
        for j in lanes(b):
            check(range(R,L-R),range(j-1,j+2))

def exact(b,p):
    r,d,g,R,W,k,h,n,m=SPECS[b]
    N=L-2*R; T=2*(r+g)
    assert F(0)<p<F(1,2)
    q=1-p;x=2*p
    tail=1-sum(comb(N,j)*p**j*q**(N-j) for j in range(M+1))
    failtrack=2*p+N*p**3*(9-2*x+x*x)/(1-x)**3+tail
    assert 0<failtrack<1
    terms=((3*T-2)*p*p,
           2*(1-q**(2*d))**g,
           2*(1-q**(R+k-r))**(2*d),
           2*(1-q**(2*W))**k,
           comb(n,n-m+1)*failtrack**(n-m+1))
    cost=2*T+4*d+2*(R+k-r)+2*(W+d)+F(N+2*W+4*M,m)
    assert cost==(233,285)[b]
    return sum(terms),cost

# Optional constructive cross-check. One edge height for every cut t -> t+1.
def track(C,b,j):
    r,d,g,R,W,k,h,n,m=SPECS[b]
    bad=list(np.flatnonzero(~C[R:L-R,j])+R)
    if len(bad)>M or not C[R,j] or not C[L-R-1,j]: return
    groups=[]
    for t in bad:
        if not groups or t>groups[-1][-1]+2: groups.append([t])
        else: groups[-1].append(t)
    edge=np.full(L,j,dtype=int)
    for group in groups:
        a=group[0]-1;z=group[-1]+1
        y=next((u for u in (j-1,j+1) if C[a:z+1,u].all()),None)
        if y is None: return
        edge[a:z]=y
    return edge

def route(C,b):
    r,d,g,R,W,k,h,n,m=SPECS[b]
    T=2*(r+g)
    def cleanbar(cols,y):
        return next((t for t in cols if C[t,np.arange(-y,y)].all()),None)
    i0=cleanbar(range(-r-g,-r),d);i1=cleanbar(range(r,r+g),d)
    o0=cleanbar(range(-R-k,-R),W);o1=cleanbar(range(R,R+k),W)
    y0=next((j for j in range(-d,d) if C[-R-k:-r,j].all()),None)
    y1=next((j for j in range(-d,d) if C[r:R+k,j].all()),None)
    if None in (i0,i1,o0,o1,y0,y1): return
    common=[]
    for t in range(i0,i1):
        row=next((j for j in (-1,0) if C[t,j] and C[t+1,j]),None)
        if row is None: return
        common.append(row)
    picks=[e for j in lanes(b) if (e:=track(C,b,j)) is not None]
    if len(picks)<m: return
    hits=np.zeros((L,2*W),dtype=np.int32)
    for e in picks[:m]:
        e[o0:i0]=y0
        e[np.arange(i0,i1)]=common
        e[i1:o1]=y1
        v=np.roll(e,1)
        assert abs(v-e).sum()<=2*T+4*d+2*(W+d)+2*M
        assert -W<=e.min()<=e.max()<W
        for t in range(L):
            for u in range(min(e[t],v[t]),max(e[t],v[t])+1):
                assert C[t,u]
                hits[t,u+W]+=1
    # Average current: in each pixel each carrier contributes magnitude <=1/m.
    # Double possible overlap zone to cover any direction.
    total=int((hits**2).sum()+(hits[L//2-W:L//2+W]**2).sum())
    bound=F(total,m*m)
    assert bound<=(233,285)[b]
    return bound

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--examples",action="store_true",help="exercise explicit routes; not used in the probability proof")
    args=ap.parse_args()
    for b in range(2): geometry(b)
    for p,target in [(F(1,200),".9962"),(F(1,100),".9837"),(F(3,200),".9333")]:
        (a,c),(b,d)=[exact(b,p) for b in range(2)]
        success=1-2*a-2*b
        assert success>F(target) and F(10**6,c*d)>F("15.05")
        print("p",p,"failure caps per direction (rounded)",float(a),float(b),
              "joint success strictly above",target,"ratio cap from below",F(10**6,c*d))
    if args.examples:
        for seed in [0,1,20261217]:
            same=np.random.default_rng(seed).random((L,L))<.01
            costs=[]
            for b in range(2):
                for swap in (False,True):
                    # Disregard favourable flips too.
                    C=canonical((A,~B)[b]&~same,b,swap)
                    costs.append(route(C,b))
            print("seed",seed,"synchronous flips",int(same.sum()),"route costs",costs)
            if seed==0: assert all(c is not None for c in costs)
    print("Exact probability and cost thresholds passed.")

if __name__=="__main__": main()
