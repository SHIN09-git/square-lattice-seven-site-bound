"""D1024: exact interval geometry, variational certificates and a full-pixel failure."""
import sys, json
from fractions import Fraction as F
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"finite-noise-gates"))
import verify as v
import numpy as np
if not __debug__: raise SystemExit("Enable assertions")
N=512
L=2*N
doc=json.loads(Path(v.__file__).with_name("masks.json").read_text())["D1024"]
A,B=map(v.unpack,doc)
assert [d["sha256"] for d in doc]==[
    "3f0fa3cc6dca21fe40efd546f906eddaadcad7d5b3e408ae366de07e63a1e287",
    "6bdad8d681b64c70aa79f1737030d972fe5ee7db74e9007c6cfb437ff2bf8da9"]
assert v.mask_checks("D1024",(A,B))==96
assert A[0].all() and not B[N-1].any()

def geometry(h, pair=(A,B)):
    """Quarter-domain L-infinity dilations, modulo measure-zero edges.
    Folded coordinates in [0,512]; all geometric coordinates are integers / n.
    """
    assert 0<=h<=1
    t,n=h.numerator,h.denominator
    assert n<=100000
    base={0,N}
    for M in pair:
        assert M.dtype==bool and M.shape==(L,L)
        assert np.array_equal(M,M.T) and np.array_equal(M,M[::-1])
        base.update(1+np.flatnonzero(np.any(M[:N-1]!=M[1:N],axis=1)))
    p=np.array(sorted(base),dtype=np.int64)
    cuts=np.unique(np.clip(np.r_[p*n-t,p*n+t,0,N*n],0,N*n))
    # Every mesh interval intersects the dilate of an original block fully or not at all.
    C=(cuts[:-1,None]<n*p[None,1:]+t)&(n*p[None,:-1]-t<cuts[1:,None])
    assert np.all(C==((cuts[1:,None]<=n*p[None,1:]+t)&(n*p[None,:-1]-t<=cuts[:-1,None])))
    dil=[]
    for M in pair:
        R=M[p[:-1,None],p[None,:-1]]
        assert np.array_equal(R.repeat(np.diff(p),0).repeat(np.diff(p),1),M[:N,:N])
        for T in (R,~R):
            U=C@T@C.T
            assert U.dtype==bool and np.array_equal(U,U.T)
            dil.append(U)
    ds=np.diff(cuts)
    assert ds.min()>0 and ds.sum()==N*n
    return ds,dil

def size(ds,H,n):
    return F(4*int(ds@H@ds),n*n)

def trial_upper(ds,H,D):
    V=v.trial(ds,H,D)
    assert V.shape==(2*len(ds)+1,)*2 and V.dtype==np.int64
    assert abs(int(V.min()))<4*(1<<26) and abs(int(V.max()))<4*(1<<26)
    assert (V[0]==0).all() and (V[-1]==1<<26).all()
    U=v.exact(ds,H,D,2,V)
    assert U==v.boole(ds,H,D,V)
    return U

# h, phase contrast, A lower bound, B upper bound, ratio lower bound.
ROWS=[
 ("1/6000",10**6,"0.100","0.00000998","10000"),
 ("1/2",100,"0.110","0.09","1.23"),
 ("1/2",10**4,"0.073","0.00129","57"),
 ("1/2",10**6,"0.074","0.0000128","5790"),
 ("7/8",10**4,"0.030","0.00265","11"),
 ("7/8",10**6,"0.030","0.0000266","1165"),
 ("99/100",10**6,"0.0031","0.00022","14.88"),
]

def collapse():
    # At one pixel D4-symmetric equal-fraction coincidence is possible.
    M=A&B
    edits=np.zeros_like(A)
    edits[192,301]=True
    for _ in range(4):
        edits|=np.rot90(edits)
    edits|=edits.T.copy()
    assert edits.sum()==8 and not (edits&M).any()
    M|=edits
    assert M.sum()==L**2//2
    assert np.array_equal(M,M.T) and np.array_equal(M,np.rot90(M))
    for U in (A,B):
        assert (M^U).sum()==16
        for H in (U,~U):
            outer=np.logical_or.reduce([np.roll(H,(i,j),(0,1))
                        for i in (-1,0,1) for j in (-1,0,1)])
            assert not ((M^U)&~outer).any()
    print("h=1: common balanced D4 mask, 16 edits each; ratio=1.")

def main():
    for hs,D,a,b,r in ROWS:
        h=F(hs)
        ds,(Ap,Ac,Bp,Bc)=geometry(h)
        assert (Ap|Ac).all() and (Bp|Bc).all()
        possible=size(ds,(Ap&Bc)|(Ac&Bp),h.denominator)
        tv=6*possible/L**2
        worst_area_delta=size(ds,Bp,h.denominator)-size(ds,~Ac,h.denominator)
        if h==F(1,6000): assert tv<F(1,10000)
        if h==F(1,2): assert worst_area_delta==4114
        lo=F(1,D)/trial_upper(ds,Ac,D)
        hi=trial_upper(ds,Bp,D)
        print(f"h={h}, D={D}, kA_lower={float(lo):.11g} kB_upper={float(hi):.11g} "
              f"ratio_lower={float(lo/hi):.10g}  possible disagreement area={possible}  TV cap={tv}",
              flush=True)
        assert lo>F(a) and hi<F(b) and lo/hi>F(r)
    collapse()
    print("Exact checks passed. Displayed numbers are rounded; use ROWS for strict thresholds.")

if __name__=="__main__": main()
