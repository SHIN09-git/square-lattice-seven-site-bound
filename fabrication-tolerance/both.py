"""G240 simultaneous tolerance. Deterministic, with optional seeded wall examples."""
import sys, hashlib
from pathlib import Path
from random import Random
from edge import F, np, L, N, size, geometry, trial_upper
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"percolating-gates"))
from check import pair, classify

P=pair(240)
digests=("2d01f9b916749bcd4a41db103619965b073f4f4b3be80706b24330d8310d6069",
         "bd979ffabdb6b1ad8007d1af1a3bfe954beab22a2e342a6e8e241bd7966dcc9f")
for M,b,s in zip(P,(1,239),digests):
    assert hashlib.sha256(M.astype("u1").tobytes()).hexdigest()==s
    assert M.sum()==L*L//2 and M.shape==(L,L)
    assert np.array_equal(M,np.rot90(M)) and np.array_equal(M,M.T)
    assert M[b,:].all() and M[:,b].all()
    assert np.array_equal(np.flatnonzero(M[:N,511]),[b])
    assert M[b,510] and not M[b+1,511] and not M[b-1,511]
    assert M[0:135,256:386].all() and not M[135:239,256:386].any()
assert (P[0]^P[1]).sum()==16
fold=np.minimum(np.arange(L),L-1-np.arange(L))

def wall(M,offset):
    """One offset per unit-height strip; transpose, reflect on the full torus."""
    J=M[:N,:N].copy()
    d=np.asarray(offset,dtype=np.int64)
    assert d.shape==(128,) and np.max(np.abs(d))<=100
    V=np.arange(35,235)[:,None]<(135+d[None,:])
    J[35:235,256:384]=V
    J[256:384,35:235]=V.T
    T=J[fold[:,None],fold[None,:]]
    assert int(T.sum())-int(M.sum())==8*int(d.sum())
    return T

def profile(w):
    return (wall(P[0],[-w]*128),wall(P[1],[w]*128))

# w, h, phase contrast, A lower, B upper, ratio lower, refinement
ROWS=[
    (0, "1/12000",10**6, ".14", ".0038", "37",4),
    (0, "3/8",10**6, ".069", ".00653", "10.6",4),
    (100, "0",10**6, ".089", ".00378", "23.8",4),
    (100, "1/4",10**5, ".0735", ".00728", "10.1",4),
    (100, "1/4",10**6, ".0733", ".00561", "13.1",4),
]
def checks():
    for w,hs,D,a,b,r,g in ROWS:
        h=F(hs)
        ds,(Ap,Ac,Bp,Bc)=geometry(h,profile(w))
        if w==0 and h==F(1,12000):
            m=size(ds,(Ap&Bc)|(Ac&Bp),h.denominator)
            assert m==F(78323999,4500000) and 6*m/L**2<F(1,10000)
        # Uniformly rescale the entire domain by sum(mult) in both axes.
        d=np.diff(np.arange(g//2+1,dtype=np.int64)**3)
        ds=(ds[:,None]*np.r_[d,d[::-1]]).ravel()
        def bound(H):return trial_upper(ds,H.repeat(g,0).repeat(g,1),D)
        lower,upper=F(1,D)/bound(Ac),bound(Bp)
        print(f"w={w}, h={h}, D={D}, kA_lower={float(lower):.10g}, "
              f"kB_upper={float(upper):.10g}, ratio_lower={float(lower/upper):.10g}",flush=True)
        assert lower>F(a) and upper<F(b) and lower/upper>F(r)

def gates():
    """Check all 1/24-grid parameters, supplementing the all-real argument."""
    # Endpoints in units of 1/48 pixel; center relative to start of nominal gate.
    settings=[]
    for q in range(-6,3):
        for delta in range(-3,4):
            lo=2*delta-q
            hi=48+2*delta+q
            assert -12<=lo<=12 and 36<=hi<=60
            compensation=-2*q
            assert abs(compensation)<=12 and hi-lo+compensation==48
            settings.append((lo,hi,compensation))
    assert len(settings)==63
    def discrepancy(M,J):
        a,b,c=M;x,y,z=J
        # Gates have disjoint supports, compensations start from the same wall.
        return F(8*(b-a+y-x+abs(c-z)),48)
    values=[discrepancy(M,J) for M in settings for J in settings]
    assert max(values)==F(52,3)
    assert 6*max(values)/L**2==F(104,L**2)<F(1,10000)
    assert 6*F(52,3)*10000==1040000<1048576
    print("3,969 gate-width/offset pairs checked; D6 cap for full family =",F(104,L**2))

def samples():
    for seed in [0,1701,20261217]:
        rng=Random(seed)
        q=[rng.randint(-100,100) for _ in range(64)]
        d=q+[-u for u in q]
        A,B=[wall(M,d) for M in P]
        assert (A^B).sum()==16
        for M,b,O in zip((A,B),(1,239),P):
            assert np.array_equal(M,np.rot90(M)) and np.array_equal(M,M.T)
            assert M.sum()==L**2//2 and M[b,:].all() and M[:,b].all()
            assert len(classify(M))==1 and len(classify(~M))==3
            assert int((M^O).sum())==8*sum(map(abs,d))
        print("coupled wall seed",seed,"edited cells per mask",int((A^P[0]).sum()))
    for signed in [-100,100]:
        C=wall(P[0],[signed]*64+[-signed]*64)
        assert (C^P[0]).sum()==102400
    # h=1 collapse: B is an allowed change of A, pointwise within one-pixel band.
    for M in (P[0],~P[0]):
        cover=np.logical_or.reduce([np.roll(M,(i,j),(0,1))
                                     for i in (-1,0,1) for j in (-1,0,1)])
        assert not ((P[0]^P[1])&~cover).any()
    print("h=1: both may be B, still straight-through and balanced but ratio 1.")

if __name__=="__main__":
    checks()
    gates()
    samples()
    print("All exact inequalities passed; displayed decimals are rounded.")
