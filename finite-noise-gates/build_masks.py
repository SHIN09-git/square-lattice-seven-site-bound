"""Optional geometric reconstruction of the frozen masks; deterministic, no seeds."""
import numpy as np, json, hashlib
from pathlib import Path
def map2(L,typ=0):
    assert typ in (2,4)
    N=L//2; C=N//2
    M=np.zeros((N,N),dtype=bool)
    M[:C,:C]=1
    p=np.arange(C)
    if typ<4:
        w=np.ravel([[1,1]]+[[2**k,2**k] for k in range((C//2).bit_length()-1)])
        assert w.sum()==C
        r=np.repeat(np.arange(len(w)),w)
        a=r[:,None];b=r[None,:]
        tie=(r%2==0)
        box=(a<b) | ((a==b)&tie[:,None])
        M[p[:,None],N-1-p[None,:]]=box
        M[N-1-p[None,:],p[:,None]]=box
    else:
        M[:,:]=0
        v=typ-3
        assert 1<=v<N//8
        S=N-v;target=N*N//2-2*v
        a=max(i for i in range(S) if 2*S*i-i*i<=target)
        rem=target-(2*S*a-a*a)
        M[:a,:S]=M[:S,:a]=True
        M[0,S:]=M[S:,0]=True
        if rem%2:M[a,a]=1
        M[a+1:a+1+rem//2,a]=M[a,a+1:a+1+rem//2]=True
    B=M.copy()
    B[0,N-1]=B[N-1,0]=False
    B[N-3,N-3]=B[N-6,N-6]=True
    idx=np.minimum(np.arange(L),L-1-np.arange(L))
    A,B=[m[idx[:,None],idx[None,:]] for m in (M,B)]
    for U in (A,B):assert U.sum()==L**2//2 and (U==np.rot90(U)).all()
    assert (A!=B).sum()==16
    return A,B

def design(L,r=1,off=4,w=0):
    N=L//2; C=N//2
    assert off>=r+2 and w>=0
    h=N*N//2-1
    b=off+1
    if w>=100:
        d=w-100; widths=[b+2**((j+1).bit_length()-1)-1 for j in range(d)]
    else:
        d=w; widths=[b]*d
    t=C-d
    def count(a):return 2*(2*a+1)*(2*t-1)-(2*a+1)**2+2-4*(2*r+1)+4*sum(2*min(a,v)+1 for v in widths)
    a=max(i for i in range(t) if count(i)<=h)
    assert a>=off+2
    coord=np.arange(N)
    idx=np.minimum(coord,N-coord)
    x=idx[:,None];y=idx[None,:]
    T=(x<=a)&(y<t)
    for j,v in enumerate(widths):T|=(x<=min(v,a))&(y==C-1-j)
    T=T|T.T
    T[C,0]=T[0,C]=True
    cut=((x==C-1)&(y<=r))
    T[cut|cut.T]=False
    assert T.sum()==count(a)
    chunks=(h-count(a))//4
    z=np.arange(a+2,t)
    for j in z[:chunks//2]:
        for i in (j,-j):
            T[a+1,i]=T[-a-1,i]=T[i,a+1]=T[i,-a-1]=True
    if chunks%2:
        for u in (a+1,-a-1):
            for v in (a+1,-a-1):T[u,v]=True
    assert T.sum()==h and np.array_equal(T,np.roll(np.rot90(T),1,0))
    A=np.tile(T,(2,2));B=A.copy()
    for M,q in ((A,0),(B,C)):
        i,j=C,off
        for _ in range(4):
            assert not M[i,j]
            M[i,j]=True
            i,j=(2*q-j)%L,i
        assert M.sum()==L*L//2 and np.array_equal(M,np.roll(np.rot90(M),2*q+1,0))
    assert np.array_equal(A.reshape(2,N,2,N).sum(axis=(0,2)),B.reshape(2,N,2,N).sum(axis=(0,2)))
    return A,B,T


def pack(M):
    L=len(M)
    jumps=np.union1d(np.flatnonzero(np.any(M[1:,:]!=M[:-1,:],axis=1)),np.flatnonzero(np.any(M[:,1:]!=M[:,:-1],axis=0)))+1
    pos=np.r_[0,jumps,L]
    m=M[pos[:-1,None],pos[None,:-1]]
    return {"cuts":pos.tolist(), "bits":["".join(str(int(t)) for t in row) for row in m],
            "sha256":hashlib.sha256(M.astype("u1").tobytes()).hexdigest()}

def cases():
    return {"R512":design(512,1,4,0)[:2], "T512":design(512,1,3,132)[:2],
            "D1024":map2(1024,2), "X1024":map2(1024,4)}
if __name__=="__main__":
    doc={name:[pack(M) for M in E] for name,E in cases().items()}
    f=Path(__file__).with_name("masks.json")
    if not f.exists():f.write_text(json.dumps(doc,indent=1)+"\n")
    assert json.loads(f.read_text())==doc
    print("All four mask pairs match masks.json.")
