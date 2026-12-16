"""Two equal-area gate pairs with direct conducting lines in both directions."""
import argparse
import hashlib
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'finite-noise-gates'))
from verify import F, mesh, trial, exact, boole, show_png, np
if not __debug__:raise SystemExit("Do not disable assertions.")

def pair(t):
    assert t in (240,340)
    a,v=divmod((512**2//2-t*t-2)//2,511-t)
    a-=1
    assert 1<a<t-2
    M=np.zeros((512,512),dtype=bool)
    M[:t,:t]=1
    M[:a,t:511]=1
    M[a,t:t+v]=1
    M[t-1,t:511]=1
    M=M|M.T
    idx=np.minimum(np.arange(1024),1023-np.arange(1024))
    out=[]
    for b in (1,t-1):
        U=M.copy()
        U[b,511]=U[511,b]=1
        out.append(U[idx[:,None],idx[None,:]])
    return tuple(out)
def classify(M):
    # start from exact axis-aligned rectangular cover, then lift coordinates in compressed graph
    L=len(M)
    jump=np.r_[0,np.flatnonzero(np.any(M[1:]!=M[:-1],axis=1))+1,L]
    ids=jump[:-1]
    lens=np.diff(jump)
    K=M[ids[:,None],ids[None,:]]
    assert np.array_equal(K.repeat(lens,0).repeat(lens,1),M)
    n=len(ids)
    seen={}
    out=[]
    for i,j in zip(*np.nonzero(K)):
        if (i,j) in seen:continue
        seen[i,j]=(0,0)
        todo=[(i,j)]
        vectors=set()
        area=0
        while todo:
            x,y=todo.pop()
            a,b=seen[x,y]
            area+=int(lens[x])*int(lens[y])
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
                p,u=divmod(x+dx,n)
                q,v=divmod(y+dy,n)
                if not K[u,v]:continue
                if (u,v) in seen:
                    c,d=seen[u,v]
                    if (a+p,b+q)!=(c,d):vectors.add((a+p-c,b+q-d))
                else:
                    todo.append((u,v));seen[u,v]=(a+p,b+q)
        out.append((area,sorted((int(x),int(y)) for x,y in vectors)))
    return sorted(out)

DIGESTS={
    240:('2d01f9b916749bcd4a41db103619965b073f4f4b3be80706b24330d8310d6069',
         'bd979ffabdb6b1ad8007d1af1a3bfe954beab22a2e342a6e8e241bd7966dcc9f'),
    340:('439d47fc63f4da7365e3c14188e9d049b54702d4217335bcdc1bff3559fa6e1f',
         'e29fc0b34aa8e539d9812df6062aaa4bded6833b1b7ffb5ec5e0278138878f2b')}
PORES={240:([4,4,524280],[114176,114176,295936]),
       340:([4,4,524280],[118336,202976,202976])}
# t, conductivity contrast, strictly lower A, strictly upper B, strictly lower gap, ratio
TESTS=[
    (240,16,".36919",".36896",".00024","1.00065"),
    (240,1024,".17781",".098963",".07884","1.7967"),
    (240,10000,".14503",".016899",".12813","8.58"),
    (240,1000000,".14017",".0037652",".13640","37.22"),
    (340,16,".27155",".27123",".00032","1.00120"),
    (340,1024,".11847",".044141",".07432","2.68"),
    (340,10000,".10951",".010519",".09899","10.41"),
    (340,1000000,".10817",".005733",".10243","18.86"),
]

def topology(P,digests,pores,lines,png=None,tag=''):
    assert len(P)==len(digests)==len(pores)==len(lines)==2
    L=len(P[0])
    for M,key,sha,sizes,axis in zip(P,'AB',digests,pores,lines):
        assert M.dtype==bool and M.shape==(L,L) and M.sum()*2==L*L
        assert np.array_equal(M,np.rot90(M)) and np.array_equal(M,M.T)
        assert hashlib.sha256(M.astype('u1').tobytes()).hexdigest()==sha
        assert np.array_equal(np.flatnonzero(M.all(axis=0)),axis)
        assert np.array_equal(np.flatnonzero(M.all(axis=1)),axis)
        high,low=classify(M),classify(~M)
        assert len(high)==1 and high[0][0]*2==L*L
        assert low==[(s,[]) for s in sizes]
        print(tag+key,'sha256',sha,'straight indices',axis,'low sizes',sizes)
        if png:
            png.mkdir(parents=True,exist_ok=True)
            show_png(png/(tag+key+'.png'),M)
    count=int(np.count_nonzero(P[0]^P[1]))
    budget=F(6*count,L*L)
    assert count==16 and budget<F(1,10000)
    print('D6 <=',budget)

def energy(M,D,n,slow):
    ds,H=mesh(M,n)
    V=trial(ds,H,D)
    Q=1<<26
    assert V.dtype==np.int64 and V.min()>-4*Q and V.max()<4*Q
    assert (V[0]==0).all() and (V[-1]==Q).all()
    U=exact(ds,H,D,2,V)
    if slow:assert boole(ds,H,D,V)==U
    return U

def test(P,D,n,bounds,slow=True,reverse=False):
    A,B=P
    lo=F(1,D)/energy(~A,D,n,slow)
    hi=energy(B,D,n,slow)
    if bounds:
        a,b,g,r=map(F,bounds)
        assert lo>a and hi<b and lo-hi>g and lo/hi>r
    log=f'D={D}, n={n}: kA>={float(lo):.11g}, kB<={float(hi):.11g}, gap>={float(lo-hi):.11g}, ratio>={float(lo/hi):.11g}'
    if reverse:
        au=energy(A,D,n,slow)
        bl=F(1,D)/energy(~B,D,n,slow)
        assert au>=lo and bl<=hi
        log+=f', kA<={float(au):.11g}, kB>={float(bl):.11g}'
    print(log,'(decimals rounded)',flush=True)
    return lo,hi

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--png',type=Path)
    p.add_argument('--refine',action='store_true',help='also check finer mesh and opposite bounds')
    args=p.parse_args()
    for t in (240,340):
        P=pair(t)
        topology(P,DIGESTS[t],PORES[t],([1,1022],[t-1,1024-t]),args.png,f'G{t}')
        for tag,D,*bounds in TESTS:
            if tag!=t:continue
            test(P,D,4,bounds,True,args.refine)
            if args.refine:test(P,D,8,None,True,True)
    print('All frozen inequalities passed.')
