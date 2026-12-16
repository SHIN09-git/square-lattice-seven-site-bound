"""Reconstruct, propose and verify continuous variational certificates for masks.json."""
from fractions import Fraction as F
from pathlib import Path
import hashlib, json, os, sys, argparse, zlib, struct
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
import numpy as np
if not __debug__: raise SystemExit("Run with assertions enabled.")
def mesh(M,n,grade=3):
    N=len(M)//2
    assert np.array_equal(M,np.rot90(M))
    jumps=np.flatnonzero(np.any(M[:N-1]!=M[1:N],axis=1))*2+2
    pos=np.r_[0,jumps,2*N]
    assert np.array_equal(M,M.T)
    if n==1: h=np.array([1])
    else:
        assert n%2==0
        d=np.diff(np.arange(n//2+1)**grade)
        h=np.r_[d,d[::-1]]
    ds=(np.diff(pos)[:,None]*h).ravel()
    ix=np.repeat(pos[:-1]//2,len(h))
    return ds,M[ix[:,None],ix[None,:]]

def local(p):
    if p==1:
        S=np.array([[1,-1],[-1,1]]);Z=np.array([[2,1],[1,2]]);d=6
    elif p==2:
        S=np.array([[7,-8,1],[-8,16,-8],[1,-8,7]]);Z=np.array([[4,2,-1],[2,16,2],[-1,2,4]]);d=90
    else:raise ValueError
    return np.kron(S,Z),np.kron(Z,S),d

def trial(ds,H,D,p=2):
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    m=len(ds);k=p*m+1
    X,Y,den=local(p)
    a=(H+(~H)/D)/den
    l=a*ds[None,:]/ds[:,None]
    r=a*ds[:,None]/ds[None,:]
    blocks=(l.ravel()[:,None,None]*X[None,:,:]+r.ravel()[:,None,None]*Y[None,:,:])
    z=np.arange(k*k).reshape(k,k)
    ids=np.array([z[i:i+p*m:p,j:j+p*m:p].ravel() for i in range(p+1) for j in range(p+1)]).T
    ii=np.broadcast_to(ids[:,:,None],blocks.shape)
    jj=np.broadcast_to(ids[:,None,:],blocks.shape)
    mat=sparse.coo_matrix((blocks.ravel(),(ii.ravel(),jj.ravel())),shape=(k*k,k*k)).tocsr()
    del blocks,ii,jj
    V=np.zeros((k,k),float)
    V[-1,:]=1
    rhs=-(mat@V.ravel())[k:-k]
    mat=mat[k:-k,k:-k]
    V[1:-1,:]=spsolve(mat,rhs,permc_spec='MMD_AT_PLUS_A').reshape(k-2,k)
    return np.rint(V*(1<<26)).astype(np.int64)

def exact(ds,H,D,p,V):
    # Local evaluate with exact int64, then group by aspect ratio.
    X,Y,den=local(p)
    m=len(ds);q=1<<26
    assert V.shape==(p*m+1,p*m+1) and V.dtype==np.int64
    assert ((V[-1]-V[0])==q).all() and (((V[0]==0).all()) or np.array_equal(V[:,0],V[:,-1]))
    W=np.stack([V[i:i+p*m:p,j:j+p*m:p] for i in range(p+1) for j in range(p+1)],axis=2)
    W=W-(W.max(axis=2,keepdims=True)+W.min(axis=2,keepdims=True))//2
    if int(np.abs(W).max())**2*int(abs(X).sum()) >= (1<<63):
        W=W.astype(object)
    xx=((W@X)*W).sum(axis=2);yy=((W@Y)*W).sum(axis=2)
    assert xx.min()>=0 and yy.min()>=0
    partial={}
    for i in range(m):
        a=int(ds[i])
        for j in range(m):
            b=int(ds[j]); d=(a,b)
            partial[d]=partial.get(d,0)+(D if H[i,j] else 1)*(b*b*int(xx[i,j])+a*a*int(yy[i,j]))
    return sum(F(v,a*b) for (a,b),v in partial.items())/(den*D*q*q)

def permesh(M,n,grade=3):
    L=len(M)
    jumps=np.union1d(np.flatnonzero(np.any(M[1:,:]!=M[:-1,:],axis=1)),np.flatnonzero(np.any(M[:,1:]!=M[:,:-1],axis=0)))+1
    pos=np.r_[0,jumps,L]
    if n==1: h=np.array([1])
    else:
        assert n%2==0
        d=np.diff(np.arange(n//2+1)**grade)
        h=np.r_[d,d[::-1]]
    ds=(np.diff(pos)[:,None]*h).ravel()
    ix=np.repeat(pos[:-1],len(h))
    return ds,M[ix[:,None],ix[None,:]]

def pertrial(ds,H,D,p=2):
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    m=len(ds);k=p*m
    X,Y,den=local(p)
    a=(H+(~H)/D)/den
    l=a*ds[None,:]/ds[:,None]
    r=a*ds[:,None]/ds[None,:]
    blocks=(l.ravel()[:,None,None]*X[None,:,:]+r.ravel()[:,None,None]*Y[None,:,:])
    z=np.arange(k*k).reshape(k,k)
    z=np.pad(z,((0,1),(0,1)),mode='wrap')
    ids=np.array([z[i:i+p*m:p,j:j+p*m:p].ravel() for i in range(p+1) for j in range(p+1)]).T
    ii=np.broadcast_to(ids[:,:,None],blocks.shape)
    jj=np.broadcast_to(ids[:,None,:],blocks.shape)
    mat=sparse.coo_matrix((blocks.ravel(),(ii.ravel(),jj.ravel())),shape=(k*k,k*k)).tocsr()
    rhs=np.bincount(ii.ravel(),(-blocks*(jj<k)*(np.arange(m*m)[:,None,None]>=m*(m-1))).ravel(),minlength=k*k)
    del blocks,ii,jj
    sol=spsolve(mat[1:,1:],rhs[1:],permc_spec='MMD_AT_PLUS_A')
    V=np.r_[0.,sol][z]
    V[-1,:]+=1
    return np.rint(V*(1<<26)).astype(np.int64)

def unpack(d):
    pos=np.asarray(d['cuts'])
    mat=np.array([[v=='1' for v in row] for row in d['bits']])
    assert pos[0]==0 and (np.diff(pos)>0).all() and mat.shape==(len(pos)-1,)*2
    M=mat.repeat(np.diff(pos),axis=0).repeat(np.diff(pos),axis=1)
    assert hashlib.sha256(M.astype('u1').tobytes()).hexdigest()==d['sha256']
    return M

def mask_checks(name,pair):
    A,B=pair
    L=len(A);N=L//2
    assert A.shape==B.shape==(L,L) and L==int(name[1:])
    assert int(A.sum())==int(B.sum())==L*L//2
    if L==512:
        for M,q in ((A,0),(B,N//2)):
            assert np.array_equal(M,np.roll(np.rot90(M),2*q+1,0))
        # A and B differ from a common N-periodic floor only by additions.
        floor=A.reshape(2,N,2,N).all(axis=(0,2))
        assert int(floor.sum())==N*N//2-1
        C=np.tile(floor,(2,2))
        assert np.all(A|~C) and np.all(B|~C)
        hits=[(M^C).reshape(2,N,2,N).sum(axis=(0,2)) for M in pair]
        assert np.array_equal(*hits) and hits[0].sum()==4
        budget=24
    else:
        assert L==1024
        for M in pair:
            assert np.array_equal(M,np.rot90(M)) and np.array_equal(M,M.T)
        assert int((A^B).sum())==16
        budget=96
    assert budget*10000<L*L
    return budget

def show_png(path,M):
    # A 1-bit scientific mask, first array index x, high is white.
    def block(tag,deflated):
        return struct.pack('>I',len(deflated))+tag+deflated+struct.pack('>I',zlib.crc32(tag+deflated))
    data=np.packbits(M.T,axis=1)
    raw=b''.join(b'\0'+row.tobytes() for row in data)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+block(b'IHDR',struct.pack('>2I5B',len(M),len(M),1,0,0,0,0))
                     +block(b'IDAT',zlib.compress(raw,9))+block(b'IEND',b''))

def boole(ds,H,D,V):
    # Independent integration at 3 x 5 nodes. No NumPy matrix products, no fixed-width arithmetic.
    V=V.tolist(); q=1<<26
    ds=list(map(int,ds));partial={}
    def b2(a,b,c):
        return 7*((8*a)**2+(8*c)**2)+32*((3*a+6*b-c)**2+(-a+6*b+3*c)**2)+12*(8*b)**2
    def grad(A,B,C):
        f,g,h=zip(*[(-3*a+4*b-c,c-a,a-4*b+3*c) for a,b,c in zip(A,B,C)])
        return b2(*f)+4*b2(*g)+b2(*h)
    for i,dx in enumerate(ds):
        for j,dy in enumerate(ds):
            w=[row[2*j:2*j+3] for row in V[2*i:2*i+3]]
            xx=grad(*w);yy=grad(*zip(*w))
            key=(dx,dy)
            partial[key]=partial.get(key,0)+(D if H[i,j] else 1)*(dy*dy*xx+dx*dx*yy)
    return sum(F(v,dx*dy) for (dx,dy),v in partial.items())/(34560*D*q*q)

# Case, denominator of eta, mesh subdivisions, lower kA, upper kB, lower gap, lower ratio.
# The solver is NOT trusted; these rational comparisons must all hold on each rerun.
TESTS=[
    ('R512',1000000,4,'0.07395','0.00015582','0.07379','474'),
    ('T512',1000000,2,'0.06348','0.00002856','0.06345','2223'),
    ('D1024',4,4,'0.501796','0.501573','0.000224','1.00044'),
    ('D1024',16,4,'0.257691','0.248531','0.00916','1.03685'),
    ('D1024',1000000,4,'0.10265','0.000009712','0.10264','10570'),
    ('X1024',1000000,4,'0.12588','0.00015452','0.12572','814'),
]

def field(name,M,n,D,mode,opts,fields,saved):
    per=len(M)==512
    ds,H=(permesh if per else mesh)(M,n)
    k=2*len(ds)+1
    key=f"{name}_d{D}_n{n}_{mode}"
    if saved is None:
        V=(pertrial if per else trial)(ds,H,D)
    else:
        V=saved[key]
    assert V.shape==(k,k) and V.dtype==np.int64
    assert int(V.max())<4*(1<<26) and int(V.min())> -4*(1<<26)
    assert ((V[-1]-V[0])==(1<<26)).all()
    if per: assert np.array_equal(V[:,0],V[:,-1])
    else: assert (V[0]==0).all()
    U=exact(ds,H,D,2,V)
    if opts.slow: assert boole(ds,H,D,V)==U
    if opts.save:fields[key]=V
    return U

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--save',type=Path,help='write compressed reproducible integer trial vectors (.npz)')
    ap.add_argument('--load',type=Path,help='verify stored vectors without a proposal solver')
    ap.add_argument('--png',type=Path,help='write raw 1-bit periodic masks')
    ap.add_argument('--slow',action='store_true',help='cross-check all energies with Python integers and Boole quadrature')
    ap.add_argument('--refine',action='store_true',help='also run a coarser grid, plus opposite endpoints on both grids')
    ap.add_argument('--only',choices=('R512','T512','D1024','X1024'))
    opts=ap.parse_args()
    doc=json.loads(Path(__file__).with_name('masks.json').read_text())
    masks={k:tuple(unpack(m) for m in v) for k,v in doc.items()}
    fields={}
    saved=np.load(opts.load,allow_pickle=False) if opts.load is not None else None
    for name,pair in masks.items():
        budget=mask_checks(name,pair)
        print(name,'all-tuples TV <=',F(budget,len(pair[0])**2))
        if opts.png:
            opts.png.mkdir(exist_ok=True,parents=True)
            for key,M in zip('AB',pair):show_png(opts.png/f'{name}-{key}.png',M)
    for name,D,n,amin,bmax,gap,ratio in TESTS:
        if opts.only and name!=opts.only:continue
        A,B=masks[name]
        for t in ([n//2,n] if opts.refine else [n]):
            energies=[field(name,M,t,D,key,opts,fields,saved) for M,key in
                      ([(~A,'Ac'),(B,'B'),(A,'A'),(~B,'Bc')] if opts.refine else [(~A,'Ac'),(B,'B')])]
            alo,bhi=F(1,D)/energies[0],energies[1]
            if t==n:
                assert alo>F(amin) and bhi<F(bmax) and alo-bhi>F(gap) and alo/bhi>F(ratio)
            end=''
            if opts.refine:
                ahi,blo=energies[2],F(1,D)/energies[3]
                assert alo<=ahi and blo<=bhi
                end=f'  A_hi={float(ahi):.12g} B_lo={float(blo):.12g}'
            print(f'{name:6} D={D:7} n={t} A_lo={float(alo):.12g} B_hi={float(bhi):.12g} '
                  f'gap_lo={float(alo-bhi):.12g} ratio_lo={float(alo/bhi):.12g}'+end,flush=True)
    if opts.save:np.savez_compressed(opts.save,**fields)
    print('Exact certificate inequalities passed for the requested rows.')
if __name__=='__main__':main()
