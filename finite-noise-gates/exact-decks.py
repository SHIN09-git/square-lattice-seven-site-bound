"""Exact D6 values. Place next to build_masks.py, masks.json and verify.py."""
import argparse,sys,json
from fractions import Fraction as F
from pathlib import Path

if not __debug__: raise SystemExit("Run without -O.")
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--source',type=Path,default=Path(__file__).resolve().parent,help='directory of build_masks.py, verify.py, masks.json')
ap.add_argument('--out',type=Path,help='export 256 PNGs, compact pixel data and integer trial fields here')
ap.add_argument('--counts-only',action='store_true',help='skip 256 continuous trial solves')
opts=ap.parse_args()
sys.path.insert(0,str(opts.source.resolve()))
import verify as V
from build_masks import design,pack
import numpy as np

def counts(M,pts):
    code=np.zeros_like(M,dtype=np.uint8)
    for i,(dx,dy) in enumerate(pts):
        code|=np.roll(M,(-dx,-dy),axis=(0,1)).astype('u1')<<i
    return np.bincount(code.ravel(),minlength=1<<len(pts)).astype(np.int64)

def check4(name,r):
    L=int(name[1:]);N=L//2
    off,w=(4,0) if r=='R' else (3,100+L//16)
    A,B,base=design(L,1,off,w)
    assert base.sum()==N*N//2-1
    e=(N//2,off)
    u=(e[0]+e[1],e[1]-e[0]);v=(-u[1],u[0])
    expected={((-e[0]+i*u[0]+j*v[0])%N,(-e[1]+i*u[1]+j*v[1])%N)
              for i in range(2) for j in range(2)}
    assert len(expected)==4
    for i in range(-6,7):
        for j in range(-6,7):
            if i or j:
                assert (i*u[0]+j*v[0])%N or (i*u[1]+j*v[1])%N
    C=np.tile(base,(2,2))
    for M,q in ((A,0),(B,N//2)):
        assert M.sum()==L*L//2 and np.array_equal(M,np.roll(np.rot90(M),2*q+1,0))
        assert np.all(M|~C) and (M^C).sum()==4
        assert {tuple(c%N) for c in np.argwhere(M^C)}==expected
    if L==512: assert all(np.array_equal(m,n) for m,n in zip((A,B),frozen[name]))
    return A,B,[(i*u[0]%L,i*u[1]%L) for i in range(6)]

def field_test(name,A,B):
    D=10**6
    main_n=4 if name=='R256' else 2
    goals={'R256':('0.07995','0.00007899','0.07987','1012'),
           'T256':('0.07324','0.00002663','0.07321','2751')}
    for n in [main_n//2,main_n]:
        U=[]
        for M,key in ((~A,'Ac'),(B,'B'),(A,'A'),(~B,'Bc')):
            ds,H=V.permesh(M,n)
            trial=V.pertrial(ds,H,D)
            assert int(trial.max())<4*(1<<26) and int(trial.min())> -4*(1<<26)
            assert np.array_equal(trial[:,0],trial[:,-1]) and ((trial[-1]-trial[0])==(1<<26)).all()
            energy=V.exact(ds,H,D,2,trial)
            assert energy==V.boole(ds,H,D,trial)
            U.append(energy)
            if opts.out:fields[f'{name}_d{D}_n{n}_{key}']=trial
        loA,hiB,hiA,loB=F(1,D)/U[0],U[1],U[2],F(1,D)/U[3]
        assert loA<=hiA and loB<=hiB
        if n==main_n:
            a,b,g,r=map(F,goals[name])
            assert loA>a and hiB<b and loA-hiB>g and loA/hiB>r
        print(' ',name,'n',n,'Alo,Ahi,Blo,Bhi,gap_lo,ratio_lo:',*[float(x) for x in (loA,hiA,loB,hiB,loA-hiB,loA/hiB)],flush=True)

frozen={k:[V.unpack(d) for d in v] for k,v in json.loads((opts.source/'masks.json').read_text()).items()}
extra={}
fields={}
witness={
'D1024':[(0,0),(164,928),(542,887),(211,724),(655,1005),(440,873)],
'X1024':[(0,0),(543,592),(994,72),(934,500),(388,624),(118,761)]}
if opts.out:opts.out.mkdir(parents=True,exist_ok=True)
for name in ('R256','T256','R512','T512','D1024','X1024'):
    if name in witness:
        A,B=frozen[name]
        pts=witness[name]
        bound=V.mask_checks(name,(A,B))
    else:
        A,B,pts=check4(name,name[0])
        bound=4*len(pts)-4
    assert len(pts)==6
    diff=counts(A,pts)-counts(B,pts)
    assert diff.sum()==0 and np.abs(diff).sum()==2*bound
    print(name,'D6 =',F(bound,len(A)**2),'attained at',pts,flush=True)
    if len(A)==256:
        if opts.out:
            extra[name]=[pack(M) for M in (A,B)]
            for key,M in zip('AB',(A,B)):V.show_png(opts.out/f'{name}-{key}.png',M)
        if not opts.counts_only:field_test(name,A,B)
if opts.out:
    (opts.out/'masks256.json').write_text(json.dumps(extra,indent=1)+'\n')
    if fields:np.savez_compressed(opts.out/'fields256.npz',**fields)
print('PASS: exact counts and requested trial bounds.')
