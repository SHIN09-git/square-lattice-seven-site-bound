"""Two winding high-phase networks, with a detour instead of a broken bridge."""
from check import topology, test, energy, np, F, argparse, Path
from verify import mesh, trial, exact, boole

DIGESTS={
 'S':('9aa531ccac576b8320c75fd7200fc224c14b6bcdedd5deeff9620fae38acfa74',
      '1071b21b1f744f930aa9b8c2e4628832ded282ff36a51909d2d3e63c87947dad'),
 'Z':('70e22b5fefb0b6707c4d14d257d37ed4eb9c3d3e63fbce0f4eb00ef82982a8f1',
      '100bf1629fa6761c038c70888b98559c8a9a68a8bfcd9df2215b3874bb92a2b6')}
LOW={'S':([4,4,524280],[151096,151096,222096]),
     'Z':([16,16,524256],[68848,68848,386592])}
TESTS=[
 (16,'.26141','.25131','.01010','1.0402'),
 (100,'.14495','.07977','.06519','1.817'),
 (1000,'.11692','.011514','.10541','10.15'),
 (10000,'.11324','.002264','.11098','50.03'),
 (1000000,'.11244','.001149','.11129','97.92')]

def serpentine(tag):
    if tag=='S':
        t,b,r=230,1,229
        turns=[(354,340),(393,229),(432,418),(471,229)]
        widths=[(2,1),(3,1),(4,1),(5,2),(7,2),(10,4),(14,4),(20,7),
                (27,9),(39,14),(55,18),(77,27),(109,37),(154,54),(217,72),(218,28)]
    else:
        assert tag=='Z'
        t,b,r=240,4,80
        turns=[(244+2*i,238 if i%2==0 else 80) for i in range(133)]
        widths=[(5,1),(7,1),(10,1),(13,2),(18,2),(24,4),(33,4),
                (47,7),(59,131),(60,118)]
    v=np.repeat(*zip(*widths))
    assert len(v)==511-t
    M=np.zeros((512,512),dtype=bool)
    M[:t,:t]=True
    M[:,510:t-1:-1]=np.arange(512)[:,None]<v[None,:]
    M|=M.T.copy()
    reduced=M.copy()
    reduced[b,511]=reduced[511,b]=1
    path=[(r,0)]
    for y,new in turns:
        assert path[-1][1]<y
        path.extend((r,j) for j in range(path[-1][1]+1,y+1))
        d=1 if new>r else -1
        path.extend((i,y) for i in range(r+d,new+d,d))
        r=new
    path.extend((r,j) for j in range(path[-1][1]+1,512))
    x,y=np.array(path).T
    assert (x>0).all() and (x<512).all()
    assert (np.abs(np.diff(x))+np.abs(np.diff(y))==1).all()
    assert len(set(path))==len(path)
    M[x[:-1],y[:-1]]=M[y[:-1],x[:-1]]=1
    A=M.copy(); A[b,511]=A[511,b]=1
    B=M.copy(); B[r,511]=B[511,r]=1
    idx=np.minimum(np.arange(1024),1023-np.arange(1024))
    A,B,reduced=[U[idx[:,None],idx[None,:]] for U in (A,B,reduced)]
    assert np.all(~reduced | A)
    # Reflect the explicitly built centre-to-seam path. The two disjoint
    # halves in x provide noncontractible vertical cycles; transpose for x.
    for U in (A,B):
        assert U[:,511].sum()==2 and U[511,:].sum()==2
    X=np.r_[x,x[::-1]];Y=np.r_[y,1023-y[::-1]]
    assert Y[0]==0 and Y[-1]==1023 and X[0]==X[-1]
    assert (np.abs(np.diff(X))+np.abs(np.diff(Y))==1).all()
    for u in (X,1023-X):
        assert B[u,Y].all() and B[Y,u].all()
    assert (X<512).all()
    print(tag,'B explicit cycle edges',len(X),'per direction, twice')
    return A,B,reduced,b

def long_upper(B,D):
    # Embed a bilinear field into the biquadratic space with the same
    # rational denominator. Multiples of 4 give integral midpoints.
    ds,H=mesh(B,1)
    V=trial(ds,H,D,1)
    Q=1<<26
    assert V.dtype==np.int64 and V.min()>-4*Q and V.max()<4*Q
    V=4*((V+2)//4)
    assert (V[0]==0).all() and (V[-1]==Q).all()
    Z=np.empty((2*len(ds)+1,)*2,dtype=np.int64)
    Z[::2,::2]=V
    Z[1::2,::2]=(V[1:,:]+V[:-1,:])//2
    Z[:,1::2]=(Z[:,::2][:,1:]+Z[:,::2][:,:-1])//2
    U=exact(ds,H,D,1,V)
    assert U==exact(ds,H,D,2,Z)==boole(ds,H,D,Z)
    return U

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--png',type=Path)
    parser.add_argument('--refine',action='store_true',help='refine S and the reduced Z lower bound')
    args=parser.parse_args()
    for tag in ('S','Z'):
        A,B,reduced,b=serpentine(tag)
        topology((A,B),DIGESTS[tag],LOW[tag],([b,1023-b],[]),args.png,tag)
        if tag=='S':
            for D,*bounds in TESTS:
                test((A,B),D,2,bounds)
                if args.refine:test((A,B),D,4,bounds)
        else:
            D=1000000
            hi=long_upper(B,D)
            for n in ([4,6] if args.refine else [4]):
                lo=F(1,D)/energy(~reduced,D,n,True)
                assert lo>F('.10454') and hi<F('.00006681')
                assert lo-hi>F('.10448') and lo/hi>F('1564')
                print('Z',n,'rounded lo,hi,gap,ratio',*[float(w) for w in (lo,hi,lo-hi,lo/hi)])
    print('All gate and exact variational checks passed.')
