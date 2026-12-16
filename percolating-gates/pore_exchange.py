"""Fixed-size, through-connected pairs with identical translated pore lists."""
from check import np, topology, test, argparse, Path, pair
from collections import Counter

# t: (width w, extra area per arm j, full square window side s)
SPECS={308:(91,125,47),314:(84,165,43)}
DIGESTS={
    308:('08e110b1030ce8d2eb3cc0425cc5c9e7dcae540e0e597fb139f97967843b6523',
         'bbd4047e00dd53374cad6fe94f082aa72a71b20c336849002bc9a89e0eabdd5e'),
    314:('acdc0b316414d07281ac73b2d74801e00c9f7474dea827ef95f2f48dcd147b87',
         'e4905ba1afdaecc35aa06620b17c59c8a6a74319004a0c41cfb97cb7a011c010')}
LOW={308:[496]*8+[994]*4+[167280]*2+[181784],
     314:[476]*4+[478]*4+[956]*4+[157608]*2+[201432]}
WITNESS={
    'G240':[(0,0),(475,952),(543,842),(304,777),(239,987),(805,908)],
    'G340':[(0,0),(225,737),(331,792),(227,784),(315,779),(381,432)],
    'H308':[(0,0),(506,69),(608,580),(93,510),(40,999),(95,508)],
    'H314':[(0,0),(428,974),(755,1002),(668,971),(816,850),(230,957)]}
# t, D, strict lower kA, upper kB, lower gap, lower ratio
TESTS=[
    (308,16,'.33226','.33170','.00056','1.00169'),
    (308,1024,'.15640','.09358','.06282','1.671'),
    (308,10000,'.12074','.02680','.09394','4.505'),
    (308,100000,'.11368','.011601','.10208','9.799'),
    (308,250000,'.11315','.010355','.10279','10.928'),
    (308,1000000,'.11288','.009716','.10317','11.619'),
    (314,16,'.32729','.32667','.00063','1.00193'),
    (314,1024,'.15765','.09097','.06669','1.733'),
    (314,10000,'.12924','.02644','.10281','4.889'),
    (314,100000,'.12402','.011812','.11221','10.50'),
    (314,250000,'.12363','.010621','.11301','11.64'),
    (314,1000000,'.12344','.010011','.11343','12.33')]

def matched(t):
    w,j,s=SPECS[t]
    T=512-t; h=T+2; c=h+w//2
    M=np.zeros((512,512),dtype=bool)
    M[:t,:t]=1
    M[h+1:h+w-1,t:511]=1
    M[h-1,t:]=M[h+w,t:]=1
    u,v=divmod(j,t-h-w-3)
    M[h+w+2:t-1,t:t+u]=1
    M[h+w+2:h+w+2+v,t+u]=1
    M=M|M.T
    M[0,h:h+w]=0
    M[:T,h]=M[:T,h+w-1]=0
    M=M&M.T
    A=M.copy()
    A[c,511]=A[511,c]=1
    B=M.copy()
    B[0,c]=B[c,0]=1
    idx=np.minimum(np.arange(1024),1023-np.arange(1024))
    return tuple(U[idx[:,None],idx[None,:]] for U in (A,B))

def run_histogram(M):
    # For one axis and one phase: count cyclic maximal runs, counting
    # the special completely occupied lines separately.
    hist=Counter()
    complete=0
    for row in M:
        if row.all():
            complete+=1
        elif row.any():
            V=np.roll(row,-int(np.flatnonzero(~row)[0]))
            transitions=np.flatnonzero(V!=np.roll(V,1))
            end=np.flatnonzero(~V & np.roll(V,1))
            start=np.flatnonzero(V & ~np.roll(V,1))
            end[end==0]=len(row)
            assert len(start)==len(end)==len(transitions)//2
            hist.update(map(int,np.sort(end)-start))
    assert complete*len(M)+sum(a*b for a,b in hist.items())==M.sum()
    return complete,hist

def swap_check(P,t):
    A,B=P
    w,j,s=SPECS[t]
    T=512-t; h=T+2; c=h+w//2
    occupied=np.zeros_like(A)
    changed=np.zeros_like(A)
    for transpose in (False,True):
        for mirror in (False,True):
            for centre in (0,512):
                x=np.arange(h-1,h+w+1)
                if mirror:x=1023-x
                y=(np.arange(-T-1,T+1)+centre)%1024
                i,j=np.ix_(x,y)
                other=(i,(j+512)%1024)
                if transpose:
                    i,j=j,i
                    other=other[::-1]
                assert not occupied[i,j].any()
                occupied[i,j]=True
                # The full rectangle and its one-cell collar are congruent by translation.
                assert np.array_equal(A[i,j],B[other])
                for M in P:
                    R=M[i,j]
                    assert R[[0,-1],:].all() and R[:,[0,-1]].all()
                # The changed domino has enough clearance for all affected s x s windows.
                mask=A[i,j]^B[i,j]
                assert mask.sum()==2
                p,q=np.nonzero(mask)
                assert np.array_equal(p,[w//2+1]*2) and np.array_equal(q,[T,T+1])
                assert min(p.min(),q.min(),mask.shape[0]-1-p.max(),mask.shape[1]-1-q.max())>=s-1
                changed[i,j]=mask
    assert np.array_equal(changed,A^B) and changed.sum()==16
    for U,V in ((A,B),(A.T,B.T)):
        assert run_histogram(U)==run_histogram(V)
        assert run_histogram(~U)==run_histogram(~V)
    print(f'H{t}: eight disjoint, high-collared blocks exchanged. All {s}x{s} windows match; all axial run histograms match.')

def exact_deck(P,tag):
    def count(M):
        word=np.zeros(M.shape,dtype=np.uint8)
        for i,(x,y) in enumerate(WITNESS[tag]):
            word|=np.roll(M,(-x,-y),axis=(0,1)).astype('u1')<<i
        return np.bincount(word.ravel(),minlength=64)
    A,B=P
    tv=sum(map(abs,(count(A)-count(B)).tolist()))
    assert tv==2*6*int((A^B).sum())==192
    print(tag,'D6 = 96/1048576')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--png',type=Path)
    p.add_argument('--refine',action='store_true',help='also check finer mesh and opposite bounds')
    args=p.parse_args()
    for t in (240,340):exact_deck(pair(t),f'G{t}')
    for t,(w,j,s) in SPECS.items():
        P=matched(t)
        h=514-t
        lines=[h-1,h+w,1023-h-w,1024-h]
        topology(P,DIGESTS[t],[LOW[t]]*2,[lines]*2,args.png,f'H{t}')
        swap_check(P,t)
        exact_deck(P,f'H{t}')
        for tag,D,*bounds in TESTS:
            if tag!=t:continue
            test(P,D,6,bounds,True,args.refine)
            if args.refine:test(P,D,8,bounds,True,True)
    print('All pore, window, run, six-point and variational checks passed.')
