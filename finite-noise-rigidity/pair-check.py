"""Small exact exhaustion used by pair-zh.md. Python 3.10+, standard library."""
from collections import Counter, defaultdict
from itertools import product

if not __debug__:
    raise SystemExit("Run without -O.")

# A word is stored in chronological order. Positive and negative parts
# individually have reflection symmetry and mass at most six.
WORDS=tuple(product((0,1),repeat=6))
ORBITS=tuple((w,) if w==w[::-1] else (w,w[::-1]) for w in WORDS if w<=w[::-1])
def layers(m,start=0):
    if not m:
        yield ()
        return
    for j in range(start,len(ORBITS)):
        orbit=ORBITS[j]
        if len(orbit)<=m:
            for more in layers(m-len(orbit),j):
                yield orbit+more

def key(layer):
    flow=Counter()
    for w in layer:
        flow[w[:5]]+=1
        flow[w[1:]]-=1
    return sum(w[0] for w in layer),tuple(sorted((w,c) for w,c in flow.items() if c))

def check():
    assert Counter(map(len,ORBITS))=={1:8,2:28}
    counts=Counter()
    signatures=Counter()
    for m in range(1,7):
        bins=defaultdict(list)
        for pos in layers(m):
            counts['layers',m]+=1
            k=key(pos)
            for neg in bins[k]:
                if set(pos).intersection(neg):
                    continue
                for P,N in [(pos,neg),(neg,pos)]:
                    counts['words',m]+=1
                    assert len(P)==len(N)==m
                    assert Counter(w[:5] for w in P)+Counter(w[1:] for w in N)==Counter(w[:5] for w in N)+Counter(w[1:] for w in P)
                    assert Counter(w[::-1] for w in P)==Counter(P)
                    assert Counter(w[::-1] for w in N)==Counter(N)
                    assert all(sum(w[i] for w in P)==sum(w[i] for w in N) for i in range(6))
                    p=tuple(sum(w[0]*w[j] for w in P)-sum(w[0]*w[j] for w in N) for j in range(1,6))
                    tau=sum(w[0]*w[1]*w[2] for w in P)-sum(w[0]*w[1]*w[2] for w in N)
                    if p[1]==2 and p[3]==0 and all(x%2==0 for x in p):
                        signatures[p,tau]+=1
                        assert tau%2==1
            bins[k].append(pos)
    result=[counts['words',m] for m in range(1,7)]
    assert result==[0,10,20,170,472,2424]
    assert signatures=={
        ((-2,2,-2,0,-2),-1):1,
        ((0,2,0,0,-2),1):2,
        ((0,2,0,0,0),1):5,
        ((0,2,0,0,2),1):2,
        ((2,2,2,0,2),3):1,
    }
    print("reflection-invariant nonnegative layers by mass:",[counts['layers',m] for m in range(1,7)])
    print("nonzero stationary signed tables by TV:",result)
    for (p,tau),n in sorted(signatures.items()):print("p =",p,"tau =",tau,"count =",n)
    print("PASS: all 11 survivors have odd tau.")

def crosschecks():
    # Small regressions on the hand arguments: the three-colour quotient;
    # the five-point cross; and the square class table.
    sums=set()
    for x,y,z in product(range(-1,2),repeat=3):
        M=((-x-y,x,y),(x,-x-z,z),(y,z,-y-z))
        if sum(abs(u) for row in M for u in row)>6:continue
        value=sum(i*j*M[i][j] for i,j in product(range(3),repeat=2))
        sums.add(value)
        if all(M[i][i]%2==0 for i in range(3)):assert x==y==z==0
    assert sums=={0,1,-1,3,-3,4,-4}
    assert all(any(a[i]+a[j] not in sums for i in range(4) for j in range(i)) for a in product((-3,-1,1,3),repeat=4))
    rows=[]
    for b,c,e in product((-4,0,4),repeat=3):
        for d,f in product(range(-6,7,2),range(-6,7)):
            a=-b-c-d-e-f
            mass=sum(map(abs,(a,b,c,d,e,f)))//2
            if mass>6:continue
            site=(b+2*c+2*d+3*e+4*f)//4
            side=c//4+e//2+f
            diag=d//2+e//2+f
            rows.append((site,side,diag,mass))
            if site==0 and side==0 and diag==2:assert (a,b,c,d,e,f)==(1,0,-4,2,0,1)
            if site==0 and all(u%4==0 for u in (a,b,c,d,e,f)):assert abs(side)<=1
    for L,R in product(rows,repeat=2):
        if L[0]+R[0]==0 and L[3]+R[3]<=6:
            assert R[2]-R[0] in (0,L[2]+R[2])
    print("PASS: quotient, cross and square regressions.")

if __name__=='__main__':
    crosschecks()
    check()
