"""Exact finite checks for the threefold-rotation note. Python 3.10+, stdlib."""
from collections import Counter
from itertools import product
from math import prod

L=210
def bit(x,y,s):
    p=(x%2,y%2)
    if p==(0,0):
        v=1 if (2*x+y+s)%3==0 else -1
        return int((v*x%7,v*y%7) in {(1,0),(6,1),(0,6)})
    t={(1,0):x,(0,1):-x-y,(1,1):y}[p]
    return int(t%5 == int(t%3!=0))


def grids():
    D=[(0,0),(14,0),(15,0),(0,15),(15,15)]
    arr=[]
    totals=[]
    for s in [0,1]:
        f=[[bit(i,j,s) for j in range(L)] for i in range(L)]
        for x,y in product(range(L),repeat=2):
            assert f[x][y]==f[(-x-y)%L][x]
        totals.append(sum(prod(1-2*f[(x+i)%L][(y+j)%L] for i,j in D)
                          for x,y in product(range(L),repeat=2)))
        arr.append(f)
    assert totals==[9640,9544] and (totals[0]-totals[1])*3675 == 8*L**2
    print(f"C3 exact grids: five-point spin sums {totals}; delta=8/3675")
    return arr


def dft_check(arr,p,omega):
    assert all(p%i for i in range(2,int(p**0.5)+1))
    assert pow(omega,L,p)==1 and all(pow(omega,L//i,p)!=1 for i in [2,3,5,7])
    mat=[[pow(omega,i*j,p) for j in range(L)] for i in range(L)]
    def trans(f):
        out=[]
        for row in zip(*f):
            active=[(i,x) for i,x in enumerate(row) if x]
            out.append([sum(a[i]*x for i,x in active)%p for a in mat])
        return out
    # trans is a one-axis transform followed by a transpose; repeat for 2D.
    a,b=[trans(trans(f)) for f in arr]
    z=pow(omega,L//3,p)
    log={pow(z,t,p):t for t in range(3)}
    S={}
    for x,y in product(range(L),repeat=2):
        assert bool(a[x][y])==bool(b[x][y])
        if a[x][y]:
            S[x,y]=log[b[x][y]*pow(a[x][y],-1,p)%p]
    assert S[0,0]==0 and Counter(S.values())=={0:340,1:120,2:120}
    pairs={}
    for (i,j),u in S.items():
        for (x,y),v in S.items():
            h=((i+x)%L,(j+y)%L)
            r=(u+v)%3
            assert pairs.setdefault(h,r)==r
    # A sum of two can be compared to any other sum of two. Padding with
    # 0 therefore covers every closed walk of length at most four.
    witness=None
    for (i,j),u in S.items():
        for (x,y),v in pairs.items():
            h=((-i-x)%L,(-j-y)%L)
            if h in pairs and (u+v+pairs[h])%3:
                witness=((i,j),(x,y),h)
                break
        if witness:
            break
    assert witness
    print(f"mod {p}: support {len(S)}, ordered pairs {len(S)**2}, "
          f"distinct sums {len(pairs)}, first obstruction 5, 1+2+2 sums {witness}")


V=list(product(range(3),repeat=2))
def add(*args):
    return tuple(sum(x)%3 for x in zip(*args))
def scale(u,x):
    return tuple((u*t)%3 for t in x)
def kernel_checks():
    mats=first=second=0
    for l,r in product(V,repeat=2):
        def T(x):
            return add(scale(x[0],l),scale(x[1],r))
        if not all(add(x,T(x),T(T(x)))==(0,0) for x in V):
            continue
        W={x for x in V if T(x)==x}
        if len(W)==9:
            continue
        mats+=1
        assert len(W)==3 and W=={add(T(x),scale(-1,x)) for x in V}
        for a in set(V)-W:
            assert {add(scale(i,a),scale(j,T(a))) for i,j in V}==set(V)
            for x in V:
                good=any(add(scale(u,a),scale(v,T(a)),scale(w,T(T(a))),x,x)==(0,0)
                         for u,v,w in product([1,2],repeat=3))
                assert good == (x not in W or x==(0,0))
                first+=1
            for c in W:
                for x in W-{(0,0)}:
                    candidates=[(u,v,w) for u,v,w in product([1,2],repeat=3)
                                if add(scale(u,a),scale(v,T(a)),scale(w,T(T(c))),x,x)==(0,0)]
                    assert candidates
                    if x==c:
                        assert any(w==2 and (w+2)%3==1 for u,v,w in candidates)
                    second+=1
    assert (mats,first,second)==(8,432,288)
    print(f"F3 plane: {mats} nonidentity actions, {first} cases in (1), {second} in (2)")


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    kernel_checks()
    data=grids()
    dft_check(data,211,2)
    dft_check(data,421,4)
