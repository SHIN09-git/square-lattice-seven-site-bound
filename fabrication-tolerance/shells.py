"""Finite witness families for the harmonic-shell bound; integer geometry and fractions."""
from fractions import Fraction as F
from importlib.util import spec_from_file_location, module_from_spec
from itertools import combinations, permutations, product
from pathlib import Path
import sys
import numpy as np
import argparse
from edge import A as DA, B as DB
from both import P as G
if not __debug__: raise SystemExit("Use Python without -O")
root=Path(__file__).resolve().parents[1]
spec=spec_from_file_location("finite_bulk",root/"finite-voxel-gates"/"verify.py")
bulk=module_from_spec(spec)
spec.loader.exec_module(bulk)

def bounds(d,s):
    assert d in (2,3) and s>=3 and s%2
    if d==2:
        q=F(2,s*s)
    else:
        assert 17321**2>3*10000**2
        q=F(3*17321,10000*s**3)
        assert F(3,s*s)<=F(1,3)
    lo=(1-q)/(1+q/F(d-1))
    hi=(1+(d-1)*q)/(1-q)
    # In d=3 all higher modes have exponent >=5, z_l<=q/3.
    if d==3: assert (1-q/3)/(1+q/3)>lo
    return lo,hi

def joint_guard(n):
    # Full first-quadrant superset of every possible J-family modification.
    W=np.zeros((n,n),bool)
    W[35:235,256:384]=True
    W[134:136,384]=True
    W[0:3,511]=W[238:241,511]=True
    return W|W.T

def select(P,s,tag):
    d=P[0].ndim
    L=len(P[0]);n=L//2;k=s//2
    assert d in (2,3)
    half=(slice(0,n),)*d
    X,Y=[M[half] for M in P]
    safe=X==Y
    if tag=="J": safe&=~joint_guard(n)
    high,low=[],[]
    # Distinct coordinates; disjoint orbits under signed permutations.
    for c in combinations(range(k+int(d==3),n-k,s),d):
        if tag in ("G","J") and (1 in c or 239 in c): continue
        if d==3:
            poles=bulk.SPECS[L][1]
            if sum(x in poles for x in c)>=2: continue
        region=tuple(slice(x-k,x+k+1) for x in c)
        if not safe[region].all(): continue
        values=X[region]
        assert values.shape==(s,)*d
        if values.all(): high.append(c)
        elif not values.any(): low.append(c)
    return high,low

def orbit(c,L,d):
    # d=2: reflect pixel i to L-1-i. d=3: reflect voxel centre i to L-i.
    for perm in permutations(c):
        yield from product(*((i,L-int(d==2)-i) for i in perm))

def witness(P,s,tag,do_expand):
    d=P[0].ndim;L=len(P[0])
    hi,lo=select(P,s,tag)
    m=min(len(hi),len(lo));g={2:8,3:48}[d]
    assert m>0
    count=2*m*g
    assert count*s**d<=L**d
    if do_expand:
        T=[M.copy() for M in P]
        for high,low in zip(hi,lo):
            for c,bit in [(high,1),(low,0)]:
                Z=list(orbit(c,L,d))
                assert len(set(Z))==g
                I=tuple(zip(*Z))
                for R in T:
                    assert (R[I]==bit).all()
                    R[I]=1-bit
        for S,M in zip(T,P):
            assert S.sum()==L**d//2 and np.count_nonzero(S!=M)==count
            for ax in range(d):
                U=np.flip(S,axis=ax)
                if d==3: U=np.roll(U,1,axis=ax)
                assert np.array_equal(S,U)
                assert np.array_equal(S,S.swapaxes(0,ax))
        assert np.array_equal(P[0]^P[1],T[0]^T[1])
        if d==2 and tag in ("G","J"):
            for S,b in zip(T,(1,239)):
                assert S[b].all() and S[:,b].all()
        if d==3:
            changed=np.nonzero(P[0]^P[1])
            edits=set(zip(*changed))
            R=[M.tobytes() for M in T]
            for K in (6,8):
                assert bulk.witness(L,*R,edits,K)==F(K*len(edits),L**3)
    print(tag,L,s,"high and low orbits:",len(hi),len(lo),"bits",m,"full edit count",count)
    return count

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expand",action="store_true",help="also apply all paired defects, test images")
    opts=p.parse_args()
    for tag,P,s,ratio,threshold in [
            ("G",G,3,"37.22","15.07"),
            ("D",(DA,DB),3,"10570","4280"),
            ("J",G,7,"13.1","11.12"),
            ("J",G,31,"10.1","10.01")]:
        lo,hi=bounds(2,s)
        assert F(ratio)*lo/hi>F(threshold)
        witness(P,s,tag,opts.expand)
    for L in (128,256):
        A,B,_=bulk.geometry(L)
        P=tuple(np.frombuffer(M,"u1").reshape((L,)*3) for M in (A,B))
        for s in (3,5):
            lo,hi=bounds(3,s)
            for D in (10**4,10**6):
                lower,upper=bulk.bounds(L,D)
                threshold={
                    (128,3,10**4):"7.43", (128,3,10**6):"730",
                    (256,3,10**4):"10.82",(256,3,10**6):"1076",
                    (128,5,10**4):"14.37",(128,5,10**6):"1412",
                    (256,5,10**4):"20.93",(256,5,10**6):"2082"
                }[L,s,D]
                assert lower*lo>upper*hi*F(threshold)
            witness(P,s,"V",opts.expand)
    print("All harmonic-shell threshold and packing checks passed.")

if __name__=="__main__":main()
