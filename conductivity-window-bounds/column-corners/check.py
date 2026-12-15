#!/usr/bin/env python3
"""Exact regression checks for the column and corner argument (standard library)."""
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, product
from math import isqrt


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


def max_gap(xs,period):
    a = sorted(xs)
    return max(y-x for x,y in zip(a,a[1:]+[period+a[0]]))


def lift_tests():
    cases = double = 0
    for N in range(1,25):
        s = 11*N//8+1
        delta = s-N
        for t in combinations_with_replacement(range(N),3):
            z = (0,)+t
            bad = []
            for bits in product((0,1),repeat=3):
                a = [x+N*b for x,b in zip(z,(0,)+bits)]
                if max_gap(a,2*N)<=2*N-s:
                    bad.append(sum(bits)%2)
            require(len(bad)<=2 and len(set(bad))<=1,"invisible signs")
            if any(N-max_gap(a,N)<delta for a in combinations(z,3)):
                require(not bad,"nearby triple")
            cases += 1
            double += (len(bad)==2)
    require(double>0,"two invisible choices were not exercised")
    print(f"Lift tests: {cases}; exactly two invisible: {double}.")


def column_tests():
    cases = survived = cross = 0
    for N in range(2,41):
        delta = 11*N//8+1-N
        for D in range((N+1)//2,N-delta+1):
            e = 2*D-N
            require(4*e<N and 2*e<D,"degree bounds")
            for bits in range(1 << (D//2)):
                S = {0,D}
                for j in range(1,D//2+1):
                    if bits>>(j-1)&1:
                        S.update((j,D-j))
                cases += 1
                if any(e<y-x<delta for x,y in combinations(sorted(S),2)):
                    continue
                survived += 1
                left = {x for x in S if x<=e}
                right = {x for x in S if x>=D-e}
                require(not left&right and left|right==S,"two clusters")
                # Nonconstant positive integer weights, symmetric about D/2.
                n = {x:1+(x*(D-x))%7 for x in S}
                half = sum(n[x] for x in left)
                rem = {x for x in S if sum(n[y] for y in S if abs(x-y)<delta)>half}
                contact = {x for y,z in product(left,right) if z-y<delta for x in (y,z)}
                require(rem==contact,"column filter")
                if rem:
                    cross += 1
                    require(min(rem)>=D-2*e and max(rem)<=2*e,"middle interval")
                    require(max(rem)-min(rem)+D<N,"short support")
                else:
                    require(all(abs(2*x-D)>=delta for x in S),"corner localization")
    require(cross>0,"middle filter was not exercised")
    print(f"Column sets: {cases}; pass the first sieve: {survived}; middle contacts: {cross}.")


def field(L):
    # Find a prime field and an element of order L, for sample nonzero tests.
    for m in range(1,256):
        p = L*m+1
        if any(p%j==0 for j in range(2,isqrt(p)+1)):
            continue
        for z in range(2,p):
            r = pow(z,m,p)
            if all(pow(r,j,p)!=1 for j in range(1,L)):
                return p,r
    raise ArithmeticError("root")


def corner_tests():
    count = 0
    for P in range(1,17):
        L = 4*P
        prime,root = field(L)
        powers = [pow(root,j,prime) for j in range(L)]
        width = (P-1)//4
        def small(a,b,seed):
            # A sample polynomial of corner width, omitting the origin shift.
            return sum((1+((i+2*j+seed*i*j)%3))*powers[(a*i+b*j)%L]
                       for i,j in product(range(width+1),repeat=2))%prime
        for sign in (-1,1):
            r = 0 if sign>0 else 2
            def active(a,b,which):
                c = sign if which=="u" else -sign
                return (small(a,b,1 if which=="u" else 2)
                        *(1+c*powers[-P*a%L])*(1+c*powers[-P*b%L]))%prime
            @lru_cache(maxsize=8)
            def choices(i,j,k):
                return {(a,b) for a in range(i%4,L,4) for b in range(j%4,L,4)
                        if active(a,b,k)}
            for a,b in product(range(1,L,2),repeat=2):
                require(any(active((a-x)%L,(b-y)%L,"v")
                            for x,y in choices((a-2+r)%4,r,"u")),"odd-odd sum")
                count += 1
            def sums(X,Y):
                return {((a+c)%L,(b+d)%L) for a,b in X for c,d in Y}
            a = sums(choices(1,r,"u"),choices(3,2-r,"v"))
            b = sums(choices(r,1,"u"),choices(r,1,"u"))
            require(any((-x%L,-y%L) in a for x,y in b),"mixed zero sum")
    print(f"Prime-field sample checks: {count} odd-odd sums and 32 mixed quartets.")


if __name__=="__main__":
    lift_tests()
    column_tests()
    corner_tests()
    print("PASS: finite regression only, not a formal proof.")
