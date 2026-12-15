#!/usr/bin/env python3
"""Exact finite checks: lifts of triples/quads, Walsh ranks, dyadic units."""
from fractions import Fraction as F
from itertools import combinations, combinations_with_replacement, product


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


def visible(z,N,s):
    # z is a sorted tuple of folded residues, starting at 0.
    L = 2*N
    n = len(z)
    total = 0
    for changes in product((0,1),repeat=n-1):
        a = sorted(x+N*k for x,k in zip(z,(0,)+changes))
        gaps = [y-x for x,y in zip(a,a[1:]+[a[0]+L])]
        total += (max(gaps)>L-s)
    return total


def lifts():
    cases = 0
    for N in range(1,26):
        s = 5*N//4+1
        d = s-N
        require(2*(N-2*d)<N,"interpolation degree")
        for tail in combinations_with_replacement(range(N),2):
            z = (0,)+tail
            n = visible(z,N,s)
            require(n>=3,"three lifts")
            if min(z[1],z[2]-z[1],N-z[2])<d:
                require(n==4,"nearby pair")
            cases += 1
        for tail in combinations_with_replacement(range(N),3):
            require(visible((0,)+tail,N,s)>=5,"four lifts")
            cases += 1
    # At equality the strict five-lift guarantee fails for uniform gaps.
    require(visible((0,1,2,3),4,5)==4,"strict threshold example")
    print(f"Folded 1D triples and quadruples: {cases} configurations, L=2..50, even.")


def rank(matrix):
    a = [[F(v) for v in row] for row in matrix]
    d = 0
    for k in range(len(a[0])):
        pivot = next((i for i in range(d,len(a)) if a[i][k]),None)
        if pivot is None:
            continue
        a[d],a[pivot] = a[pivot],a[d]
        for i in range(d+1,len(a)):
            q = a[i][k]/a[d][k]
            if q:
                a[i] = [x-q*y for x,y in zip(a[i],a[d])]
        d += 1
    return d


def walsh():
    # Fix the first bit of the relative lift to zero.
    cols = [j for j in range(16) if j.bit_count()==2]
    def chi(h,c):
        return 1-2*((h&c).bit_count()%2)
    mins = [6]*6
    cases = 0
    for rows in combinations(range(0,16,2),5):
        for k in range(1,7):
            for subset in combinations(cols,k):
                table = [[chi(t,c)-chi(rows[0],c) for c in subset] for t in rows[1:]]
                r = rank(table)
                require(2*r>k,"rank for diagonal product")
                mins[k-1] = min(mins[k-1],r)
                cases += 1
    print(f"Exact Walsh rank checks: {cases}; minima by column count: {mins}.")


def units():
    examples = 0
    for L in (2,4,8,16,32):
        oe = list(product(range(1,L,2),range(0,L,2)))
        for x,y in oe:
            inv = pow(x*x+y*y,-1,L)
            for z,w in oe:
                # (z,w) = a (x,y) + b (-y,x)
                a,b = (x*z+y*w)*inv%L,(x*w-y*z)*inv%L
                require(a%2 and not b%2,"coefficient parity")
                require((z-a*x+b*y)%L==0 and (w-a*y-b*x)%L==0,"zero-sum quartet")
                # (x,y), (-w,z) must also be a basis for the triple argument.
                require((x*z+y*w)%2,"odd determinant")
                examples += 1
    print(f"Dyadic ordered basis and zero-sum checks: {examples}.")


if __name__=="__main__":
    lifts()
    walsh()
    units()
    print("PASS: finite integer and rational checks only.")
