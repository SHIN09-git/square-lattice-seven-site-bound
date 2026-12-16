"""Integer checks for folded correlations on triangular lattices. Python >= 3.10."""
from itertools import product
from math import prod


def sites(n):
    return product(range(n), repeat=2)


def rot(z, n):
    x,y = z
    return -y % n, (x+y) % n


def q(z, n):
    return rot(rot(z,n),n)


def conv(f,g,n):
    return {(x,y):sum(f[a,b]*g[(x-a)%n,(y-b)%n] for a,b in sites(n))
            for x,y in sites(n)}


def bg():
    positive = set()
    for z in [(1,0),(2,0),(1,1)]:
        for _ in range(6):
            positive.update([z, z[::-1]])
            z = rot(z,6)
    assert len(positive)==18
    return {z:(1 if z in positive else -1) for z in sites(6)}


def six():
    n=6
    f=bg()
    assert all(f[z]==f[rot(z,n)]==f[z[::-1]] for z in sites(n))
    centered=conv(f,conv(f,f,n),n)
    for shift in [(0,0),(1,2),(4,3)]:
        def t(x,y):
            return f[(x+shift[0])%n,(y+shift[1])%n]
        for i,j in sites(n):
            fold = 0
            for a,b in sites(n):
                u,v = q(q((a,b),n),n)
                fold += sum(t(x,y)*t(x+i-u,y+j-v)*t(x+a,y+b) for x,y in sites(n))
            assert fold == centered[i,j]
    # Unnormalised DFT with integer coordinates in Z[zeta_6],
    # zeta_6^2=zeta_6-1.  The choice of exponential sign is immaterial here.
    powers=[(1,0),(0,1),(-1,1),(-1,0),(0,-1),(1,-1)]
    def ft(g,u,v):
        return tuple(sum(g[x,y]*powers[(x*u+y*v)%n][k] for x,y in sites(n))
                     for k in (0,1))
    for u,v in sites(n):
        a,b=ft(f,u,v)
        assert b==0 and ft(centered,u,v)==(a**3,0)
    print('L=6: three origins, all folded integer triples and 36 exact spectral cubes OK')


def three():
    n=210
    orb={(1,0),(-1,1),(0,-1)}
    totals=[]
    for sample in (0,1):
        def f(x,y):
            A=x%2==y%2==0
            p=5 if A else 7
            s=1 if (x-y+sample*A)%3==0 else -1
            return 1-2*any((s*x-i)%p==(s*y-j)%p==0 for i,j in orb)
        assert all(f(*z)==f(*q(z,n)) for z in sites(n))
        totals.append(sum(prod(f(x+a,y) for a in (0,70,3,73)) for x,y in sites(n)))
    assert totals == [27972,27108] and (totals[0]-totals[1])*1225 == 24*n*n
    print('L=210: C3, four-point sums',totals,'difference 24/1225')


def chars(n):
    q0=n*n
    def leg(a):
        v=pow(a,(n-1)//2,n)
        return -1 if v==n-1 else v
    chi={(x,y):leg(x*x+x*y+y*y) for x,y in sites(n)}
    assert sum(chi.values()) == 0
    h=chi.copy()
    h[0,0]=1
    assert all(abs(h[z])==1 and h[z]==h[rot(z,n)]==h[z[::-1]] for z in sites(n))
    cc=conv(chi,chi,n)
    t=conv(h,conv(h,h,n),n)
    for z in sites(n):
        zero=(z==(0,0))
        assert cc[z]==q0*zero-1
        assert t[z]==q0*chi[z]+3*(q0*zero-1)+3*chi[z]+zero
    assert max(map(abs,t.values())) <= 3*q0
    print(f"prime={n}: field size {q0}, exact max |unnormalized h*h*h|={max(map(abs,t.values()))}")


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    six()
    three()
    for n in [5,11,17,23]:
        chars(n)
