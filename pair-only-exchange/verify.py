"""Finite enumeration and direct checks for the 12-cell anti-periodic family."""
from collections import Counter, defaultdict
from fractions import Fraction as Q
from itertools import combinations, product

# s=x-y mod 12, j=y mod 2. A translation by 6 in s reverses every spin.
HIGH = ("+-++--","+-+++-")
LOW = ("--+++-","+-+++-")
G = tuple((s,j) for j in range(2) for s in range(12))
DIRECTIONS = [(1,0),(-1,1),(-1,0),(1,-1)]


def index(s,j):
    return s%12+12*(j%2)


def shifted(v,d):
    return index(v[0]+d[0],v[1]+d[1])


def word(seed):
    return tuple((1-2*((seed>>(s%6+6*j))&1))*(-1)**(s//6) for s,j in G)


def encode(rows):
    return sum(1<<(s+6*j) for j in range(2) for s in range(6) if rows[j][s]=="-")


def signature(z):
    return tuple(sum(z[i]*z[shifted(v,d)] for i,v in enumerate(G)) for d in G)


def degree_test(z):
    d = [sum(z[i]!=z[shifted(v,t)] for t in DIRECTIONS) for i,v in enumerate(G)]
    unlike = [(d[i],d[shifted(v,t)]) for i,v in enumerate(G) for t in DIRECTIONS[:2]
              if z[i]!=z[shifted(v,t)]]
    good = sum(a+b>=6 for a,b in unlike)
    missed = sum(a!=2 and b!=2 for a,b in unlike)
    assert abs(good-4*d.count(4))<=missed
    assert 2*d.count(2)>=len(unlike)-missed
    m = Q(sum(d),24)
    z2 = Q(sum(x*x for x in d),24)
    rho = Q(missed,48)
    lb = max(0,(z2-5*m/2)/2-2*rho)
    ub = min((z2-3*m+2)/3+rho,(z2-3*m/2)/6+4*rho/3)
    assert lb<=Q(good,48)<=ub
    assert ub-lb<=min(m,4-m)/6+10*rho/3
    return good,tuple(d.count(x) for x in range(5)),missed


def translations(z):
    return {tuple(z[shifted(v,d)] for v in G) for d in G}


def direct_energy(seed):
    # On the actual 12x12 square, perform each of the 288 swaps and recompute
    # the full energy. This check does not use the local degree criterion.
    L = 12
    z = word(seed)
    a = [z[index(x-y,y)] for y in range(L) for x in range(L)]
    edges = [(L*y+x,L*((y+dy)%L)+(x+dx)%L) for y in range(L) for x in range(L)
             for dx,dy in ((1,0),(0,1))]
    def energy():
        return sum(a[i]!=a[j] for i,j in edges)
    start = energy()
    improvements = 0
    for i,j in edges:
        a[i],a[j] = a[j],a[i]
        improvements += energy()<start
        a[i],a[j] = a[j],a[i]
    assert sum(a)==0 and energy()==start
    return start,improvements


def main():
    # Check the three integer polynomials used for the structural estimate.
    for d in range(5):
        assert 6*(d==4)<=(d-1)*(d-2)
        assert 12*(d==4)<=d*(d-1)-2*(d==2)
        assert 4*(d==4)>=d*(d-3)+2*(d==2)
    for a,b in product(range(1,5),repeat=2):
        assert abs(int(a+b>=6)-int(a==4)-int(b==4))<=int(2 not in (a,b))
    out = defaultdict(lambda: defaultdict(list))
    for seed in range(4096):
        z = word(seed)
        k,_,_ = degree_test(z)
        out[signature(z)][k].append(z)
    sizes = Counter(max(group)-min(group) for group in out.values())
    assert sizes=={0:104,16:1}
    hi,lo = word(encode(HIGH)),word(encode(LOW))
    key = signature(hi)
    assert key==signature(lo)
    group = out[key]
    assert set(group)=={0,16}
    for k,t in [(0,lo),(16,hi)]:
        assert set(group[k])==translations(t) and len(group[k])==24
    assert degree_test(hi)==(16,(0,8,12,0,4),0)
    assert degree_test(lo)==(0,(4,0,12,8,0),0)
    assert direct_energy(encode(HIGH))==(144,96)
    assert direct_energy(encode(LOW))==(144,0)
    # Compare actual labelled patterns on every subset of size up to three
    # in the translation quotient. Repeated positions only reduce the order.
    count = 0
    for size in (1,2,3):
        for sites in combinations(range(24),size):
            def histogram(z):
                return Counter(tuple(z[shifted(G[i],d)] for i in sites) for d in G)
            assert histogram(hi)==histogram(lo)
            count += 1
    print("Seeds: 4096. Full pair signatures: 105. Exact scores: 104. Ambiguous: 1.")
    print("Signature by j, in units of 1/24:",key[:12],key[12:])
    print("Only ambiguous case: two translation orbits, each of size 24.")
    print("Labelled frequency comparisons:",count)
    print("Direct 12x12 energy changes: 96/288 vs 0/288. Half-gap:",Q(96,576))


if __name__=="__main__":
    main()
