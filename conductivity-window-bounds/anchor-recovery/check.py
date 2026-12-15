#!/usr/bin/env python3
"""Integer checks for the anchor-count argument and the four-corner obstruction.

By default exhaust all C4 binary arrays at L=2,4,6, including both center
classes and arbitrary phase fractions. --eight adds equal-area arrays at L=8.
Only Python's standard library. No random hashes or floating comparisons.
"""
from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from itertools import product


def require(ok, why):
    if not ok:
        raise ArithmeticError(why)


def arrays(n, half):
    # Centers are (half/2,half/2). Enumerate rotations about this fixed point.
    seen = set()
    blocks = []
    for y,x in product(range(n),repeat=2):
        if (x,y) in seen:
            continue
        block = set()
        for _ in range(4):
            block.add((x,y))
            x,y = (half-y)%n,x
        seen |= block
        blocks.append(sum(1 << (x+n*y) for x,y in block))
    require(sum(blocks)==(1<<(n*n))-1, "partition")
    bits = 0
    for k in range(1 << len(blocks)):
        if k:  # Gray code
            bits ^= blocks[(k & -k).bit_length()-1]
        if n!=8 or 2*bits.bit_count()==n*n:
            yield tuple((bits >> (n*y)) & ((1<<n)-1) for y in range(n))


def corners(a,s):
    # Return all oriented s-square patterns in start order (x outermost).
    n = len(a)
    mask = (1<<s)-1
    out = []
    for x in range(n):
        col = [((r | r<<n)>>x)&mask for r in a]
        v = sum(col[i] << (i*s) for i in range(s))
        for y in range(n):
            out.append(v)
            v = (v>>s) | col[(y+s)%n] << (s*(s-1))
    return out


@lru_cache(maxsize=65536)
def rot(t,m):
    # (x,y) -> (m-1-y,x)
    return sum(((t >> (x+m*y)) & 1) << (m-1-y+m*x)
               for x in range(m) for y in range(m))


def anchors(a, half, s, patterns):
    n,N = len(a),len(a)//2
    m = s if (s+half)%2 else s-1
    if not m:
        return 0
    z = (half-m+1)//2
    ordered = patterns if m==s else corners(a,m)
    fixed = [ordered[((z+x)%n)*n + (z+y)%n]
             for x,y in [(0,0),(N,N),(N,0),(0,N)]]
    require([rot(t,m) for t in fixed]==[fixed[i] for i in (0,1,3,2)], "anchor rotations")
    counts = Counter(ordered)
    for p,c in counts.items():
        r = rot(p,m)
        if rot(r,m)==p:
            require((c-fixed.count(p))%(4 if p==r else 2)==0,"anchor residues")
    return m


def register(table,deck,a):
    # Store exact deck keys; retain one image for each translation class.
    group = table.setdefault(tuple(sorted(deck)),[])
    if group:
        translates = set(corners(a,len(a)))
        if any(v in translates for v in group):
            return
    n = len(a)
    group.append(sum(v<<(n*y) for y,v in enumerate(a)))


def test(n):
    N = n//2
    middle = N+1
    top = (3*n+3)//4
    tables = {s:{} for s in {middle,top}}
    total,comp = 0,0
    for half in (0,1):
        for a in arrays(n,half):
            total += 1
            for s in sorted({N,middle,top}):
                pats = corners(a,s)
                m = anchors(a,half,s,pats)
                if s in tables:
                    register(tables[s],pats,a)
                if m and s<=middle:
                    hist = Counter(pats)
                    mask = (1<<(s*s))-1
                    if all(hist[t^mask]==c for t,c in hist.items()):
                        comp += 1
                        full = corners(a,n)
                        inverted = full[0]^((1<<(n*n))-1)
                        dist = min((v^inverted).bit_count() for v in full)
                        require(dist<=max(0,4*(n*n-4*m*m)), "complement discrepancy")
    for s,table in tables.items():
        worst = max(map(len,table.values()))
        require(worst<=(1 if s==top else 2), "too many classes")
        print(f"L={n}, s={s}: {len(table)} decks, at most {worst} observed translation class(es)")
    print(f"  arrays before quotient: {total}; complement-deck checks: {comp}")


def obstacle():
    def tile(a,b):
        return ((a,a,b,-b),(a,a,-b,b),(-b,b,-a,-a),(b,-b,-a,-a))
    def field(f,offsets):
        return [product_at(f,x,y,offsets) for x,y in product(range(4),repeat=2)]
    def product_at(f,x,y,offsets):
        out = 1
        for i,j in offsets:
            out *= f[(y+j)%4][(x+i)%4]
        return out
    def binary(f):
        return tuple(sum((v>0)<<j for j,v in enumerate(r)) for r in f)
    offsets = [(1,0),(2,0),(0,1),(1,1)]
    grid = tuple(product(range(4),repeat=2))
    for a,b in product((-1,1),repeat=2):
        f,g = tile(a,b),tile(-a,b)
        require(Counter(corners(binary(f),2))==Counter(corners(binary(g),2)),"2x2")
        for k in (1,2,3):
            for ext in product(grid,repeat=k-1):
                points = ((0,0),)+ext
                require(sum(field(f,points))==sum(field(g,points)),"low-order statistics")
        require(field(f,offsets)==[a*b]*16 and field(g,offsets)==[-a*b]*16,"four-point test")
    print("4x4 obstruction: all signs; two- and three-point counts agree; four-point sums +16/-16.")


if __name__=="__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--eight",action="store_true",help="also test L=8 at equal area (slower)")
    options = parser.parse_args()
    obstacle()
    for n in ([2,4,6,8] if options.eight else [2,4,6]):
        test(n)
    print("PASS: finite checks only. See THEOREM.md for the general proof.")
