#!/usr/bin/env python3
"""Generate the binary samples with rational pixel arithmetic and audit the geometry.

Default: two exact finite checks. Use --side and --alpha to test another size.
The limiting conductivity claim is separate; this code does not solve a PDE.
"""
from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from math import floor,ceil


def require(ok,msg):
    if not ok:
        raise ArithmeticError(msg)


def rot(x,y,j):
    for _ in range(j%4):
        x,y = -y,x
    return x,y


def generate(L,alpha):
    require(L%2==0 and L>=4 and 0<alpha<F(1,2),"range")
    delta = F(1,2)-alpha
    lam = min(delta/3,F(1,40))
    r = lam/3
    s = ceil(L*alpha)
    require((F(1,2)-8*r)*L-1 > s-1,
            "rounding: use a larger even L to ensure separation")
    m = floor((F(1,4)+lam)*L)+F(1,2)
    n = floor(F(L,4)+F(1,2))
    R = L*r
    edits = [dict() for _ in range(4)]
    for sign in (-1,1):
        x0,y0 = m+sign*lam*L,n
        for x in range(ceil(x0-R),floor(x0+R)+1):
            for y in range(ceil(y0-R),floor(y0+R)+1):
                if (x-x0)**2+(y-y0)**2>R**2:
                    continue
                for j in range(4):
                    a,b = rot(x,y,j)
                    key = (a%L,b%L)
                    require(key not in edits[j],"overlap inside cluster")
                    edits[j][key] = (sign==1)
    for j in range(4):
        dx,dy = rot(int(-2*m),int(-2*n),j)
        require((dx+dy)%2==1,"checkerboard shift")
        opp = edits[(j+2)%4]
        moved = {((a+dx)%L,(b+dy)%L):not z for (a,b),z in edits[j].items()}
        require(opp==moved,"opposite-cluster match")
    all_edits = {p:z for box in edits for p,z in box.items()}
    require(len(all_edits)==sum(map(len,edits)),"overlap")
    require(all(all_edits[(-y%L,x)]==z for (x,y),z in all_edits.items()),"C4")
    delta_area = sum(int(z)-(x+y)%2 for (x,y),z in all_edits.items())
    require(delta_area==0,"equal phases")
    return s,r,all_edits


def full_deck(L,s,edits):
    # Exact bit strings, no probabilistic hashing. Count windows also over seams.
    rows = []
    for y in range(L):
        row = sum(int(edits.get((x,y),(x+y)%2))<<x for x in range(L))
        rows.append(row | (row<<L))
    universe = (1<<(s*s))-1
    mask = (1<<s)-1
    counts = Counter()
    for x in range(L):
        col = [(r>>x)&mask for r in rows]
        word = sum(v<<(s*j) for j,v in enumerate(col[:s]))
        for y in range(L):
            counts[word] += 1
            word = (word>>s)|(col[(y+s)%L]<<(s*(s-1)))
    require(sum(counts.values())==L*L,"starts")
    require(all(counts[w^universe]==n for w,n in counts.items()),"complement histogram")
    return len(counts)


def check(L,alpha,full):
    s,r,edits = generate(L,alpha)
    print(f"L={L}  alpha={alpha}  s={s}  disk radius in pixels={r*L}  assigned pixels={len(edits)}")
    if full:
        patterns = full_deck(L,s,edits)
        print(f"  all {L*L} oriented starts counted; {patterns} distinct patterns")
    else:
        print("  exact cluster and separation test; full histogram not enumerated")
    print("  limiting bound only, 1300 r^6 =",1300*r**6)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--side",type=int)
    p.add_argument("--alpha",type=F,default=F(49,100))
    p.add_argument("--full",action="store_true",help="enumerate the whole histogram; small L only")
    a = p.parse_args()
    if a.side is None:
        check(120,F(2,5),True)
        check(3600,F(49,100),False)
    else:
        check(a.side,a.alpha,a.full)
    print("PASS: finite data identities, no finite-size conductivity certificate.")


if __name__=="__main__":
    main()
