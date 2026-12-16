"""Exhaustive integer checks for the diagonal transport construction."""
from collections import Counter
from functools import lru_cache
from itertools import product

CYCLES = [
    (23, [21, 5], [168, 72]),
    (77, [12, 4], [130, 32]),
    (78, [6, 4], [48, 16]),
    (30, [10, 2], [65, 97]),
    (114, [32, 96], [8, 12]),
    (120, [64, 80], [134, 130]),
    (92, [88, 72], [162, 130]),
    (86, [20, 84], [129, 161]),
    (58, [40, 32], [132, 128]),
    (106, [64, 66], [16, 20]),
    (105, [96, 1, 65], [20, 22, 6]),
    (51, [51, 16, 18], [72, 8, 0]),
    (29, [24, 8], [130, 32]),
    (71, [66, 2], [40, 128]),
    (29, [20, 1], [160, 162]),
    (71, [65, 4], [160, 168]),
]


if not __debug__:
    raise RuntimeError("assertions must be enabled")

def rep(r, j):
    y = j % 4
    return ((r+j+2*(y//2)) % 4 + 4*(y%2), y//2)

def pix(z, r, j):
    k, p = rep(r, j)
    return ((z >> k) & 1) ^ p

def chi(s, z):
    return 1-2*((s & z).bit_count() % 2)

def score(z):
    def col(x,y):
        return pix(z, x-y, y)
    total=0
    for x,y,o in product(range(4),range(4),range(2)):
        a,b=col(x,y),col(x+1-o,y+o)
        if a==b:continue
        def degree(i,j,s):
            return sum(s!=col(i+u,j+v) for u,v in ((0,1),(0,-1),(1,0),(-1,0)))
        total+=degree(x,y,a)+degree(x+1-o,y+o,b)>=6
    return total

def rows():
    # Signs u,v are effective foreground signs, after the half-turn flip.
    for d,f,g in CYCLES:
        assert len(f)==len(g) in (2,3)
        assert all(0<=v<256 and (v&d)==v for v in f)
        assert all(0<=v<256 and (v&d)==0 for v in g)
        for i,w in enumerate(g):
            for u,v in product(range(2),repeat=2):
                bit=(u*d) ^ (v*(255-d))
                yield d, bit^f[i]^w, bit^f[(i+1)%len(f)]^w

def records():
    for d,p,q in rows():
        for c,alpha in product(range(2),repeat=2):
            yield p,q,(c*d)^((255-d)*alpha)


def check():
    mix=list(rows())
    assert sum(len(f) for d,f,g in CYCLES)==34
    assert len(mix)==136
    left=Counter(score(p) for d,p,q in mix)
    right=Counter(score(q) for d,p,q in mix)
    assert left=={14:64,8:48,24:24} and right=={6:128,0:8}
    assert sum(score(p)-score(q) for d,p,q in mix)==8*len(mix)
    print("periodic downhill counts per 32:",dict(left),dict(right))
    # Low 8 bits: active template. High 8 bits: guard sign on each support.
    # The fixed minus sign on the second half of the foreground tile cancels.
    diff=Counter()
    for p,q,bg in records():
        diff[p | (bg<<8)] += 1
        diff[q | (bg<<8)] -= 1
    checked=0
    for m in range(65536):
        if m.bit_count()<=5:
            assert sum(v*chi(m,z) for z,v in diff.items())==0
            checked+=1
    assert checked==6885
    print("mixed foreground / guard moments through order five:",checked)


ST=((0,0),(1,0),(-1,0),(0,-1),(0,1),(2,0),(1,-1),(1,1))


@lru_cache(maxsize=None)
def edge(tokens):
    # 0:7 foreground; 8:15 guard; 16 constant. the extra xor uses fixed cell signs.
    def value(w):
        bits=[((w>>k)&1)^flip for k,flip in tokens]
        return int(bits[0]!=bits[1] and
                   sum(v!=bits[0] for v in bits[2:5])+sum(v!=bits[1] for v in bits[5:])>=4)
    return sum(value(p|(bg<<8))-value(q|(bg<<8)) for p,q,bg in records())


def exact(A,B):
    a,b=8*A,4*B
    def token(r,j):
        if not 0<=r<a:
            return 16,j%2
        i,s=rep(r,j)
        return (i,s) if 0<=j<b else (8+i,0)
    total=0
    for r,j,vertical in product(range(-2,a+2),range(-2,b+2),range(2)):
        shape=tuple(token(r+(v-u if vertical else u-v),j+(u if vertical else v)) for u,v in ST)
        total+=edge(shape)
    return 6*total


def gap(A, B, m):
    return m*(52224*A*B - 34560*A - 19584*B + 12924)


def audit():
    for a,b in product((1,2,3),repeat=2):
        n=exact(a,b)
        assert n==gap(a,b,1)
        print("A, B, signed count:",a,b,n)
    assert 52224*2==544*192


if __name__=="__main__":
    check()
    audit()
