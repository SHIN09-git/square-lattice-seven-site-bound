"""All even side lengths. Integer seam counts and all-displacement pair checks."""
from fractions import Fraction as Q

# For the difference in successful-bond counts use (2 L^2 - a L + b)/3.
AB = {0:(28,96),2:(30,136),4:(26,72),6:(28,102),8:(26,86),10:(26,84),
      12:(12,0),14:(22,36),16:(32,120),18:(24,48),20:(30,112),22:(30,100)}


def frames(L):
    assert L>=12 and L%2==0
    H = L//2
    width = 2*(L//6)
    def pair(x,y):
        s,j = (x-y)%L,y
        side,k = divmod(s,H)
        n,odd = divmod(k,2)
        sign = (-1)**side
        p = (-1)**(n+1)
        if odd:
            return sign*p,sign*p
        block = j//width
        q = (-1)**j
        if block<3:
            slot = (n-block)%3
            if slot==0:
                q = -p
            if slot==1:
                q = p
        return sign*q,-sign*q
    pairs = [pair(x,y) for y in range(L) for x in range(L)]
    return tuple(zip(*pairs))


def audit(z,L,full):
    assert len(z)==L*L and sum(z)==0
    # Check the actual half-turn, even when L/2 is odd.
    assert all(z[y*L+x]==-z[y*L+(x+L//2)%L] for y in range(L) for x in range(L))
    def neighbor(i,x,y):
        return (i//L+y)%L*L+(i%L+x)%L
    flags = [[neighbor(i,a,b) for a,b in ((1,0),(0,1),(-1,0),(0,-1))] for i in range(L*L)]
    d = [sum(z[i]!=z[j] for j in row) for i,row in enumerate(flags)]
    score = sum(z[i]!=z[j] and d[i]+d[j]>=6 for i,row in enumerate(flags) for j in row[:2])
    signature = []
    if full:
        # Exact bit-parallel correlation at every displacement, in Cartesian
        # coordinates. Sum over the rows after a cyclic shift of one row.
        rows = [sum((v==1)<<i for i,v in enumerate(z[y*L:y*L+L])) for y in range(L)]
        mask = (1<<L)-1
        for dx in range(L):
            shifted = [((r<<dx)|(r>>(L-dx)))&mask for r in rows]
            dup = shifted+shifted
            for dy in range(L):
                signature.append(sum((u^dup[i+dy]).bit_count() for i,u in enumerate(rows)))
    return score,signature


def check(L,full=True):
    a,b = frames(L)
    H = L//2
    for s in range(L):
        indices = [y*L+(s+y)%L for y in range(L)]
        assert len({a[i]+b[i] for i in indices})==1
        assert sum(a[i]-b[i] for i in indices)==0
    na,sa = audit(a,L,full)
    nb,sb = audit(b,L,full)
    assert sa==sb
    c,d = AB[L%24]
    assert 3*(na-nb)==2*L*L-c*L+d
    return na,nb


def main():
    # The proof that each residue gives a polynomial of degree at most two
    # is in even_sizes.md. Three sizes fix its coefficients.
    sizes = list(range(12,84,2))
    for L in sizes:
        check(L)
    for L in (84,86,96,118,128,194,256,382,512):
        a,b = check(L,L<=128)
        print(L,a,b,"half-gap",Q(a-b,4*L*L))
    print("Verified all 12 residue polynomials from three evaluations each.")
    print("Additional size checks: 9. Direct all-shift comparisons: 41 sizes.")


if __name__=="__main__":
    main()
