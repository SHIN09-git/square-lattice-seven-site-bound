#!/usr/bin/env python3
"""Optional independent floating-point multipole check, not a certificate.

Only the standard library. Expands the periodic kernel as a sum of horizontal
rows, then solves the disk equations on complex harmonic polynomials.
"""
import cmath
import math

pi = math.pi


def W_pair(z):
    w,d = -pi*pi/3,0j
    for j in range(-10,11):
        a = pi*(z+1j*j)
        x = pi*pi/cmath.sin(a)**2
        w += x
        d -= 2*pi*x/cmath.tan(a)
        if j:
            w -= pi*pi/cmath.sin(pi*1j*j)**2
    return w,d


G2 = 4*W_pair(.5)[0].real**2


def coefficients(z,n):
    # W''=6W^2-g2/2, for the square lattice g3=0.
    if z==0:
        # Regular part W(z)-z^-2
        a = [0j,0j,G2/20,0j,0j]
        for k in range(3,n-1):
            a.append(6*sum(a[i]*a[k-i] for i in range(k+1))/((k+2)*(k+1)-12))
    else:
        a = list(W_pair(z))
        for k in range(n-1):
            a.append((6*sum(a[i]*a[k-i] for i in range(k+1))-(G2/2 if k==0 else 0))
                     /((k+2)*(k+1)))
    return a


def response(lam,n,shift=1):
    r = lam/3
    spec = [((1j**j)*(.25+.25j+lam*(shift+s)),.6*s)
            for j in range(4) for s in (1,-1)]
    # Complex vector Ex+i Ey as a polynomial in conjugate disk coordinate.
    # The disk mean of z^p * conjugate(z)^m is delta_{p,m}/(m+1).
    entries = []
    for j,(z,b) in enumerate(spec):
        for l,(w,_) in enumerate(spec):
            u = z-w
            u -= complex(round(u.real),round(u.imag))
            c = coefficients(u,2*n)
            for k in range(n+1):
                for m in range(n+1):
                    coeff = b*r**(2+k+m)*(-1)**m*math.comb(k+m,k)*c[k+m].conjugate()/(m+1)
                    entries.append((j*(n+1)+k,l*(n+1)+m,coeff))
    src = [b if k==0 else 0j for _,b in spec for k in range(n+1)]
    term = src
    out = []
    for order in range(1,21):
        nxt = [0j]*len(src)
        for j,l,c in entries:
            nxt[j] += c*term[l].conjugate()
        term = nxt
        if order%2==0:
            out.append(pi*math.fsum(v.real for v in term[::n+1])/r**4)
    return out[0],math.fsum(out)


def main():
    print("lambda      order   2nd reflection/r^6   summed Cayley/r^6")
    for lam in [1/40,1/60,1/300]:
        a = []
        for n in [3,6,10]:
            first,y = response(lam,n)
            a.append(y)
            print(f"{lam:.8f}  {n:2}       {first:16.7f}   {y:17.7f}")
        print(f"  last refinement shift: {a[-1]-a[-2]:+.3g}")
        if abs(a[-1]-a[-2])>.1 or a[-1]<=1300:
            raise ArithmeticError("multipole diagnostic")
    base = response(1/40,10,0)[1]
    print(f"unshifted reference/r^6 at lambda=1/40: {base:.6g}")
    if abs(base)>1e-4:
        raise ArithmeticError("translation reference")
    print("PASS: diagnostic only, not an interval enclosure or a finite grid test.")


if __name__=="__main__":
    main()
