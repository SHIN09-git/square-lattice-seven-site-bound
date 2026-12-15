#!/usr/bin/env python3
"""Rational constant checks for the eight-disk half-window construction.

No floats in any comparison. The Green-function expansion, homogenization and
the connection of the inequalities to conductivity are proved in THEOREM.md.
"""
from fractions import Fraction as F


def require(ok,msg):
    if not ok:
        raise ArithmeticError(msg)


def lattice(x0,y0,n=10):
    # h=(x0+i y0)/2.  Sum the real (imaginary part vanishes in the full
    # lattice by symmetry) fourth inverse powers and their absolute values.
    re = ab = F(0)
    for x in range(-n,n+1):
        for y in range(-n,n+1):
            a,b = 2*x+x0,2*y+y0
            den = a*a+b*b
            re += F(16*(a**4-6*a*a*b*b+b**4),den**4)
            ab += F(16,den**2)
    # sup-norm shell m>n has 8m points, distance >=m-1/2;
    # sum_{m>n} m^-3 <=1/(2 n^2).
    tail = F(4,n*n)*F(2*n+2,2*n+1)**4
    return 6*(re-tail),6*(re+tail),ab+tail


def main():
    a0,a1,asum = lattice(1,0)
    d0,d1,dsum = lattice(1,1)
    require(max(asum,dsum)<40,"fourth-power absolute sum")
    require(188<a0<=a1<190 and -96<d0<=d1<-94,"derivative constants")
    require(280<a0-d1 and a1-d0<290,"derivative difference")
    require(8*(1+F(1,8)+F(1,27)+F(1,18))<10,"unshifted fourth sum")
    # For |z|<=1/8 the relevant geometric square ratios are 1/64, 1/16.
    def odd_sum(k,x):
        return (2*k+1)/(1-x)+2*x/(1-x)**2
    require(odd_sum(1,F(1,64))<4 and odd_sum(1,F(1,16))<4,"quadratic tails")
    require(odd_sum(2,F(1,16))<6,"quartic tail")
    require(4+F(10,4)*odd_sum(1,F(1,4))<17,"half-period value")
    require(17+4*40*F(1,8)**2<22 and 4*40*6<1200,"shifted estimates")
    print("188 < H_axis < 190; -96 < H_diagonal < -94; 280 < difference < 290")

    # Upper bounds at the largest permitted lambda.
    e,l,b = F(1,3),F(1,40),F(3,5)
    require((4+2*e)*l<F(1,8),"Taylor disks")
    h = (2-2*e)**-2 + 8*l*l*22
    dh = 6*(200*(6+4*e)+1200*l*l*((4+2*e)**4+(2+2*e)**4))
    require(h<F(673,1000) and dh<11200,"block bounds")
    x = b*e*e*h
    tail = 2*dh*e**4*b*b*h**3*(4-3*x)/(1-x)**2
    require(x<F(45,1000) and tail<130,"reflection tail")
    def upper(B):
        H,G = F(673,1000),11200
        X = B*e*e*H
        return 2*G*e**4*B**2*H**3*(4-3*X)/(1-X)**2
    require(upper(1)<380 and upper(b)<130,"rounded Schur tail")
    require(4*3*(4*280-480-380)==3120,"all contrasts")
    print("Schur bound < 0.673; difference/lambda^4 < 11200")
    print("Higher term error < 380 (all contrasts); < 130 (b=3/5)")

    # In the second reflection use the disk mean, not a point sample.
    root = F(283,200)  # 1.415
    require(root*root>2,"sqrt(2)")
    s0 = 4*(root+e)**4+(2+e)**4+e**4
    sp = 2*(2*root+e)**4+3*(2+e)**4+(4+e)**4
    sm = 3*(2+e)**4+3*e**4
    e0 = 1200*l*l*s0
    ep,em = [1200*l*l*s+e0 for s in (sp,sm)]
    f0 = 40*(e*e+(2+e)**2)+100*(4*(root+e)**2+(2+e)**2+e**2)+e0
    err = 2*(ep+em)/(2-e)**2
    for z in (ep,em):
        err += l**4*(4*290+z)*(2*f0+4*290+z)
    require(err<480,"second reflection")
    # Since pi>3, the final constant is greater than this rational bound.
    lower = 4*3*b**3*(4*280-480-130)
    require(lower>1300,"normalized gap")
    print("second term error < 480; Cayley contrast > 1300 * radius^6 (b=3/5)")
    print("PASS: elementary rational bounds only.")


if __name__=="__main__":
    main()
