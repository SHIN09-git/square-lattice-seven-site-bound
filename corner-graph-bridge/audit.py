"""Exact local/constant audit. Standard library, no samples of the contrast axis."""
from fractions import Fraction as F
from itertools import product

if not __debug__:
    raise RuntimeError("assertions required")


def add(a, b):
    n = max(len(a), len(b))
    return tuple(x+y for x, y in zip(a+(0,)*(n-len(a)), b+(0,)*(n-len(b))))


def mul(a, b):
    c = [0]*(len(a)+len(b)-1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            c[i+j] += x*y
    return tuple(c)


class R:
    """Unreduced outward-free rational functions of u, increasing powers."""
    def __init__(self, n, d=(1,)):
        self.n = n if isinstance(n, tuple) else (n,)
        self.d = d
        assert any(self.d)

    def __neg__(self):
        return R(tuple(-x for x in self.n), self.d)

    def __add__(self, y):
        y = rat(y)
        if y.d == self.d:
            return R(add(self.n, y.n), self.d)
        return R(add(mul(self.n, y.d), mul(self.d, y.n)), mul(self.d, y.d))

    __radd__ = __add__

    def __sub__(self, y):
        return self+(-y)

    def __rsub__(self, y):
        return -self+y

    def __mul__(self, y):
        y = rat(y)
        return R(mul(self.n, y.n), mul(self.d, y.d))

    __rmul__ = __mul__

    def __truediv__(self, y):
        y = rat(y)
        return R(mul(self.n, y.d), mul(self.d, y.n))

    def __rtruediv__(self, y):
        return rat(y)/self

    def __pow__(self, k):
        assert k >= 0
        out = R(1)
        for _ in range(k):
            out *= self
        return out

    def __eq__(self, y):
        return not any((self-y).n)


def rat(y):
    return y if isinstance(y, R) else R(y)


def constants(x):
    a = x*x
    p = (1-a)/(2*(1+a))
    C = (1-p*p/3)/(1-p)
    mu = 3*(1-x)**2/(8*(3+x))
    w = 7*x*(1-x)/(10*(1+x))
    c = (1+a)/2
    t = a/w
    r = t/c
    delta = c+a*(r+F(3, 2))-mu*(2+r)**2
    return C, mu, w, delta, t*(1+r/2)


def signs():
    u = R((0, 1))
    x = u/(1+u)
    C, mu, w, delta, T = constants(x)
    H = (u+1)*(2*u+1)*(4*u+3)*(2*u*u+2*u+1)**2*(4*u*u+2*u+1)
    J = 20*u**3+44*u**2+24*u+7
    P = (21, 44, 80, 54, 128, 800, 1360, 768)
    Q = (847, 6919, 21376, 20376, -36160, -23044, 537616,
         2063216, 3945408, 4618176, 3368960, 1410560, 256000)
    assert (C*(w+x*x/(1+x*x))-F(1, 2)+4*mu/(1+x*x)**2)*60*H == u*R(P)
    assert (F(11, 6)-C*(1+delta/T))*120*H*J == R(Q)
    Qplus = mul(Q, (1, 4, 6, 4, 1))
    assert min(P) > 0 and min(Qplus) > 0
    print("sign polynomials", len(P), len(Qplus), "minimum coefficients", min(P), min(Qplus))


def spectrum():
    x = R((0, 1))
    a = x*x
    p = (1-a)/(2*(1+a))
    I = range(4)
    for s in product((0, 1), repeat=4):
        A = [R(1) if h else a for h in s]
        T = [[R(-int(i == j)) for j in I] for i in I]
        for i in I:
            j = (i+1) % 4
            for k in (i, j):
                for h in (i, j):
                    T[k][h] += A[h]/(A[i]+A[j])
        assert sum(T[i][i] for i in I) == 0
        for i in I:
            assert sum(T[i]) == 1
            assert sum(T[i][j]*((-1)**j)/A[j] for j in I) == -((-1)**i)/A[i]
            for j in I:
                assert A[i]*T[i][j] == A[j]*T[j][i]
        ratio = 2 if s[0] == s[2] != s[1] == s[3] else sum(s) % 2
        assert sum(T[i][j]*T[j][i] for i in I for j in I) == 2+2*(ratio*p)**2
    print("16 phase patterns: weighted T, trace, two eigenvectors, trace square")


def polar(n):
    for i in range(n):
        for j in range(i+1):
            yield [int(t == i or t == j) for t in range(n)]


def angular(x, low):
    """Gradient Gram of rho^b v^j, for the correction, by monomial integration."""
    def gram(b, j, h, k):
        return ((b-j)*(h-k)/(j+k+1)+F(j*k, j+k-1 if j*k else 1))/(b+h)
    one = R(1)
    modes = [(x, 0, 1), (one, 0, -1)]
    if low:
        modes += [(x, 1, -1), (one, 1, 1)]
    self_energy = sum(y*z*gram(b, j, h, k)
                      for b, j, y in modes for h, k, z in modes)
    cross = [sum(y*gram(b, j, one, k) for b, j, y in modes) for k in (0, 1)]
    return self_energy, cross


def star():
    x = R((0, 1))
    hh, ll = angular(x, False), angular(x, True)
    # Half-amplitude F_i = +/-q/2; choose q twice a polarization coordinate.
    for row in polar(10):
        z, m, M, q = row[:4], row[4:8], row[8], 2*row[9]
        signs4 = (1, -1, -1, 1)
        U = sum(s*v for s, v in zip(signs4, m))
        extra = R(0)
        for i in range(4):
            energy, (cx, cy) = ll if i % 2 else hh
            A = x*x if i % 2 else R(1)
            for j in (i-1, i):
                b = (q//2)*signs4[j]
                extra += A*(energy*b*b+2*b*(cx*(m[j]-M)+cy*(z[i]-m[j])))
        assert extra == (1-x)**2*((x+3)*q*q/6-F(q*U, 2))
    for z in polar(4):
        V, m, n, c = z
        p, q, h = m-V, n-V, c-m-n+V
        q1 = p*p+q*q+(p+q)*h+F(2*h*h, 3)
        p1 = F(p*p+q*q+(c-m)**2+(c-n)**2, 2)
        assert q1 == p1-F(h*h, 3)
    for z in polar(8):
        V, f = z[:4], z[4:]
        cyc = range(4)
        m = [F(V[i]+V[i-1]+f[i-1]-f[i], 2) for i in cyc]
        b = F(sum(m), 4)
        h = [f[i]+f[i-1] for i in cyc]
        d = [V[i]-V[i-1]-h[i] for i in cyc]
        rhs = sum(F(d[i]**2, 4)+d[i]*h[i]+3*f[i]**2 for i in cyc)
        deficit = F((V[0]-V[1]+V[2]-V[3])**2, 4)+F(sum((f[i]-f[i-1])**2 for i in cyc), 2)
        assert rhs-sum((v-b)**2 for v in m) == deficit
    print("singular-star 55, Q1 10, dual-pixel 36 polarization identities")


if __name__ == '__main__':
    signs()
    spectrum()
    star()
