"""One direction of the sparse proxy; exact a posteriori graph and continuum bounds.
Each input is a square sign array, row y increasing upwards, field along columns (x).
Python 3.10+, scipy and numpy. Only candidate generation uses floating point.
"""
from fractions import Fraction as F
from itertools import product
from audit import constants

if not __debug__:
    raise RuntimeError("assertions required")


def factors(x):
    assert isinstance(x, F) and 0 < x < 1
    C, mu, w, delta, T = constants(x)
    D = 1+max(F(0), delta)/T
    assert 1 <= C <= F(11, 6) and 1 <= D and C*D <= F(11, 6)
    return C, D, mu, w


def propose(N, edges):
    import numpy as np
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import spsolve
    i, j, shift, w = zip(*edges)
    rows = np.arange(len(edges))
    col = np.r_[i, j]
    B = coo_matrix((np.r_[-np.ones(len(edges)), np.ones(len(edges))],
                    (np.r_[rows, rows], col)), shape=(len(edges), N)).tocsr()[:, 1:]
    W = diags([float(y) for y in w])
    mat = B.T @ W
    z = spsolve((mat @ B).tocsc(), -mat @ np.array(shift, dtype=float))
    assert np.isfinite(z).all()
    return [0.]+list(z)


def star(A, z, m, M, mu, diag, dual):
    E = sum(A[i]*((m[j]-M)**2+(z[i]-m[j])**2)/2
            for i in range(4) for j in (i-1, i))
    if diag:
        assert A[0] == A[2] != A[1] == A[3]
        U = m[2]-m[0]+(diag if dual else -diag)*(m[3]-m[1])
        E -= mu*U**2
    elif not dual:
        E -= sum(A[i]*(z[i]-m[i]-m[i-1]+M)**2 for i in range(4))/3
    assert isinstance(E, F) and E >= 0
    return E


def certificate(g, x, bits=46):
    """Square root x of the low coefficient is rational. Return exact enclosures."""
    C, D, mu, w = factors(x)
    a = x*x
    L = len(g)
    assert L >= 2 and all(len(row) == L and set(row) <= {-1, 1} for row in g)
    cells = list(product(range(L), repeat=2))

    def mat(i, j):
        return F(1) if g[i % L][j % L] == 1 else a

    def sites(i, j):
        return [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]

    def ix(i, j):
        return (i % L)*L+j % L

    edges, lookup, diag = [], {}, {}

    def put(key, u, v, weight):
        assert key not in lookup
        lookup[key] = len(edges)
        edges.append((ix(*u), ix(*v), v[1]//L-u[1]//L, weight))

    for i, j in cells:
        sw, se, ne, nw = sites(i, j)
        b, c, d, e = map(lambda p: mat(*p), (sw, se, ne, nw))
        put((i, j, 0), sw, se, 2*b*c/(b+c))
        put((i, j, 1), sw, nw, 2*b*e/(b+e))
        diag[i, j] = 0
        if b == d != c == e:
            diag[i, j] = 1 if b == 1 else -1
            put((i, j, 2), sw if b == 1 else nw, ne if b == 1 else se, w)

    scale = 1 << bits
    Z = [int(round(v*scale)) for v in propose(L*L, edges)]
    gram = F()
    currents, div = [], [0]*(L*L)
    for u, v, s, h in edges:
        jump = Z[v]-Z[u]+s*scale
        gram += h*jump**2
        f = round(h*jump)
        currents.append(f)
        div[u] -= f
        div[v] += f
    # Exact divergence repair along a comb spanning tree.
    for i, j in reversed(cells[1:]):
        k = lookup[i, j-1, 0] if j else lookup[i-1, j, 1]
        u, v, _, _ = edges[k]
        assert v == ix(i, j)
        currents[k] -= div[v]
        div[u] += div[v]
        div[v] = 0

    check = [0]*(L*L)
    work, power = 0, F()
    for f, (u, v, s, h) in zip(currents, edges):
        check[u] -= f
        check[v] += f
        power += f*f/h
        work += f*s
    assert not any(check) and work > 0
    lo = max(a, work*work/power)
    hi = min(F(5, 4), gram/scale**2)
    assert lo <= hi

    def I(i, j, t=0):
        key = i % L, j % L, t
        return currents[lookup[key]] if key in lookup else 0

    def left(i, j):
        return I(i, j, 2) if diag[i % L, j % L] == 1 else 0

    def right(i, j):
        return I(i, j, 2)-left(i, j)

    # Face value at the bottom of each star. Top face minus bottom = diagonal current.
    H = {(0, 0): 0}
    for i, j in cells[1:]:
        if j:
            H[i, j] = H[i, j-1]-I(i, j, 1)+right(i, j-1)-left(i, j)
        else:
            H[i, j] = H[i-1, j]+I(i, j)+I(i-1, j, 2)
    py = sum(I(i, 0)+I(i, 0, 2) for i in range(L))
    px = sum(right(0, j)-left(0, j)-I(0, j, 1) for j in range(L))
    assert py == work

    def base(i, j):
        return H[i % L, j % L]+(j//L)*px+(i//L)*py

    def mid(i, j, s):
        if s:
            u, v = base(i, j-1)+right(i, j-1), base(i, j)+left(i, j)
        else:
            u, v = base(i, j), base(i-1, j)+I(i-1, j, 2)
        assert u-v == I(i, j, s)
        return F(u+v, 2)

    centers = {(i, j): (mid(i, j, 0)+mid(i, j-1, 0)+mid(i, j, 1)+mid(i-1, j, 1))/4
               for i, j in cells}

    U, V = F(), F()
    for i, j in cells:
        pts = sites(i, j)
        A = [mat(*v) for v in pts]
        z = [Z[ix(y, t)]+(t//L)*scale for y, t in pts]
        m = [(A[k]*z[k]+A[(k+1) % 4]*z[(k+1) % 4])/(A[k]+A[(k+1) % 4]) for k in range(4)]
        M = sum(b*v for b, v in zip(A, z))/sum(A)
        U += star(A, z, m, M, mu, diag[i, j], False)
        q = [centers[y % L, t % L]+(t//L)*px+(y//L)*py for y, t in pts]
        m = [mid(i, j, 0), mid(i, j+1, 1), mid(i+1, j, 0), mid(i, j, 1)]
        M = base(i, j)+F(I(i, j, 2), 2)
        V += star([a/b for b in A], q, m, M, mu, diag[i, j], True)

    assert U <= C*gram
    # The repaired currents need not be optimal. We integrate the actual trial
    # instead of invoking any stationarity identity for the approximate fields.
    trial_lo, trial_hi = a*work**2/V, U/scale**2
    kl, kh = max(a, lo/D, trial_lo), min(F(1), C*hi, trial_hi)
    assert 0 < kl <= kh <= 1
    return lo, hi, kl, kh


def bin16(lo, hi, x):
    """One byte for 1e-6 <= x^2 <= 1 and a 2% certified graph enclosure."""
    C, D, _, _ = factors(x)
    s = F(16, 15)
    assert F(1, 10**6) <= x*x <= lo <= hi <= F(51, 50)*lo
    j, h = 0, x*x
    while h*s <= lo:
        h *= s
        j += 1
    assert j < 218
    l, u = h/D, C*F(51, 50)*h*s
    assert l <= lo/D <= C*hi < u < 2*l
    return j, l, u
