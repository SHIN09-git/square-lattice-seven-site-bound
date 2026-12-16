"""Trial functions uniform in 0 < sqrt(eta) <= 1/199. Only the proposer uses floats."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import coo_matrix, eye, vstack
from scipy.sparse.linalg import spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'five-deck-conductivity'))
from samples import images

if not __debug__:
    raise RuntimeError("assertions required")

EPS = F(1, 199)
SCALE = 10**5


def propose(g, sign, eps=EPS):
    """One affine-periodic potential per lifted high cluster, free low sites and midpoints."""
    L = len(g)
    cells = list(product(range(L), repeat=2))

    def high(i, j):
        return g[i % L][j % L] == sign

    centers = {}
    count = 0
    for i, j in cells:
        if not high(i, j) or (i, j) in centers:
            continue
        queue = [(i, j)]
        centers[i, j] = count, 0
        for u, v in queue:
            for a, b in ((u+1, v), (u-1, v), (u, v+1), (u, v-1)):
                if not high(a, b):
                    continue
                key = a % L, b % L
                value = count, -(b//L)*L
                if key not in centers:
                    centers[key] = value
                    queue.append((a, b))
                else:
                    assert centers[key] == value
        count += 1
    for i, j in cells:
        if not high(i, j):
            centers[i, j] = count, 0
            count += 1

    def at(i, j):
        p, q = centers[i % L, j % L]
        return p, q+(j//L)*L

    free = {}

    def middle(u, v):
        nonlocal count
        if high(*u):
            return at(*u)
        if high(*v):
            return at(*v)
        a, b = u
        c, d = v
        key = ((a % L, b % L), (c % L, d % L))
        if key not in free:
            free[key] = count
            count += 1
        return free[key], (b//L)*L

    def diff(u, v, w=None):
        return [(1, u), (-1, v)] if w is None else [(1, u), (-0.5, v), (-0.5, w)]

    contact, ordinary, outside = [], [], []
    vertices = {}
    for i, j in cells:
        sites = [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]
        ones = [u for u in sites if high(*u)]
        edges = []
        for k in range(4):
            a, b = sites[k], sites[(k+1) % 4]
            edges.append(middle(min(a, b), max(a, b)))
        if len(ones) == 2 and ones[0][0] != ones[1][0] and ones[0][1] != ones[1][1]:
            va, vb = [at(*u) for u in ones]
            contact.append(diff(va, vb))
            outside.extend(diff(at(*u), va, vb) for u in sites if not high(*u))
        else:
            if ones:
                vertex = at(*ones[0])
            else:
                vertex = count, 0
                count += 1
            vertices[i, j] = vertex
            for k, u in enumerate(sites):
                if not high(*u):
                    for m in [edges[k-1], edges[k]]:
                        ordinary.append(diff(m, vertex))
                        ordinary.append(diff(at(*u), m))

    def block(rows):
        row, col, val, rhs = [], [], [], []
        for t, pairs in enumerate(rows):
            rhs.append(sum(v*e for v, (k, e) in pairs))
            for v, (k, e) in pairs:
                row.append(t)
                col.append(k)
                val.append(v)
        return coo_matrix((val, (row, col)), shape=(len(rows), count)).tocsr(), np.array(rhs)

    A, X = block(contact)
    B, Y = block(ordinary)
    C, Z = block(outside)
    h = float(1+4*eps+eps**2/6)
    m, u = np.sqrt(float(eps)/h*np.array([0.5, 6]))
    M, rhs = vstack([A, m*B, u*C]), np.r_[X, m*Y, u*Z]
    x = spsolve(M.T @ M+eye(count)*1e-11, -M.T @ rhs)

    def tick(pair):
        index, jump = pair
        return round(float(x[index])*SCALE)+SCALE*jump

    fields = {}
    for i, j in cells:
        fields[i, j] = (tick(at(i, j)),
                        tick(middle((i, j), (i, j+1))),
                        tick(middle((i, j), (i+1, j))),
                        tick(vertices[i, j]) if (i, j) in vertices else None)
    return fields


def check(g, sign, fields):
    """Verify seams, continuity and a uniform energy bound independently, using Python integers."""
    L = len(g)

    def at(i, j, k):
        x = fields[i % L, j % L][k]
        assert type(x) is int
        return x+(j//L)*L*SCALE

    d2, linear, off = 0, 0, 0
    for i, j in product(range(L), repeat=2):
        sites = [(i, j), (i, j+1), (i+1, j+1), (i+1, j)]
        high = [g[a % L][b % L] == sign for a, b in sites]
        c = [at(a, b, 0) for a, b in sites]
        m = [at(i, j, 1), at(i, j+1, 2), at(i+1, j, 1), at(i, j, 2)]
        for k in range(4):
            if high[k]:
                assert m[k-1] == c[k] == m[k]
        if high[0] == high[2] != high[1] == high[3]:
            assert fields[i, j][3] is None
            a, b = [v for v, flag in zip(c, high) if flag]
            d2 += (a-b)**2
            off += sum((2*v-a-b)**2 for v, flag in zip(c, high) if not flag)
        else:
            w = at(i, j, 3)
            for k in range(4):
                if high[k]:
                    assert w == c[k]
                else:
                    for h in [m[k-1], m[k]]:
                        linear += (w-h)**2+(c[k]-h)**2
    area = (SCALE*L)**2
    G = F(d2, area)
    R = 4*G+F(linear+3*off, 2*area)
    return G, R


def main():
    for tag in 'ABC':
        g0, g1 = images(tag)
        # Upper bounds for reciprocal of larger K, and for smaller K.
        large, small = (g0, g1) if tag == 'A' else (g1, g0)
        bounds = []
        for g, sign in ((large, -1), (small, 1)):
            G, R = check(g, sign, propose(g, sign))
            assert G >= 0 and R >= 0
            bounds.append(G*(1+EPS**2/6)+R*EPS)
        a, b = bounds
        gap = 2*(1-a*b)/((1+a)*(1+b))
        assert gap > F(1, 100)
        print(tag, 'upper bounds x 10^5 (up):', [-(-q*10**5//1) for q in bounds],
              'oriented chi difference x 10^5 (down):', gap*10**5//1)


if __name__ == '__main__':
    main()
