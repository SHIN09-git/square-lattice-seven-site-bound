"""Exact arithmetic checks for the 3D noise construction (stdlib, Python >=3.10).
The large array is not built. The simultaneous all-tuple assertion is analytic.
"""
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import product, permutations
from math import comb, prod

AX = range(3)
CORNERS = list(product(range(2), repeat=3))


def endpoints(eta):
    return 2*(1+2*eta)/(5+eta), 2*eta*(2+eta)/(1+5*eta)


def directions(state):
    i = state.index(1) if sum(state) == 1 else state.index(0)
    return (i, i) if sum(state) == 1 else ((i+1) % 3, (i-1) % 3)


def final(state, mid, z):
    """Returns 6*H and f, conditional on the successive uniform symbols."""
    v = [2*x for x in state]
    if sum(state) in (1, 2):
        s, t = directions(state)
        v[s] += 2*(2*mid-1)
        if sum(v) in (2, 4):
            assert sum(v) == v[t]
            v[t] = 6*int(z < v[t]//2)
    assert sum(v) in (0, 6)
    return tuple(v), sum(v)//6


def check_ideal():
    # Equal weights even for unused phases.
    rows = [final(a, y, z) for a in CORNERS for y in range(2) for z in AX]
    n = len(rows)
    assert n == 48 and sum(f for _, f in rows) == n//2
    for i in AX:
        z = [(F(v[i]-1, 6), F(sum(v)-v[i]-2, 6), f) for v, f in rows]
        assert sum(p for p, _, _ in z) == sum(q for _, q, _ in z) == 0
        assert sum(p*q for p, q, _ in z) == 0
        assert sum(p*p for p, _, _ in z)/n == F(1, 12)
        assert sum(q*q for _, q, _ in z)/n == F(1, 6)
        for eta in [F(i, 11) for i in range(1, 11)]+[F(1, 10**6), F(99, 100)]:
            u, v = endpoints(eta)
            d, h = 3*(1-eta)/(1+2*eta), 6*(1-eta)/(1+5*eta)
            res = sum((1+d*q)**2/(1 if f else eta) for _, q, f in z)/n
            pri = sum((1+h*p)**2*(eta if f else 1) for p, _, f in z)/n
            assert res == 1/u and pri == v
            assert u-v == 2*(1-eta)**3/((5+eta)*(1+5*eta))
    assert (173-148)**2 > 14**2*3 and (45-33)**2 > 8**2*2
    print("Ideal phases: 48 terminal states x 3 axes x 12 contrasts, exact U^-1 and V")


def subgroups(indices, points, step):
    out = defaultdict(list)
    for z in indices:
        out[tuple(a//step for a in points[z])].append(z)
    return list(out.values())


def multiply(left, right):
    # Independent words on disjoint position sets, stored as integer masks.
    out = Counter()
    for x, a in left.items():
        for y, b in right.items():
            assert x & y == 0
            out[x | y] += a*b
    return out


def law(points, live):
    # A deliberately small period hierarchy for checking the local law.
    # a=24, T=12, b=6, F=3, c=1; one coarse group.
    # live is 0,1,2 or None (no layer frozen).
    n = len(points)
    groups = subgroups(range(n), points, 12)
    result = Counter()
    for phase in product(range(0, 48, 12), repeat=3):
        coarse = Counter({0: 1})
        for mid in groups:
            anchor = points[mid[0] if live in (0, None) else 0]
            state = tuple(int((anchor[i]+phase[i]) % 48 < 24) for i in AX)
            i, j = directions(state) if sum(state) in (1, 2) else (0, 0)
            midlaw = Counter()
            for shift in range(0, 12, 3):
                sublaw = Counter({0: 1})
                for fine in subgroups(mid, points, 3):
                    loc = points[fine[0] if live in (1, None) else mid[0]]
                    y = int((loc[i]+shift) % 12 < 6)
                    fl = Counter()
                    for b in AX:
                        w = 0
                        for k in fine:
                            p = points[k if live in (2, None) else fine[0]]
                            z = (p[j]+b) % 3
                            w += final(state, y, z)[1] << k
                        fl[w] += 1
                    sublaw = multiply(sublaw, fl)
                midlaw.update(sublaw)
            coarse = multiply(coarse, midlaw)
        result.update(coarse)
    count = 64*4**len(groups)*3**len(subgroups(range(n), points, 3))
    assert sum(result.values()) == count
    dist = sum(abs(result[w]-result[w ^ (2**n-1)]) for w in range(2**n))
    return F(dist, 2*count)


def check_laws():
    points = [(1, 0, 1), (2, 0, 1), (1, 2, 2), (4, 0, 1), (8, 3, 1),
              (14, 5, 0), (14, 5, 2), (22, 1, 4), (27, 1, 8)]
    for live in range(3):
        assert law(points, live) == 0
    d = law(points, None)
    assert d > 0
    print("One nine-point stress test, all phase assignments: three frozen TVs = 0;",
          "unfrozen TV =", d)


def add_wave(nodes, origin, length, t, i, vals):
    """Add 216*lambda*G at all integer nodes. vals are 6*g."""
    assert len(vals) == length and sum(vals) == 0
    g = [0]
    for v in vals:
        g.append(g[-1]+v)
    assert 36 % (t*t) == 0
    for q in product(range(1, length), repeat=3):
        pos = tuple(o+x for o, x in zip(origin, q))
        weight = prod(min(t, q[k], length-q[k]) for k in AX if i != k)
        nodes[pos][i] += g[q[i]]*weight*(36//(t*t))


def wave(x, t, phase):
    return int((x+phase) % (2*t) < t)


def small_block(seed):
    # Compressed test for the local fields, not the theorem's M, N scaling.
    # A=12,a=6,T=6,b=3,F=3,c=1. All increments have integer periods.
    nodes = defaultdict(lambda: [0]*3)
    voxels = {}
    coarse_phase = [6*((seed >> i) & 1) for i in AX]
    for i in AX:
        add_wave(nodes, (0, 0, 0), 12, 6, i,
                 [2*wave(x, 6, coarse_phase[i])-1 for x in range(12)])
    for m in CORNERS:
        origin = tuple(6*x for x in m)
        state = tuple(wave(origin[i], 6, coarse_phase[i]) for i in AX)
        mixed = sum(state) in (1, 2)
        i, j = directions(state) if mixed else (0, 0)
        s = 3*((seed+sum(m)) % 2)
        if mixed:
            add_wave(nodes, origin, 6, 3, i, [4*wave(x, 3, s)-2 for x in range(6)])
        for f in CORNERS:
            pos = tuple(o+3*x for o, x in zip(origin, f))
            y = wave(3*f[i], 3, s)
            sh = (seed+f[0]+2*f[1]+f[2]+sum(m)) % 3
            if mixed and (sum(state) == 1) == bool(y):
                num = 2 if y else 1
                add_wave(nodes, pos, 3, 1, j,
                         [6*int((x+sh) % 3 < num)-2*num for x in AX])
            for z in product(AX, repeat=3):
                loc = tuple(a+b for a, b in zip(pos, z))
                assert loc not in voxels
                voxels[loc] = final(state, y, (z[j]+sh) % 3)[1]
    assert len(voxels) == 12**3 and sum(voxels.values()) == 12**3//2
    return nodes, voxels


# Exact integral of a trilinear interpolant squared on the unit cube:
# tensor product of the two-node mass [[2,1],[1,2]] / 6.
MASS = [[2**(3-(i ^ j).bit_count()) for j in range(8)] for i in range(8)]


def integral_numerator(vals):
    return sum(sum(c*x for c, x in zip(row, vals))*v for row, v in zip(MASS, vals))


def check_fields(seed):
    nodes, voxels = small_block(seed)
    # eta=1/4 gives d=3/2, h=2; field samples scaled by 432.
    for i in AX:
        avg_j, avg_e = [0]*3, [0]*3
        res = pri = 0
        faces = {}
        for pos, high in sorted(voxels.items()):
            box = [nodes[tuple(a+b for a, b in zip(pos, p))] for p in CORNERS]
            # D[axis of potential][partial][corner], times 216
            D = [[[box[v | (4 >> k)][j]-box[v & ~(4 >> k)][j]
                   for v in range(8)] for k in AX] for j in AX]
            E = [[432*int(i == j)+4*t for t in D[i][j]] for j in AX]
            J = [[432+3*sum(D[k][k][v] for k in AX if k != i)
                  if i == j else -3*D[j][i][v] for v in range(8)] for j in AX]
            for v in range(8):
                assert sum(r[v]**2 for r in E) < 173*432**2
                assert sum(r[v]**2 for r in J) < 45*432**2
            for k in AX:
                avg_j[k] += sum(J[k])
                avg_e[k] += sum(E[k])
                res += (1 if high else 4)*integral_numerator(J[k])
                pri += (1 if high else 4)*integral_numerator(E[k])
                # J normal and E tangential traces must agree, including seams.
                for side in (0, 1):
                    index = tuple((x+side*(j == k)) % 12 for j, x in enumerate(pos))
                    data = tuple((J[k][v], *(E[j][v] for j in AX if j != k))
                                 for v, p in enumerate(CORNERS) if p[k] == side)
                    name = (index, k)
                    if name in faces:
                        assert faces.pop(name) == data
                    else:
                        faces[name] = data
            # Distributional divergence inside every voxel at all corners.
            for v in range(8):
                assert sum(J[k][v | (4 >> k)]-J[k][v & ~(4 >> k)] for k in AX) == 0
        assert not faces
        assert avg_j == avg_e == [len(voxels)*8*432*(k == i) for k in AX]
        norm = len(voxels)*432**2*216
        r, p = F(res, norm), F(pri, 4*norm)
        u, v = endpoints(F(1, 4))
        assert r >= 1/u and p >= v
        print("Compressed block", seed, "axis", i, "resistive / primal energies", r, p)


def operations(L):
    shift = 0 if L//2 % 2 else -1
    for order in permutations(AX):
        for signs in product((-1, 1), repeat=3):
            yield (lambda p, o=order, s=signs:
                   tuple((p[k] if sign > 0 else shift-p[k]) % L
                         for k, sign in zip(o, s)))


def check_geometry():
    for L in (6, 8):
        xyz = list(product(range(L), repeat=3))
        group = list(operations(L))
        assert len(group) == 48
        for g in group:
            counts = Counter(tuple((a-b) % L for a,b in zip(g(p), p)) for p in xyz)
            if len(counts) == 1:
                assert counts[(0,0,0)] == L**3
            else:
                assert max(counts.values()) <= 2*L**2
    for p in (16, 17, 18, 19):
        L, S = 2*p, 2
        eps = p % 2
        Q = (p-eps)//S
        left = eps + (p-eps-Q*S)//2
        count = Counter()
        reg = {}
        filler = {}
        for z in product(range(L), repeat=3):
            reps = tuple(min(t, (eps-1-t) % L) for t in z)
            rank = tuple(sorted(divmod(t-left, S) for t in reps))
            if rank[0][0] >= 0 and rank[-1][0] < Q and len({i for i, _ in rank}) == 3:
                reg[z] = rank
                count[rank] += 1
            else:
                filler[z] = int(sum(2*t < p-1+eps for t in reps) >= 2)
        assert len(count) == comb(Q, 3)*S**3 and set(count.values()) == {48}
        assert 2*sum(filler.values()) == len(filler)
        for z, f in filler.items():
            assert filler[tuple((t+p) % L for t in z)] == 1-f
        for g in operations(L):
            assert all(reg[g(z)] == r for z, r in reg.items())
            assert all(filler[g(z)] == f for z, f in filler.items())
    print("Geometry: all 48 symmetries, all points for L=32,34,36,38; collision fibres L=6,8")


def check_large():
    M, N, K = 10**14, 20000, 8
    Q, B, eta = N**3, 96*M, F(1, 10**6)
    L = 12*M*Q*B**(3*N-1)
    power = 10**958948
    assert power <= L < 10*power
    assert comb(Q, 3) >= N**3
    # log 10<3, log 2<1. All remaining checks are rational.
    assert F((2*Q)**3, 24*K*K*N**4) > K+1+9*(K-1)*958949
    # 1+2*sqrt(18M)/(sqrt(96M)-1) <= 2 for every integer M>=1:
    assert (96-72-1)**2 > 4*72
    m = comb(K, 2)
    lam = F(3*Q-2, Q*Q)
    tv = F(48*m*m+2**K, N*N)+F(188*m, 2*Q)+K*lam
    u, v = endpoints(eta)
    high = 1/(1/u+(F(135,M)+lam)/eta)
    low = v+F(519,M)+lam
    assert tv < F("0.000095")
    assert high > F("0.4000004") and low < F("0.00000399999")
    assert high/low > F("100000.4")
    print("K=8, digits(L)=958949; exact TV bound", tv)
    print("k_s >=", high, "; k_-s <=", low, "; ratio >=", high/low)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O so assertions are enabled.")
    check_ideal()
    check_laws()
    check_fields(0)
    check_fields(5)
    check_geometry()
    check_large()
    print("PASS")
