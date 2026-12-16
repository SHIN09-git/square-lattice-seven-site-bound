"""Exact checks for the rank construction; Python 3.10+, no libraries."""
from itertools import product

if not __debug__:
    raise RuntimeError("do not disable assertions")


def label(r, t):
    # 0-based: classes e_1,...,e_r, all-ones.
    return r if t >= (1 << r) - 2 else min(t, r-1)


def mask(r, i):
    return 1 << i if i < r else (1 << r) - 1


def shape(r, i):
    return (i, 3) if i < r else (0, 5)


def spin_pair(x):
    r = len(x)
    t = sum((u % 2) << j for j, u in enumerate(x))
    i = label(r, t)
    j, q = shape(r, i)
    z = x[j] % q
    wave = int(z == 0) - int(z == 1)
    if not wave:
        h = 1-2*(t % 2)
        return h, h
    if i < r:
        h = x[i]//2
    else:
        h = sum(a//2 for a in x)
    step = (-1)**h * wave
    return step, -step if i == 0 else step


def frequencies(r):
    # CRT frequencies: y/4 on the high part and +/-1/q on the private part.
    for i in range(r+1):
        j, q = shape(r, i)
        a = [(mask(r, i) >> l) & 1 for l in range(r)]
        b = [2] + [0]*(r-1)
        if i == 0:
            b = [(-2-2*r) % 4] + [2]*(r-1)
        yield tuple((15*v + (l == j)*(60//q)) % 60 for l, v in enumerate(a))
        yield tuple((15*v - (l == j)*(60//q)) % 60 for l, v in enumerate(b))


def proof_checks(r):
    rows = [[] for _ in range(r+1)]
    balance = 0
    for t in range(1 << r):
        i = label(r, t)
        _, q = shape(r, i)
        rows[i].append(t)
        balance += (1-2*(t % 2))*(q-2)*(15//q)
    assert all(rows) and rows[0] == [0] and balance == 0
    # Integer real and imaginary parts of high-coordinate Fourier sums,
    # up to the common 2^r factor.
    vals = [(1, 0), (0, -1), (-1, 0), (0, 1)]
    for i, ts in enumerate(rows):
        h = mask(r, i)
        a = [vals[(t & h).bit_count() % 4] for t in ts]
        assert (sum(x for x, _ in a), sum(y for _, y in a)) != (0, 0)
        b = sum((-1)**((t.bit_count() + (r+1)*(t % 2))
                       if i == 0 else 0) for t in ts)
        assert b != 0
    fs = list(frequencies(r))
    assert len(fs) == 2*r+2 and not any(sum(u) % 60 for u in zip(*fs))
    # Optimize the total number of factors using only necessary conditions:
    # an odd A multiplicity in class i costs at least two factors of class i.
    costs = {(0, 0): 0}
    for i in range(r+1):
        updated = costs.copy()
        for (high, flips), n in costs.items():
            target = high ^ mask(r, i), flips ^ (i == 0)
            updated[target] = min(updated.get(target, 10**9), n+2)
        costs = updated
    assert costs[0, 1] == 2*r+2


def reduce60(poly):
    # Ascending coefficients of Phi_60: compute exactly, not a numerical FFT.
    for k in reversed(range(16, 60)):
        if poly[k]:
            v = poly[k]
            for j, c in [(16, 1), (14, 1), (10, -1), (8, -1), (6, -1),
                         (2, 1), (0, 1)]:
                poly[k-16+j] -= v*c
    assert not any(poly[16:])
    return tuple(poly[:16])


def direct(r):
    # Direct enumeration on the entire original group, not a CRT sampling.
    fs = list(frequencies(r))
    polynomials = [[[0]*60, [0]*60] for _ in fs]
    size1 = size2 = 0
    for x in product(range(60), repeat=r):
        left, right = spin_pair(x)
        size1 += (left < 0)
        size2 += (right < 0)
        if left > 0 and right > 0:
            continue
        for f, (a, b) in zip(fs, polynomials):
            k = sum(j*t for j, t in zip(x, f)) % 60
            a[k] += (left < 0)
            b[k] += (right < 0)
    assert size1 == size2 == 60**r//2
    signs = []
    for a, b in polynomials:
        u, v = reduce60(a), reduce60(b)
        assert any(u)
        if u == v:
            signs.append("+")
        else:
            assert all(x+y == 0 for x, y in zip(u, v))
            signs.append("-")
    assert signs == ["-"] + ["+"]*(2*r+1)
    print("r =", r, "set sizes", size1, size2, "zero-sum signs", "".join(signs))


if __name__ == "__main__":
    for r in range(2, 15):
        proof_checks(r)
    print("selector, balance, parity minimum and witness frequencies: r=2..14")
    direct(2)
    direct(3)
