"""Finite steps of THEOREM.md. Standard library only. Use Python >=3.10."""
from itertools import combinations, product


def sub(s):
    """All submasks including zero."""
    t = s
    while True:
        yield t
        if not t:
            return
        t = (t-1) & s


def case(m, h, w, expect):
    full = (1 << m) - 1

    def shift(mask, d):
        d %= m
        return ((mask << d) & full) | (mask >> (m-d))

    def nbr(offsets):
        steps = {d % m for d in offsets}
        assert steps == {-x % m for x in steps}
        n = [0] * (full+1)
        for k in range(m):
            b = 1 << k
            e = sum(1 << ((k+j) % m) for j in steps)
            for i in range(b):
                n[b+i] = n[i] | e
        return n

    H, W = nbr(h), nbr(w)

    def counts(c_min, c_max, d_min, d_max):
        """Admissible cardinalities; discard only dominated pairs."""
        out = {}
        assert not (c_min & ~c_max or d_min & ~d_max)
        for extra in sub(c_max ^ c_min):
            c = extra | c_min
            d = d_max & ~W[c]
            if d_min & ~d:
                continue
            i, j = c.bit_count(), d.bit_count()
            out[i] = max(out.get(i, -1), j)
        best, ret = -1, []
        for i in sorted(out, reverse=True):
            if out[i] > best:
                ret.append((i, out[i]))
                best = out[i]
        assert ret
        return ret

    def upper(pairs, u, v):
        return max(u*x + v*y for x, y in pairs)

    checked, residual = 0, []
    for P in range(1, full+1):
        if min(shift(P, j) for j in range(m)) != P:
            continue
        S = full ^ H[P]
        for Q in sub(S):
            if P.bit_count() > Q.bit_count():
                continue
            R = full ^ H[Q]
            assert not (P & ~R or Q & ~S)
            if (4*P.bit_count() + R.bit_count())*4 <= 5*m:
                continue
            if (4*Q.bit_count() + S.bit_count())*4 <= 5*m:
                continue
            checked += 1
            low = counts(P, R, 0, Q)
            mid = counts(0, P, 0, Q)
            high = counts(0, P, Q, S)
            for u, v in [(0, 1), (1, 0), (1, 1), (1, 2), (2, 1)]:
                lhs = upper(low, u, v) + 3*upper(mid, u, v) + upper(high, u, v)
                if 4*lhs <= 5*m*(u+v):
                    break
            else:
                residual.append((P, Q, R, S))
    print("m", m, "H", h, "W", w, "checked", checked, "residual", residual)
    assert residual == expect
    return checked


def cycle():
    sets = [set(c) for k in range(2, 7) for c in combinations(range(6), k)]
    count = 0
    for a, b in product(sets, repeat=2):
        if any((x-y) % 6 in (0, 1, 5) for x in a for y in b):
            continue
        assert any(a == {x, (x+1) % 6} for x in range(6))
        assert {(x+3) % 6 for x in a} == b
        aa, bb = [c | {-x % 6 for x in c} for c in (a, b)]
        if not aa & bb:
            assert (aa, bb) in [({0, 1, 5}, {2, 3, 4}), ({2, 3, 4}, {0, 1, 5})]
        count += 1
    assert count == 6
    for a, b in product((-1, 0, 1), repeat=2):
        if abs(2*a+b) <= 1 and abs(a+2*b) <= 1:
            assert a+b == 0
    print("six-cycle ordered pairs", count, "ternary row test passed")


def triples():
    count = 0
    # (prime mod 12, number of values of z used)
    for r, size in [(5, 5), (7, 7), (11, 11),
                    (1, 12), (5, 12), (7, 12), (11, 12)]:
        fs = [{(z+r*k) % 3: (z+r*k) % 4 for k in range(3)} for z in range(size)]
        assert all(len(f) == len(set(f.values())) == 3 for f in fs)
        for x, y in combinations(range(3), 2):
            E = {(f[x], f[y]) for f in fs}
            # Each reverse pair gives the reversed graph.
            for _ in range(4):
                E |= {(i, j) for i, t in E for u, j in E if t == u}
            assert len(E) == 16
            count += 1
    print("strongly connected four-column graphs", count)
    assert count == 21


if __name__ == "__main__":
    assert __debug__, "do not use -O"
    case(2, (1,), (0, 1), [])
    case(2, (0,), (0, 1), [])
    case(4, (2,), (0, 1, 2, 3), [])
    assert case(6, (-1, 1), (0, -1, 1), [(3, 24, 3, 24)]) == 11
    assert case(6, (-2, 2), (0, -2, 2, 3), []) == 11
    assert case(6, (-2, 2), (0, -2, 2, 1, -1), []) == 11
    assert case(12, (-2, 2), (0, -2, 2, 3, -3), []) == 2328
    assert case(12, (-2, 2), (0, -2, 2, 1, -1, 5, -5), []) == 2328
    cycle()
    triples()
