"""A periodic Boolean layout; no random search or external data."""
from itertools import product
from math import isqrt

if not __debug__:
    raise RuntimeError("assertions required")

LANES = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))


def rotate(x, y, r):
    for _ in range(r % 4):
        x, y = -y, x
    return x, y


def fields(i, j, side):
    return (i % 3, j % 3, (i+2*j) % 5), ((-1)**(i % 2), (-1)**(j % 2),
                                         (-1)**((i+j+side) % 2))


def offset(K, group, carrier):
    return ((22, 21), (24, 25), (K-2, K-1))[group][int(carrier)]


def gate(t, sign, p, a, k, carrier):
    if not carrier:
        return int(t == k)
    return int((t == k and sign == a) or (t == (k+1) % p and sign == -a))


def lane_start(h):
    return -19+10*h


def island(K):
    """Nested centred C4 orbits, exactly the required odd area."""
    assert K >= 38 and K % 2 == 0
    count = 2*K*K-80*K+177
    r = (isqrt(count)-1)//2
    assert (2*r+1)**2 <= count < (2*r+3)**2
    chosen = set(product(range(-r, r+1), repeat=2))
    for j in range(-(r+1), -(r+1)+(count-len(chosen))//4):
        chosen.update(rotate(r+1, j, t) for t in range(4))
    assert len(chosen) == count
    assert max(max(abs(x), abs(y)) for x, y in chosen) <= K-22
    return chosen


def pattern(K):
    """Residues in one pitch. A gate is stored with its offset from its own node."""
    P = 2*K
    fixed = {(x % P, y % P) for x, y in product(range(-20, 21), repeat=2)}
    fixed.update((x+K, y+K) for x, y in island(K))
    gates = {}

    def add(x, y, r):
        a, b = rotate(x, y, r)
        key = a % P, b % P
        assert key not in gates
        fixed.add(key)

    for r in range(4):
        for y in range(-19, 20):
            add(K, y, r)
        for h, signs in enumerate(LANES):
            y0 = lane_start(h)
            for x, y in product((23, 26), range(y0, y0+9)):
                add(x, y, r)
            for x, y in product(range(27, K-2), range(y0, y0+9, 2)):
                add(x, y, r)
            for g, p in enumerate((3, 3, 5)):
                for k, flag in product(range(p), (0, 1)):
                    x, y = rotate(offset(K, g, flag), y0+2*k, r)
                    key = x % P, y % P
                    assert key not in gates and key not in fixed
                    gates[key] = (x, y, r, g, p, signs[g], k, flag)
    assert len(gates) == 4*4*(3+3+5)*2
    assert len(fixed)+4*24 == P**2//2
    return fixed, gates


def check_gates():
    for p in (3, 5):
        for a, k in product((1, -1), range(p)):
            d = [gate(t, 1, p, a, k, 1)-gate(t, -1, p, a, k, 1) for t in range(p)]
            assert sum(d) == 0
        for t, s, a in product(range(p), (1, -1), (1, -1)):
            assert all(sum(gate(t, s, p, a, k, f) for k in range(p)) == 1
                       for f in (0, 1))
            live = [k for k in range(p) if all(gate(t, s, p, a, k, f) for f in (0, 1))]
            assert live == ([t] if s == a else [])
    for i, j in product(range(30), repeat=2):
        assert fields(i, j, 0)[1] in LANES and fields(i, j, 1)[1] not in LANES
    for K in (38, 40, 42, 66, 80, 120):
        pattern(K)
    print("all gates, lane states, and layout counts passed")


if __name__ == '__main__':
    check_gates()
