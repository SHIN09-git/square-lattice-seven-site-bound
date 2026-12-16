"""Independent finite checks for whole-channel recovery; no external data."""
from collections import Counter
from itertools import combinations, product
from random import Random

from recovery import constraints, correct, distance, measure, symmetric


def need(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def family(k, cuts):
    words = tuple(sum(((x >> i) & 1) << j for j, x in enumerate(cuts)) for i in range(k))
    return words, tuple(cuts)


def translated(a, b, L):
    return any(all(a[y*L+x] == b[((y+j) % L)*L+(x+i) % L]
                   for x, y in product(range(L), repeat=2))
               for i, j in product(range(L), repeat=2))


def orbit(L, x, y, center=(0, 0)):
    out = []
    for _ in range(4):
        out.append(y*L+x)
        x, y = (center[0]-y) % L, (center[1]+x) % L
    return set(out)


def random_map(L, k, rng, center):
    out = [None]*(L*L)
    for i in range(L*L):
        if out[i] is None:
            a = rng.randrange(k)
            for j in orbit(L, i % L, i//L, center):
                out[j] = a
    return tuple(out)


def witness(L, kind, labels):
    n = L//2
    o, u = orbit(L, 1, 0), orbit(L, n+1, n)
    if kind == "pairs":
        a, b, c, d = labels
        h = [a]*(L*L)
        h[n*L+n] = b
        for i in o:
            h[i] = c
        for i in u:
            h[i] = d
        g = h.copy()
        g[0], g[n*L+n] = b, a
        return tuple(h), tuple(g)
    v, w = orbit(L, n+1, 0), orbit(L, 1, n)
    return tuple(tuple(labels[int(i in o | v)+2*int(i in B)] for i in range(L*L))
                 for B in (o | u, v | w))


def distance_test():
    checked = 0
    for k in (2, 3, 4, 5):
        fam = family(k, range(1, 1 << (k-1)))
        for L in (6, 8):
            s = (5*L+7)//8
            observed = []
            for bits, kind, edge in constraints(fam[0]):
                a, b = witness(L, kind, edge)
                need(symmetric(a, L, (0, 0)) and symmetric(b, L, (0, 0)), "C4")
                need(not translated(a, b, L), "nontranslation")
                left, right = measure(a, L, s, k, fam), measure(b, L, s, k, fam)
                actual = sum((x != y) << j for j, (x, y) in enumerate(zip(left, right)))
                need(actual == bits, ("support", edge, actual, bits))
                observed.append(actual)
                checked += 1
            missing = list(range(1 << len(fam[1]))) if k <= 4 else [0, 9, 131, 7003]
            for e in missing:
                need(min((v & ~e).bit_count() for v in observed) == distance(fam[0], e),
                     "puncturing")
    print("exact counterexample supports:", checked)


def transmitted(f, L, s, k, fam, rng):
    out = []
    for cnt in measure(f, L, s, k, fam):
        entries = list(cnt.items())
        rng.shuffle(entries)
        out.append(Counter(dict(entries)))
    return out


def test_received(f, L, s, k, fam, received, bad):
    out, diff = correct(received, L, s, k, len(bad), fam)
    need(translated(f, out, L), "wrong image")
    need(diff == tuple(sorted(bad)), ("bad mask list", diff, bad))


def all_positions():
    rng = Random(500)
    L, s, k = 8, 5, 5
    fam = family(k, range(1, 16))
    need(distance(fam[0]) == 4, "full family distance")
    a = random_map(L, k, rng, (1, 0))
    data = transmitted(a, L, s, k, fam, rng)
    forged = transmitted(random_map(L, k, rng, (0, 0)), L, s, k, fam, rng)
    for i, j in product(range(15), repeat=2):
        if i != j:
            received = data.copy()
            received[i] = None
            received[j] = forged[j]
            if received[j] == data[j]:
                received[j] = Counter({bytes(s*s): L*L})
            need(received[j] != data[j], "forgery")
            test_received(a, L, s, k, fam, received, [j])
    print("one erasure plus one replacement, all ordered positions:", 15*14)


def ambiguous():
    k, L, s = 5, 6, 4
    fam = family(k, range(1, 16))
    bits, kind, edge = min(constraints(fam[0]), key=lambda r: r[0].bit_count())
    a, b = witness(L, kind, edge)
    x, y = measure(a, L, s, k, fam), measure(b, L, s, k, fam)
    hand = [i for i in range(len(x)) if (bits >> i) & 1]
    need(len(hand) == 4 and not translated(a, b, L), "nearest pair")
    for t in (0, 2, 4):
        data = x.copy()
        for i in hand[:t]:
            data[i] = None
        f = (4-t)//2
        for i in hand[t:t+f]:
            data[i] = y[i]
        for truth in (x, y):
            need(sum(a is not None and a != b for a, b in zip(data, truth)) == f,
                 "equal distances")
        try:
            correct(data, L, s, k, f, fam)
        except ValueError as error:
            need("no uniform" in str(error), "wrong rejection")
        else:
            raise ArithmeticError("ambiguous data accepted")
    print("attained 2f+t=d boundary: (2,0), (1,2), (0,4)")


def trials():
    rng, total = Random(200), 0
    for k in (4, 5, 6, 7):
        if k == 4:
            cuts = [1, 2, 4, 8]+[3, 5, 6]*3
        else:
            cuts = [n for n in range(1, 1 << k) if n.bit_count() == k//2
                    and (k % 2 or n < 1 << (k-1))]
        fam = family(k, cuts)
        d = distance(fam[0])
        for L in (6, 8, 10, 12):
            s = (5*L+7)//8
            for pattern in ("random", "odd", "constant"):
                if pattern == "random":
                    a = random_map(L, k, rng, (rng.randrange(L), rng.randrange(L)))
                elif pattern == "odd":
                    u = L//(L & -L)
                    g = random_map(u, k, rng, (0, 0))
                    a = tuple(g[(y % u)*u+x % u] for y in range(L) for x in range(L))
                else:
                    a = (rng.randrange(k),)*(L*L)
                data = transmitted(a, L, s, k, fam, rng)
                order = list(range(len(cuts)))
                rng.shuffle(order)
                f, t = (d-1)//2, d-1-2*((d-1)//2)
                for i in order[:t]:
                    data[i] = None
                bad = order[t:t+f]
                for j, i in enumerate(bad):
                    if j % 2:
                        data[i] = Counter({b"bad": -1})
                    else:
                        fake = Counter({bytes(s*s): L*L})
                        if fake == data[i]:
                            fake = Counter({bytes([1])*(s*s): L*L})
                        data[i] = fake
                test_received(a, L, s, k, fam, data, bad)
                total += 1
    print("mixed periods, malformed data and multiple corruptions:", total)


if __name__ == "__main__":
    distance_test()
    all_positions()
    ambiguous()
    trials()
    print("PASS")
