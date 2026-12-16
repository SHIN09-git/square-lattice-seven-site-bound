"""Exact lower and upper checks. Python 3.10+, no optimizer or external files."""
from collections import Counter
from itertools import combinations, combinations_with_replacement, permutations, product

from design import balanced, balanced_size, family, minimum, words


def need(ok, tag):
    if not ok:
        raise ArithmeticError(tag)


def delta(w):
    edge = tuple(a ^ b for a, b in combinations(w, 2))
    pair = min((x & y).bit_count() for x, y in combinations_with_replacement(edge, 2))
    odd = min(((a ^ b ^ c ^ d).bit_count() for a, b, c, d in combinations(w, 4)),
              default=pair)
    return min(pair, odd)


def upper():
    for k in range(2, 7):
        for d in range(1, 41):
            w, cuts = family(k, d)
            need(delta(w) == d and len(cuts) == minimum(k, d), (k, d))
        print(k, "labels, lengths d=1..10:", [minimum(k, d) for d in range(1, 11)])
    for k in range(5, 14):
        cuts = balanced(k)
        need(len(cuts) == balanced_size(k), "balanced size")
        need(delta(words(k, cuts))*k*(k-1) == (k*k//4)*len(cuts), ("balanced", k))
    print("balanced equality k=5..13: OK")


PAIRS = tuple(combinations(range(5), 2))
TRIPLES = tuple(combinations(range(5), 3))


def compositions(n, total):
    """Weak compositions of total into n parts; each occurs once."""
    for terms in combinations_with_replacement(range(n), total):
        out = [0]*n
        for i in terms:
            out[i] += 1
        yield out


def five(m, d):
    if d == 1:
        # m=5 checks infeasibility even with duplicates (add unused cuts instead).
        # Once this is checked, m=6 cannot afford a duplicate.
        reps = (1, 2, 4, 8, 16)+tuple((1 << i) | (1 << j) for i, j in PAIRS)
        for cuts in combinations(reps, m):
            if delta(words(5, cuts)) >= d:
                yield cuts
        return
    for S in range(3*m-10*d+1):
        for h in compositions(10, 6*m-20*d-2*S):
            D = [[0]*5 for _ in range(5)]
            for (i, j), x in zip(PAIRS, h):
                D[i][j] = D[j][i] = 2*d+x
            def fails(i, j, k):
                a, b, c = D[i][j], D[i][k], D[j][k]
                return (a+b+c) % 2 or a+b+c < 2*max(a, b, c)+2*d
            if any(fails(*t) for t in TRIPLES):
                continue
            for s in compositions(5, S):
                P = [sum(r)-2*m+S-2*u for r, u in zip(D, s)]
                X = [P[i]+P[j]-D[i][j] for i, j in PAIRS]
                if any(x < 0 or x % 2 for x in X):
                    continue
                c = [1 << i for i in range(5) for _ in range(s[i])]
                c += [(1 << i) | (1 << j) for (i, j), v in zip(PAIRS, X)
                      for _ in range(v//2)]
                if len(c) == m and delta(words(5, c)) >= d:
                    yield tuple(c)


def canonical(cuts):
    """Just quotient by explicit permutations of five labels."""
    return min(tuple(sorted(sum(1 << p[i] for i in range(5) if (x >> i) & 1)
                            for x in cuts)) for p in permutations(range(5)))


def no_extension(cuts, d):
    need(tuple(sorted(cuts)) == cuts, "must group equal columns")
    w = words(5, cuts)
    counts = list(Counter(cuts).values())
    offsets = [sum(counts[:i]) for i in range(len(counts))]
    total = possible = 0
    for bits in product(*(range(c+1) for c in counts)):
        z = sum(((1 << b)-1) << pos for b, pos in zip(bits, offsets))
        total += 1
        if any((z ^ x).bit_count() < 2*d for x in w):
            continue
        possible += 1
        need(delta(w+(z,)) < d, ("six-label extension found", cuts, z))
    return total, possible


def lower():
    for d, m, solutions, orbits, trials, pass_pair in (
            (1, 6, 60, 1, 64, 29),
            (2, 8, 10, 1, 192, 2),
            (5, 18, 50, 3, 104976, 59)):
        need(not list(five(m-1, d)), ("unexpected size", m-1, d))
        candidates = list(five(m, d))
        need(len(candidates) == solutions, "five-label count")
        reps = sorted({canonical(c) for c in candidates})
        need(len(reps) == orbits, "orbit count")
        counts = [no_extension(c, d) for c in reps]
        need(sum(a for a, b in counts) == trials and sum(b for a, b in counts) == pass_pair,
             ("extension counts", counts))
        print("d =", d, "K5 lengths", m-1, m, "counts 0,", solutions,
              "orbits", orbits, "K6 extensions", trials, "after pair bound", pass_pair,
              "feasible 0")


if __name__ == "__main__":
    upper()
    lower()
    print("PASS")
