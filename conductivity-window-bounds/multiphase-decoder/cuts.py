"""Cut families for labelled phases. Python 3.10+, standard library only."""
from itertools import combinations


def direct(k):
    """Raw bits plus all pairwise XORs and ANDs."""
    if k < 2:
        raise ValueError("need at least two labels")
    b = (k-1).bit_length()
    pairs = list(combinations(range(b), 2))
    names = [f"bit {i}" for i in range(b)]
    names += [f"xor {i},{j}" for i, j in pairs]
    names += [f"and {i},{j}" for i, j in pairs]
    words = []
    for a in range(k):
        raw = [(a >> i) & 1 for i in range(b)]
        word = raw + [raw[i] ^ raw[j] for i, j in pairs]
        word += [raw[i] & raw[j] for i, j in pairs]
        words.append(sum(bit << i for i, bit in enumerate(word)))
    return tuple(words), tuple(names)


def greedy(k):
    """Parity masks for intersection only. Not a valid full code in general."""
    if k < 2:
        raise ValueError("need at least two labels")
    n = 1 << (k-1).bit_length()
    rest = [(a, b) for a in range(1, n) for b in range(1, a+1)]
    cuts = []
    while rest:
        v = [len(rest)] + [0]*(n-1)
        for a, b in rest:
            v[a] -= 1
            v[b] -= 1
            v[a ^ b] += 1
        h = 1
        while h < n:
            for i in range(0, n, 2*h):
                for j in range(i, i+h):
                    v[j], v[j+h] = v[j]+v[j+h], v[j]-v[j+h]
            h *= 2
        y = max(range(1, n), key=v.__getitem__)
        cuts.append(y)
        hit = [(a & y).bit_count() % 2 for a in range(n)]
        old = len(rest)
        rest = [(a, b) for a, b in rest if not (hit[a] and hit[b])]
        if (old-len(rest))*4 != v[y] or 4*len(rest) > 3*old:
            raise ArithmeticError("invalid Walsh gain")
    words = tuple(sum(((x & y).bit_count() % 2) << j for j, y in enumerate(cuts))
                  for x in range(k))
    return words, tuple(f"parity {y:#b}" for y in cuts)


def modulus(b):
    """First monic degree-b GF(2) polynomial with no monic proper small factor."""
    for p in range((1 << b)+1, 2 << b, 2):
        for f in range(2, 2 << (b//2)):
            r = p
            while r.bit_length() >= f.bit_length():
                r ^= f << (r.bit_length()-f.bit_length())
            if not r:
                break
        else:
            return p
    raise ArithmeticError("no irreducible polynomial")


def mul(x, y, p):
    """Carryless polynomial product modulo p."""
    r, n = 0, 1 << (p.bit_length()-1)
    while y:
        if y & 1:
            r ^= x
        x <<= 1
        if x & n:
            x ^= p
        y >>= 1
    return r


def compact(k):
    """O(log k) mask family: greedy parity cuts and a Sidon cubic."""
    if k == 2:
        return direct(2)
    parity, names = greedy(k)
    b = (k-1).bit_length()
    p = modulus(b)
    cube = [mul(mul(x, x, p), x, p) for x in range(k)]
    labels = names + tuple(f"cube {i} mod {p:#b}" for i in range(b))
    w = tuple(c | (v << len(names)) for c, v in zip(parity, cube))
    # Drop constants and repeated coordinates. Every mask vanishes on label 0.
    masks, keep = set(), []
    for i in range(len(labels)):
        m = sum(((c >> i) & 1) << x for x, c in enumerate(w))
        if m and m not in masks:
            masks.add(m)
            keep.append(i)
    return (tuple(sum(((c >> i) & 1) << j for j, i in enumerate(keep)) for c in w),
            tuple(labels[i] for i in keep))


def admissible(words):
    """Intersection and distinctness of unordered pair differences."""
    k = len(words)
    if k < 2:
        return False
    diffs = {a ^ b for a, b in combinations(words, 2)}
    return (len(diffs) == k*(k-1)//2 and 0 not in diffs and
            all(len({a & d for a in words}) == k for d in diffs))


def book(k, family):
    if family is None:
        return direct(k)
    words, names = family
    if len(words) != k or any(not isinstance(c, int) or not 0 <= c < 1 << len(names)
                              for c in words):
        raise ValueError("invalid code table")
    return tuple(words), tuple(names)
