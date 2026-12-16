"""Exact phase-label reconstruction from unregistered binary decks.
Python 3.10+. Even L, quarter-turn invariant, s >= ceil(5L/8).
Coordinates are (x,y), x first within each row. No starting positions are known.
"""
from collections import Counter
from itertools import permutations, product

from cuts import admissible, book


def check_size(L, s, k):
    if L < 2 or L % 2 or not (5*L <= 8*s <= 8*L) or k < 2:
        raise ValueError("need even L >= 2, ceil(5L/8) <= s <= L and k >= 2 labels")


def deck(f, L, s):
    """Counter of raw s*s byte strings, not hashes."""
    if len(f) != L*L or not (1 <= s <= L):
        raise ValueError("bad grid")
    rows = [f[j*L:j*L+L]*2 for j in range(L)]*2
    return Counter(b"".join(row[x:x+s] for row in rows[y:y+s])
                   for y in range(L) for x in range(L))


def measure(labels, L, s, k, family=None):
    """Simulate mask counts (including for inadmissible families)."""
    check_size(L, s, k)
    labels = tuple(labels)
    if len(labels) != L*L or any(not isinstance(a, int) or not 0 <= a < k
                                  for a in labels):
        raise ValueError("labels must be L*L integers in [0,k)")
    words, names = book(k, family)
    return [deck(bytes((words[a] >> j) & 1 for a in labels), L, s)
            for j in range(len(names))]


def sites(L):
    return product(range(L), repeat=2)


def shift(f, L, t):
    a, b = t
    rows = [f[y*L:y*L+L] for y in range(L)]
    return b"".join(rows[(y+b) % L][a:]+rows[(y+b) % L][:a]
                    for y in range(L))


def rot(f, L, a):
    """Pull back by z -> R z + a, R(x,y)=(-y,x)."""
    i, j = a
    return bytes(f[((x+j) % L)*L+(i-y) % L] for y in range(L) for x in range(L))


def subpatch(p, m, s):
    return b"".join(p[y*s:y*s+m] for y in range(m))


def join(L, m, parts):
    n = L//2
    out = [None]*(L*L)
    for (a, b), p in zip(((0, 0), (n, n), (n, 0), (0, n)), parts):
        for j in range(m):
            for i in range(m):
                idx = ((j+b) % L)*L+(i+a) % L
                val = p[j*m+i]
                if out[idx] is not None and out[idx] != val:
                    return None
                out[idx] = val
    return bytes(out)


def arrangements(two, four):
    if len(two) == len(four) == 2:
        for ab in set(permutations(four)):
            for cd in set(permutations(two)):
                yield ab+cd
    elif not two and len(four) == 4:
        for c, count in Counter(four).items():
            if count >= 2:
                rem = four.copy()
                rem.remove(c)
                rem.remove(c)
                for ab in set(permutations(rem)):
                    yield ab+(c, c)


def binary(counts, L, s):
    """One binary representative and an affine rotation fixing it."""
    check_size(L, s, 2)
    if (not counts or sum(counts.values()) != L*L or
            any(not isinstance(t, int) or t <= 0 or not isinstance(w, bytes)
                or len(w) != s*s or not set(w) <= {0, 1} for w, t in counts.items())):
        raise ValueError("invalid binary window counts")
    n = L//2
    tried_period = False
    for m in (s, s-1):
        hist = Counter()
        for pattern, count in counts.items():
            hist[subpatch(pattern, m, s)] += count
        two, four = [], []
        for p, count in hist.items():
            if p != p[::-1]:
                continue
            if p == rot(p, m, (m-1, 0)):
                four.extend([p]*(count % 4))
            elif count % 2:
                two.append(p)
        if not two and not four and not tried_period:
            tried_period = True
            tile = subpatch(next(iter(counts)), n, s)
            f = join(L, n, (tile,)*4)
            if deck(f, L, s) == counts:
                for a in sites(L):
                    if rot(f, L, a) == f:
                        return f, a
        for parts in arrangements(two, four):
            f = join(L, m, parts)
            a = (m-1, 0)
            if f is not None and rot(f, L, a) == f and deck(f, L, s) == counts:
                return f, a
    raise ValueError("no quarter-turn binary image matches this deck")


def diff(t, L):
    """(I-R)t."""
    x, y = t
    return ((x+y) % L, (y-x) % L)


def restore(decks, L, s, k, family=None):
    """Restore integer labels up to translation. Does not see input pixels."""
    check_size(L, s, k)
    words, names = book(k, family)
    if family is not None and not admissible(words):
        raise ValueError("masks fail edge intersection or distinctness")
    if len(decks) != len(names):
        raise ValueError("wrong number of masks")
    reps = [binary(cnt, L, s) for cnt in decks]
    periods = [{t for t in sites(L) if shift(f, L, t) == f} for f, _ in reps]
    odd = L//(L & -L)
    two_group = set(product(range(0, L, odd), repeat=2))
    pivot = min(range(len(names)), key=lambda j: len(periods[j] & two_group))
    root, center = reps[pivot]
    minimal = periods[pivot] & two_group
    options = []
    for (f, a), per in zip(reps, periods):
        hs = set()
        for t in sites(L):
            dx, dy = diff(t, L)
            if ((center[0]-a[0]+dx) % L, (center[1]-a[1]+dy) % L) in per:
                hs.add(shift(f, L, t))
        if not 1 <= len(hs) <= 2:
            raise ValueError("incompatible binary rotations")
        options.append(hs)
    if minimal == two_group:
        selected = {i: next(iter(hs)) for i, hs in enumerate(options)}
        mask = (1 << len(names))-1
    else:
        e = next(t for t in two_group-minimal if diff(t, L) in minimal)
        z = next(i for i, (a, b) in enumerate(zip(root, shift(root, L, e))) if a != b)
        ze = ((z//L+e[1]) % L)*L+(z % L+e[0]) % L
        mask = 0
        for i, hs in enumerate(options):
            p = next(iter(hs))
            mask |= (p[z] ^ p[ze]) << i
        inverse = {c: a for a, c in enumerate(words)}
        first = [c for c in words if (c ^ mask) in inverse and
                 ((c >> pivot) & 1) == root[z]]
        if len(first) != 1:
            raise ValueError("incompatible witness edge")
        selected = {}
        for i, hs in enumerate(options):
            if not (mask >> i) & 1:
                continue
            keep = [p for p in hs if p[z] == ((first[0] >> i) & 1)]
            if len(keep) != 1:
                raise ValueError("inconsistent orientation")
            selected[i] = keep[0]
    restricted = {c & mask: a for a, c in enumerate(words)}
    if len(restricted) != k:
        raise ArithmeticError("nonseparating witness code")
    code = [sum(f[z] << i for i, f in selected.items()) for z in range(L*L)]
    if any(x not in restricted for x in code):
        raise ValueError("incompatible mask code")
    labels = tuple(restricted[x] for x in code)
    if any(bytes((words[a] >> i) & 1 for a in labels) not in hs
           for i, hs in enumerate(options)):
        raise ValueError("not all decks admit a common image")
    return labels
