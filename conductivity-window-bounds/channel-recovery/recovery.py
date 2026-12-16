"""Correct whole-mask substitutions and erasures, not individual pixels.
Python 3.10+. Exact, deliberately direct implementation for moderate sizes.
"""
from itertools import combinations, combinations_with_replacement, product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multiphase-decoder"))
from cuts import book
from decoder import binary, check_size, diff, measure, shift, sites


def constraints(words):
    """Each bit mask is a set of channels; each tuple gives witness labels."""
    labels = range(len(words))
    for (a, b), (c, d) in combinations_with_replacement(combinations(labels, 2), 2):
        yield ((words[a] ^ words[b]) & (words[c] ^ words[d]),
               "pairs", (a, b, c, d))
    for a, b, c, d in combinations(labels, 4):
        yield (words[a] ^ words[b] ^ words[c] ^ words[d],
               "parity", (a, b, c, d))


def distance(words, erased=0):
    """erased is a bit mask of known missing channels."""
    if len(words) < 2 or erased < 0:
        raise ValueError("need at least two labels and a nonnegative erasure mask")
    return min((v & ~erased).bit_count() for v, _, _ in constraints(words))


def valid_rep(cnt, L, s):
    """A received channel is a finite histogram; non-histograms count as bad."""
    if not isinstance(cnt, dict) or any(type(n) is not int or n <= 0 for n in cnt.values()):
        return None
    try:
        return binary(cnt, L, s)
    except (ValueError, TypeError):
        return None


def options(f, a, periods, target, L):
    """All distinct copies of f at the proposed rotation parameter."""
    out = set()
    for t in sites(L):
        dx, dy = diff(t, L)
        if ((target[0]-a[0]+dx) % L, (target[1]-a[1]+dy) % L) in periods:
            out.add(shift(f, L, t))
    return out


def alignments(L, words, reps):
    """Generate polynomially many candidate alignments from binary representatives."""
    odd = L//(L & -L)
    two = set(product(range(0, L, odd), repeat=2))
    periods = {i: {t for t in sites(L) if shift(f, L, t) == f}
               for i, (f, _) in reps.items()}
    for p, (root, center) in reps.items():
        minimal = periods[p] & two
        opts = {i: options(f, a, periods[i], center, L) for i, (f, a) in reps.items()}
        if minimal == two:
            yield center, {i: next(iter(hs)) for i, hs in opts.items() if len(hs) == 1}
            continue
        e = next(t for t in two-minimal if diff(t, L) in minimal)
        z = next(i for i, (a, b) in enumerate(zip(root, shift(root, L, e))) if a != b)
        ze = ((z//L+e[1]) % L)*L+(z % L+e[0]) % L
        for u in words:
            if ((u >> p) & 1) != root[z]:
                continue
            for v in words:
                if ((v >> p) & 1) != root[ze]:
                    continue
                selected = {}
                for i, hs in opts.items():
                    if not ((u ^ v) >> i) & 1:
                        continue
                    keep = [f for f in hs if f[z] == ((u >> i) & 1)
                            and f[ze] == ((v >> i) & 1)]
                    if len(keep) == 1:
                        selected[i] = keep[0]
                yield center, selected


def read_pixels(selected, words, L, f):
    mask = sum(1 << i for i in selected)
    if not mask:
        return None
    labels = []
    for z in range(L*L):
        value = sum(g[z] << i for i, g in selected.items())
        matches = [a for a, c in enumerate(words)
                   if ((value ^ c) & mask).bit_count() <= f]
        if len(matches) != 1:
            return None
        labels.append(matches[0])
    return tuple(labels)


def symmetric(h, L, center):
    i, j = center
    return all(h[y*L+x] == h[((x+j) % L)*L+(i-y) % L] for x, y in sites(L))


def correct(decks, L, s, k, f, family=None):
    """Return (labels, wrong_indices). None is a known erasure; f bounds replacements."""
    check_size(L, s, k)
    words, names = book(k, family)
    if len(decks) != len(names) or type(f) is not int or f < 0:
        raise ValueError("wrong number of masks or invalid replacement budget")
    live = {i for i, cnt in enumerate(decks) if cnt is not None}
    erased = sum(1 << i for i in range(len(decks)) if i not in live)
    if 2*f >= distance(words, erased):
        raise ValueError("no uniform unique-decoding guarantee")
    reps = {}
    for i in sorted(live):
        rep = valid_rep(decks[i], L, s)
        if rep is not None:
            reps[i] = rep
    if len(live)-len(reps) > f:
        raise ValueError("too many individually invalid histograms")
    for center, selected in alignments(L, words, reps):
        labels = read_pixels(selected, words, L, f)
        if labels is None or not symmetric(labels, L, center):
            continue
        check = measure(labels, L, s, k, (words, names))
        wrong = tuple(i for i in sorted(live) if i not in reps or
                      dict(check[i]) != dict(decks[i]))
        if len(wrong) <= f:
            return labels, wrong
    raise ValueError("no matching phase map within the stated budget")
