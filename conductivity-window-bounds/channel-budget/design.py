"""Optimal whole-channel budgets for 2 to 6 labels. See THEOREM.md.
Each integer cut has low bit j indicating membership of label j.
Repeated cuts cost one channel per occurrence.
"""
from itertools import combinations
from math import comb


def words(k, cuts):
    return tuple(sum(((x >> i) & 1) << j for j, x in enumerate(cuts)) for i in range(k))


def balanced(k):
    """All cuts of balanced sizes, up to complement. Output can be exponential."""
    if k < 2:
        raise ValueError("require k >= 2")
    return tuple(sum(1 << i for i in a) for a in combinations(range(k-(k % 2 == 0)), k//2))


def balanced_size(k):
    return comb(k-(k % 2 == 0), k//2)


def minimum(k, d):
    if type(k) is not int or not 2 <= k <= 6 or type(d) is not int or d < 1:
        raise ValueError("require integers 2 <= k <= 6 and d >= 1")
    if k == 2:
        return d
    if k == 3:
        return 3*d
    if k == 4:
        return (13*d+3)//4
    extra = {1: 2, 2: 1, 5: 1}.get(d, 0)
    return (10*d+2)//3 + extra + int(k == 6 and d in (1, 2, 5))


def design(k, d):
    size = minimum(k, d)
    if k == 2:
        return (1,)*d
    if k == 3:
        return (1, 2, 4)*d
    if k == 4:
        p, q = (1, 2, 4, 8), (3, 5, 6)
        blocks = ((), (1,)+q, p+q, p+2*q)
        cuts = (p+3*q)*(d//4) + blocks[d % 4]
    else:
        # The last three blocks work on all six labels, hence on the first five.
        first = {5: (3, 5, 6, 9, 10, 17), 6: (3, 7, 13, 19, 21, 25, 30)}
        second = {5: (3, 3, 5, 6, 9, 10, 17, 18),
                  6: (7, 11, 13, 14, 19, 21, 22, 24, 28)}
        third = (7, 11, 13, 14, 19, 21, 22, 25, 26, 28)
        fourth = (7, 7, 9, 10, 13, 14, 17, 19, 20, 22, 26, 27, 28, 29)
        eighth = (6, 7, 7, 11, 11, 11, 13, 13, 13, 14, 14, 19, 19, 19,
                  21, 21, 21, 22, 22, 24, 25, 25, 26, 26, 28, 28, 30)
        if d == 1:
            cuts = first[k]
        elif d in (2, 5):
            cuts = second[k] + third*(d//3)
        elif d % 3 == 0:
            cuts = third*(d//3)
        elif d % 3 == 1:
            cuts = fourth + third*((d-4)//3)
        else:
            cuts = eighth + third*((d-8)//3)
    if len(cuts) != size:
        raise ArithmeticError("inconsistent length")
    return cuts


def family(k, d):
    cuts = design(k, d)
    return words(k, cuts), cuts
