#!/usr/bin/env python3
"""Exact integer dual certificates for the sparse three-cycle lemma."""
from itertools import combinations
from math import prod
from pathlib import Path


def require(test, tag):
    if not test:
        raise ArithmeticError(tag)


def prime(n):
    return n >= 2 and all(n % i for i in range(2, n))


def covers():
    # Active order-three axis has cost one, leaving at most eighteen.
    choices = (4, *(i for i in range(5, 21) if prime(i)))
    groups = [s for k in range(len(choices)+1) for s in combinations(choices, k)
              if sum(q-2 for q in s) <= 18]
    return {s for s in groups if not any(set(s) < set(t) for t in groups)}, len(groups)


def verify(factors, weights):
    m = prod(factors)
    L = 3*m//4
    require(len(weights) == 2*L and min(weights) > 0, "weight format")
    # Axis x=t mod 3; other axes z=t mod m. Holes have t in [0,L).
    a = [[0]*m for _ in range(3)]
    for z in range(L):
        lo, hi = weights[2*z:2*z+2]
        a[(z+1) % 3][z] = lo
        a[(z+2) % 3][z] = hi
        a[z % 3][z] = -lo-hi
    require(all(sum(a[x][z] for x in range(3)) == 0 for z in range(m)), "3-lines")
    for q in factors:
        step = m//q
        require(all(sum(row[j::step]) == 0 for row in a for j in range(step)),
                "factor lines")
    free = m-L
    roots = prod(q-1 for q in factors)
    require(roots >= free, "interpolation")
    print(f"order {3*m:4d}: holes {L:3d}, free {free:3d}, roots {roots:3d},"
          f" largest positive {max(weights)}")


def main():
    todo, total = covers()
    print("subsets satisfying the cost bound", total, "maximal", len(todo))
    for line in Path(__file__).with_name("duals.txt").read_text().splitlines():
        factors, weights = (list(map(int, part.split())) for part in line.split(":"))
        key = tuple(factors)
        require(key in todo, "wrong or duplicate factors")
        verify(factors, weights)
        todo.remove(key)
    require(not todo, "missing certificates")
    print("PASS: exact duals and dimension counts, not a solver status.")


if __name__ == "__main__":
    main()
