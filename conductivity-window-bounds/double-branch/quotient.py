"""Outward-box certificate for the projected 2M case, M odd."""
from invariant import G, require, B


def verify(m, weak):
    strong = (0,) if m == 2 else (-2, 2)
    fast = [[m*(i < m)+(i+d) % m for d in strong] for i in range(2*m)]
    slow = [[m*(i < m)+(i+d) % m for d in weak] for i in range(2*m)]
    bad = [[i for i in range(2*m) if i % 2 != (s ^ (i//m))] for s in (0, 1)]
    stack = [([0]*(2*m), [B]*(2*m))]
    nodes = 0
    while stack:
        lo, hi = stack.pop()
        nodes += 1
        while True:
            old = lo+hi
            for i in range(2*m):
                hi[i] = min([hi[i]]+[G[lo[j]] for j in fast[i]]
                            + [B-lo[j] for j in slow[i]])
            if any(a > b for a, b in zip(lo, hi)):
                break
            slack = [sum(hi[k:k+m])-m*B//4 for k in (0, m)]
            if min(slack) <= 0:
                break
            if min(sum(hi[i] for i in s) for s in bad) <= 240*m:
                break
            for i in range(2*m):
                lo[i] = max(lo[i], hi[i]-slack[i//m])
            if lo+hi != old:
                continue
            spread, i = max((hi[k]-lo[k], k) for k in range(2*m))
            require(spread >= 2, ("unproved box", lo, hi))
            mid = (hi[i]+lo[i])//2
            v = hi.copy()
            v[i] = mid
            stack.append((lo.copy(), v))
            lo[i] = mid
            stack.append((lo, hi))
            break
    print("2M quotient; modulus", m, "weak", weak, "boxes", nodes)
    return nodes


if __name__ == "__main__":
    total = sum(verify(m, weak) for m, weak in
                [(2, (0, 1)), (6, (0, 3)), (6, (0, 1, -1))])
    print("PASS: quotient boxes", total)
