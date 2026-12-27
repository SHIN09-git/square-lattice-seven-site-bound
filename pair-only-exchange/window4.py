"""Integer LP certificate for all square tori. Standard library, Python 3.10+."""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

OFFSETS = tuple((a, b) for a in range(1, 4) for b in range(a + 1))
EDGES = ((5, 6), (9, 10), (5, 9), (6, 10))


def read():
    lines = Path(__file__).with_suffix(".txt").read_text(encoding="ascii")
    entries = [row.split("\n", 1)[1].split() for row in lines.split("#")[1:]]
    assert len(entries) == 5
    params = list(map(int, entries[0]))
    assert len(params) == 12

    def sparse(items, size):
        result = Counter()
        for item in items:
            index, value = map(int, item.split(":"))
            assert 0 <= index < size and index not in result and value
            result[index] = value
        return result
    return (params, *(sparse(e, n) for e, n in zip(entries[1:], [2048]*2 + [65536]*2)))


def bits(code):
    return tuple((code >> i) & 1 for i in range(16))


def pack(w):
    return sum(v << i for i, v in enumerate(w))


def images(code):
    x = bits(code)
    for _ in range(4):
        yield x
        yield tuple(x[i ^ 3] for i in range(16))
        x = tuple(x[4 * (3 - i % 4) + i // 4] for i in range(16))


def success_count(w):
    d = {i: sum(w[i] != w[i + j] for j in (-1, 1, -4, 4)) for i in (5, 6, 9, 10)}
    return sum(w[i] != w[j] and d[i] + d[j] >= 6 for i, j in EDGES)


def cut(w):
    return tuple(pack(w[i] for i in range(16) if i % 4 != skip) for skip in (3, 0))


def index(x):
    return min(x, x ^ 4095)


def features(code):
    # Eight times each feature. The score is the mean on four centre edges.
    pair, drift = [0]*9, Counter()
    score = 2 * success_count(bits(code))
    for w in images(code):
        for k, (a, b) in enumerate(OFFSETS):
            pair[k] += 1 if w[0] == w[4*a + b] else -1
        left, right = cut(w)
        drift[index(left)] += 1
        drift[index(right)] -= 1
    return score, pair, drift


def check_dual(params, plus, minus):
    scale, u, v, *coef = params
    assert scale > 0
    seen, tight = set(), [0, 0]
    reps = 0
    for code in range(65536):
        if code in seen:
            continue
        reps += 1
        for w in images(code):
            key = pack(w)
            seen.update([key, key ^ 65535])
            assert success_count(w) == success_count(bits(code))
        y, pair, drift = features(code)
        g = scale*y + sum(a*b for a, b in zip(coef, pair))
        for i, (h, potential) in enumerate(((g+8*u, plus), (-g+8*v, minus))):
            slack = -h - sum(val*potential[k] for k, val in drift.items())
            assert slack >= 0, (code, i, slack)
            tight[i] += slack == 0
    assert len(seen) == 65536 and reps == 4324 and tight == [17, 16]
    print("All 65536 windows,", reps, "orbits. Tight orbits:", tight)
    return Q(-u-v, scale)


def check_primal(weights):
    # Compare full 4-by-3 marginals without identifying complements.
    pair, drift, score = Counter(), Counter(), 0
    total = sum(weights.values())
    assert total == 15799 and min(weights.values()) > 0
    for code, count in weights.items():
        for w in images(code):
            for x in (w, tuple(1-q for q in w)):
                left, right = cut(x)
                drift[left] += count
                drift[right] -= count
                score += count * success_count(x)
                for i in range(16):
                    for j in range(i+1, 16):
                        a, b = abs(j//4-i//4), abs(j%4-i%4)
                        key = max(a, b), min(a, b)
                        pair[key, i, j] += count * (1 if x[i] == x[j] else -1)
    assert not any(drift.values())
    cor = {}
    for (key, _, _), num in pair.items():
        assert cor.setdefault(key, num) == num
    assert set(cor) == set(OFFSETS)
    return Q(score, 16 * 4 * total), [Q(cor[k], 16 * total) for k in OFFSETS]


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O to run the certificate checks.")
    for i in range(1, 5):
        for j in range(i, 5):
            g = 3*(i+j) - 5 - 13*int(i+j >= 6)
            assert 0 <= g*i*j <= 12*(i+j)
    params, p, n, a, b = read()
    assert len(a) == 17 and len(b) == 16
    gap = check_dual(params, p, n)
    hi, ca = check_primal(a)
    lo, cb = check_primal(b)
    assert ca == cb
    assert hi - lo == gap == Q(13687, 31598)
    print("Pair numerators over 15799:", [int(v*15799) for v in ca])
    print("Relaxed probabilities:", hi, lo)
    print("Gap:", gap, "absolute error bound:", gap / 2)


if __name__ == "__main__":
    main()
