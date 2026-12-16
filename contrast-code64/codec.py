"""Eight-byte certificate codec for known phase fraction, not eight bytes of raw data."""
from fractions import Fraction as F
from pathlib import Path
from bisect import bisect_right
import sys

if not __debug__:
    raise RuntimeError("keep assertions enabled")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'corner-graph-bridge'))
from audit import constants

N = 13
P = F(799, 500)
Q = P*P
S = F(94, 91)
RHO = F(10001, 10000)
B = F(11, 6)*RHO
X = [F(23, 52)*P**(i-N) for i in range(N+1)]
ETA = [v*v for v in X]
MIN = F(1, 10**6)
assert ETA[0] < MIN < ETA[1] and ETA[-1] < 1
assert (1+ETA[-1])**2/(4*ETA[-1]) < F(11, 6)
assert S**28 < Q < S**29
assert 30**N < 2**64
assert B*S*(1+P)**2/(4*P) == F(61877557137, 30940000000) < 2


def simple(theta, eta):
    assert isinstance(theta, F) and 0 <= theta <= 1 and isinstance(eta, F)
    return 1/(theta+(1-theta)/eta), theta+(1-theta)*eta


def encode(theta, brackets):
    """Each pair is a certified graph interval, in ascending ETA order."""
    assert len(brackets) == N
    endpoint = simple(theta, ETA[N])[0]
    lower = []
    for i, (lo, hi) in enumerate(brackets):
        assert isinstance(lo, F) and isinstance(hi, F) and 0 < lo <= hi <= RHO*lo
        C, _, _, d, t = constants(X[i])
        D = 1+max(F(0), d)/t
        assert C*hi <= B*lo/D
        lower.append(lo/D)
    lower.append(endpoint)
    for i in range(1, N+1):
        lower[i] = max(lower[i], lower[i-1])
    for i in reversed(range(N)):
        lower[i] = max(lower[i], lower[i+1]/Q)
    lower = [min(z, endpoint) for z in lower]
    assert lower[N] == endpoint
    code, z = 0, endpoint
    for i in reversed(range(N)):
        assert lower[i] <= lower[i+1] <= Q*lower[i]
        digit = 0
        while z > lower[i]:
            digit += 1
            z /= S
        assert 0 <= digit < 30 and z <= lower[i] < S*z
        code = code*30+digit
    return code.to_bytes(8, 'big')


def nodes(theta, word):
    assert len(word) == 8
    c = int.from_bytes(word, 'big')
    d = []
    for _ in range(N):
        c, rem = divmod(c, 30)
        d.append(rem)
    assert c == 0
    z = [simple(theta, ETA[N])[0]]
    for digit in reversed(d):
        z.append(z[-1]/S**digit)
    return z[::-1]


def decode(theta, word, eta):
    """Use only theta, this fixed codebook, the word, and the requested eta."""
    assert isinstance(eta, F) and MIN <= eta <= 1
    L, U = simple(theta, eta)
    if eta >= ETA[N]:
        assert U < 2*L
        return L, U
    i = bisect_right(ETA, eta)-1
    a, b = nodes(theta, word)[i:i+2]
    y = (eta-ETA[i])/(ETA[i+1]-ETA[i])
    h = (1/ETA[i]-1/eta)/(1/ETA[i]-1/ETA[i+1])
    assert h == Q*y/(1-y+Q*y)
    l = (1-y)*a+y*b
    u = B*S/((1-h)/a+h/b)
    assert 0 < l <= u < 2*l
    assert max(l, L) <= min(u, U)
    return max(l, L), min(u, U)


def exercise(g):
    from bridge import certificate
    theta = F(sum(int(v == 1) for row in g for v in row), len(g)**2)
    brackets = [certificate(g, x)[:2] for x in X[:-1]]
    code = encode(theta, brackets)
    return theta, code


def small():
    for g, branch in [([[1, 1], [-1, -1]], 1), ([[1, -1], [1, -1]], 0),
                      ([[1, -1], [-1, 1]], 2), ([[1, 1], [1, 1]], 1),
                      ([[-1, -1], [-1, -1]], 0)]:
        theta, code = exercise(g)
        for i in range(100):
            x = F(1, 1000)+F(999*i, 99000)
            eta = x*x
            known = (*simple(theta, eta), x)[branch]
            l, u = decode(theta, code, eta)
            assert l <= known <= u < 2*l
    print("analytic controls: 5 cells x 100 query contrasts passed")


def main():
    print("constant", B*S*(1+P)**2/(4*P), "codewords", 30**N)
    small()
    if '--samples' not in sys.argv:
        return
    sys.path.insert(0, str(ROOT/'contrast-reversal'))
    from compact import pair
    answers = []
    for i, g in enumerate(pair('S')):
        theta, code = exercise(g)
        assert theta == F(1, 2)
        ans = decode(theta, code, MIN)
        print("S", i, "word", code.hex(), "k *1e9", int(ans[0]*10**9), int(ans[1]*10**9)+1)
        answers.append(ans)
    print("ratio floor", int(answers[0][0]/answers[1][1]))
    assert answers[0][0]/answers[1][1] > 400


if __name__ == '__main__':
    main()
