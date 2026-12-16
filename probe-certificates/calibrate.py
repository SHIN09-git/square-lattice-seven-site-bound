#!/usr/bin/env python3
"""Reproduce the sparse-label certificates and negative controls (NumPy for M3 only).

python3 -B calibrate.py          # all three sibling fixtures
python3 -B calibrate.py --old    # old M1/M2 only; standard library
"""
import argparse
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from math import comb
import importlib.util
from pathlib import Path
import sys
from probes import certify, endpoints, Abstain, tube_size

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE/"finite-voxel-gates"))
import verify as gate
import bipercolating as both

# Fixed input digests. One raw 0/1 byte per voxel, x,y,z with z fastest.
SHA = {
    "M1": {
        128: ("dd738c9ef7b3f26bd3aceac5b1abe4b9e6865f40526f06ad658ddb3b5efb9844",
              "9f34303bea4d3d4334c233d4e50d5dd28d340e20f149bf80fc96bfa3396a1919"),
        256: ("097470155f10c365bdb7c016abfd21d39aa9cf73df81ddc83bbebfd7e1531148",
              "64c60a275bc0bcaa09634d382b5e5d96bfd48b66ed5727760272661295ce663b")},
    "M2": {
        128: ("2be72607a5f5cb40c1bf17c115034c7d8f2b4e16c5677c0b6a56edc55cb2d38a",
              "f2f5731d5829e32fd2ec0dfb7ae705d04f11b5c154ee1efcbd1400341ea2dff7"),
        256: ("d10c3c46b6d23a32680f73ee629ed215d829a42c55e9133b2f689ea886d4775c",
              "15d6a1df6b9efa96c3af2bfbbdeb713363d00896c304430da5593477b158d079")},
    "M3": {
        128: ("a9f777a92cef8f78a5c3f1aab294413466b0018a71b4d66584bef96395d7cc49",
              "55159d76b9390705cce17b0daface3e2b4b437550defd80b6d12a912a498668a"),
        256: ("f78df54797facdc74fd3dfe4e2ccd825fc7d5b82be49510d667c8bfed8fb91b7",
              "8ea096ea36e5c8e4f0e6bd70250ccfcaae7f732c43b69c544ad2bd2e912b2086")}
}
Q = {"M1": {128: (56252, 49152), 256: (461280, 458752)},
     "M2": {128: (57371, 50253), 256: (463295, 460713)},
     "M3": {128: (57275, 53601), 256: (496155, 467501)}}
SEPARATION = {"M1": {128: "182.92", 256: "354.39"},
              "M2": {128: "63.18", 256: "244.92"},
              "M3": {128: "17.41", 256: "35.09"}}


def fixtures(kind, L):
    if kind == "M1":
        return gate.geometry(L)[:2]
    if kind == "M2":
        return both.expand(L, both.build(L)[0])
    spec = importlib.util.spec_from_file_location("joint", BASE/"combined-cubic"/"verify.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return tuple(mod.expand(L, a).tobytes() for a in mod.build(L))


def projections(L, c, data):
    """Separate, full-data baseline; never feeds certify()."""
    area = L*L
    lines = Counter(data[i::area].count(1) for i in range(area))
    planes = Counter(data[i:i+area].count(1) for i in range(0, L**3, area))
    lo = sum(F(n*L, p+(L-p)*c) for p, n in lines.items())/area
    hi = L/sum(F(n*c*area, area+(c-1)*p) for p, n in planes.items())
    assert lo <= hi
    return lo, hi


RATIO = F(255, 256)


def pack(interval):
    lower, upper = interval
    assert F(1, 10**6) <= lower <= upper <= 1

    def first(predicate):
        i, j = 0, 4096
        while i < j:
            m = (i+j)//2
            if predicate(RATIO**m):
                j = m
            else:
                i = m+1
        return i
    i = first(lambda p: p <= lower)
    j = first(lambda p: p < upper)-1
    assert 0 <= j <= i < 4096
    return ((i << 12) | j).to_bytes(3, "big")


def unpack(raw):
    h = int.from_bytes(raw, "big")
    return RATIO**(h >> 12), RATIO**(h & 4095)


def main():
    if not __debug__:
        raise SystemExit("Assertions required.")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old", action="store_true")
    args = p.parse_args()
    c = 10**6
    vote = sum(F(comb(9, i)*99**(9-i), 100**9) for i in range(5, 10))
    family_error = ((3*256**3-1)//100)*vote
    assert family_error < F(1, 100)
    print("conditional iid 1% majority-9 family bound", float(family_error))
    a = F(1, c)
    hs = a+F(1, 2)/(1/(1-a)+1/(6*a)), 1+F(1, 2)/(1/(a-1)+F(1, 6))
    print("HS 3D, 50:50", float(hs[0]), float(hs[1]), "width", float(hs[1]/hs[0]))
    for L in (128, 256):
        for w in range(1, L, 2):
            assert tube_size(L, w) == sum(min(2*abs(i)+1, w)**2 for i in range(-L//2, L//2))
        for kind in ("M1", "M2") if args.old else ("M1", "M2", "M3"):
            records = []
            pair = fixtures(kind, L)
            for j, data in enumerate(pair):
                digest = sha256(data).hexdigest()
                assert digest == SHA[kind][L][j]
                assert len(data) == L**3 and data.count(1) == L**3//2
                calls = 0

                def read(x, y, z):
                    nonlocal calls
                    calls += 1
                    return data[(x*L+y)*L+z]
                interval, summary, q, lengths = certify(L, c, read)
                assert calls == q == Q[kind][L][j]
                assert 100*q < 3*L**3
                lo, hi = interval
                packed = pack(interval)
                l2, h2 = unpack(packed)
                assert l2 <= lo <= hi <= h2 and h2/l2 <= hi/lo/RATIO**2
                screen = projections(L, c, data)
                print(kind+"-"+"AB"[j], L, digest, "q", q, f"{100*q/L**3:.6f}%",
                      "summary", *summary, "path lengths", lengths)
                print("  exact", lo, hi, "width", float(hi/lo), "3B", packed.hex(),
                      "decoded width", float(h2/l2))
                print("  projections", *(float(t) for t in screen),
                      "width", float(screen[1]/screen[0]))
                if kind == "M3":
                    # The actual material is unchanged by translation; the
                    # preregistered detector is deliberately not translation invariant.
                    try:
                        certify(L, c, lambda x, y, z: read((x+1) % L, y, z))
                    except Abstain as e:
                        assert str(e) == "unclassified seam site"
                    else:
                        raise AssertionError("expected a registration failure")
                    try:
                        certify(L, c, lambda x, y, z: None if (x, y, z) == (L//2, 0, 0)
                                else read(x, y, z))
                    except Abstain as e:
                        assert str(e) == "uncertain label"
                    else:
                        raise AssertionError("expected an unknown label failure")
                    print("  one-layer translation and unknown label rejected")
                    if L == 256:
                        assert h2 < 2*l2
                records.append((interval, summary, screen, (l2, h2)))
            A, B = records
            sep = A[0][0]/B[0][1]
            print("  A.lower/B.upper", float(sep), "decoded", float(A[3][0]/B[3][1]))
            assert sep > F(SEPARATION[kind][L])
            if kind == "M2":
                assert all(r[0][1] < 5*r[0][0] for r in records)
            if kind == "M3":
                assert max(A[2][0], B[2][0]) <= min(A[2][1], B[2][1])
                errors = 0
                def false_read(x, y, z):
                    nonlocal errors
                    k = (x*L+y)*L+z
                    if x == L//2 and pair[0][k] != pair[1][k]:
                        errors += 1
                        return pair[1][k]
                    return pair[0][k]
                false_interval, _, bad_q, _ = certify(L, c, false_read)
                assert errors == 8 and false_interval == B[0] and false_interval[1] < A[0][0]
                print("  WARNING: false data", errors, "out of", bad_q, "accepted as B on A")
                for ck in (1000, 10000, 100000):
                    aa, bb = (endpoints(L, ck, *r[1]) for r in records)
                    print("  contrast", ck, "A.lower/B.upper", float(aa[0]/bb[1]))
                    if ck == 1000:
                        assert max(aa[0], bb[0]) <= min(aa[1], bb[1])
    print("PASS")


if __name__ == "__main__":
    main()
