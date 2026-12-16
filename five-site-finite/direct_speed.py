"""Independent full arrays using short side slots; NumPy required."""
from pathlib import Path
import sys

import numpy as np
from verify_speed import CYCLES, gap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "five-site-transport"))
from direct_grids import direct, spectra


def build_shifts(L, R, A):
    H, a, rho = L//2, 8*A, 4*((R+3)//4)
    d = 4*(L//48)
    b = d - 6*rho
    assert L % 2 == 0 and R >= 3 and A > 0
    assert 34*(a+2*R) <= H and b > rho
    j = np.arange(L)[:, None]
    F = np.broadcast_to(1-2*(j%2), (L, L)).astype(np.int8)
    W = np.zeros_like(F)
    r = np.arange(a)[None, :]
    h = (r+j%2)%4+4*(j%2)
    sign = j%4//2
    i = 0
    for mask, fs, gs in CYCLES:
        for _ in range(len(fs)):
            start = i*(a+2*R)+R
            i += 1
            use_f = ((mask >> h)&1).astype(bool)
            fb = np.broadcast_to(r//4 % 2, h.shape).copy()
            wb = np.zeros_like(fb)
            for t in range(12):
                u = t//6
                y = t*d
                uz = slice(y,y+d if t < 11 else L)
                wb[uz] = ((gs[t%len(fs)] >> h[uz])&1)^sign[uz]
                left = y+rho
                for l,width in enumerate((b,rho,rho)[:len(fs)]):
                    slot = slice(left,left+width)
                    fb[slot] = ((fs[(t+l)%len(fs)] >> h[slot])&1)^sign[slot]^u
                    left += width+rho
            for alpha in (0,1):
                cols = slice(start+alpha*H,start+alpha*H+a)
                F[:,cols] = use_f*(1-2*fb)
                W[:,cols] = (~use_f)*(1-2*(wb^alpha))
    assert i == 34
    assert np.array_equal(F, np.roll(F, H, axis=1))
    assert np.array_equal(-W, np.roll(W, H, axis=1))
    moved = np.roll(W,d,axis=0)
    assert np.array_equal(abs(moved), abs(W))
    assert np.all(abs(F)+abs(W) == 1)
    assert F.sum() == W.sum() == 0
    def undo(S):
        out=np.empty_like(S)
        for row in range(L):
            out[row] = np.roll(S[row],row)<0
        return out
    return undo(F+W), undo(F+moved)


def audit():
    for L, R, A in ((958, 3, 1), (1024, 3, 1), (1454, 4, 1), (2050, 5, 2)):
        x, y = build_shifts(L, R, A)
        a, p = direct(x)
        b, q = direct(y)
        assert np.array_equal(a, b) and p-q == gap(L, R, A)
        print(L, R, p, q, p-q, "span-three local subsets through size five match")
        if L == 1024:
            assert np.array_equal(spectra(x), spectra(y))
            print("NTT: all 1048576 ordered displacements matched")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions must be enabled")
    audit()
