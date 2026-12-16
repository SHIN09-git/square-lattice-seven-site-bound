# Independent computational and proof checks of the finite conductivity examples

**Scope.** Internal technical audit, 17 December 2026 (UTC+8), not external review, formal verification or experimental validation. The target is [commit d3fc23a1](https://github.com/SHIN09-git/square-lattice-seven-site-bound/tree/d3fc23a1a4ec35376b53b27ec2e6d90f0307b1bd). The 25 input blob IDs are fixed in [BASELINE.txt](BASELINE.txt). No result on a later branch is imported into this assessment. The separate [midpoint note and verifier](realizable-midpoints.md) build on, rather than form part of, that baseline.

**Verdict.** No blocking flaw found in the finite statements checked below. One wording issue should be clarified before quotation. Several stronger readings are explicitly **false**; the controls below explain why. Passing a source replay alone is not independent evidence. The two new checkers use the independent methods specified below; neither is a proof assistant for the continuum arguments.

## How to reproduce

Use Python 3 with assertions enabled, NumPy and SciPy. The audit used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. From this directory, set `BASE` to a checkout of the pinned source (not this directory). A checkout with unchanged copies of all 25 inputs is sufficient. Preserve LF line endings and do not use `python -O`. The planar checker verifies the input Git blob IDs **before** loading the pinned solver.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -B verify_cubic.py
python3 -B audit_planar.py --baseline "$BASE"
```

Compare [cubic-checks.txt](cubic-checks.txt) and [planar-checks.txt](planar-checks.txt). The CPU-dependent floating linear solver only suggests nodal values: other versions may give different rational trial bounds. The proof test is comparison by exact fractions after checking conformity, not byte agreement of floating solutions. Do not silently lower a failing threshold. The analytic steps and the control snippet below remain part of review.

**Baseline replay (11 commands, all passed):** from the pinned root, run `python3 -B` with each argument line below in turn, in the same environment. The source replay covers more parameter rows than the independent reimplementation.

```text
finite-voxel-gates/verify.py
finite-voxel-gates/bipercolating.py
finite-noise-gates/verify.py --slow --refine
finite-noise-gates/exact-decks.py
percolating-gates/check.py --refine
percolating-gates/pore_exchange.py --refine
percolating-gates/serpentine.py --refine
fabrication-tolerance/edge.py
fabrication-tolerance/both.py
fabrication-tolerance/iid.py --examples
fabrication-tolerance/shells.py --expand
```

## 1. Cubic cells: which argument survives?

See the [first family](../finite-voxel-gates/README.md) (M1) and [second family](../finite-voxel-gates/bipercolating.md) (M2). The local conductivities are $1$ and $1/c$. Each ratio below is a strict lower bound on a periodic **continuum** response, not an equality.

| Check at $c=10^6$ | $128^3$ | $256^3$ | What the number does not mean |
|---|---:|---:|---|
| M1, one high phase blocked | >1700 | >2506 | Not both-phase percolation in both cells |
| M2, each phase connected and winding in both cells | >135 | >1192 | Not equal winding cuts or fabrication tolerance |
| Edited voxels, either pair | 24 | 192 | Not a measurement-noise model |

**Geometry and statistics: pass.** [verify_cubic.py](verify_cubic.py) reconstructs Cartesian layers and compares full-array digests. For M2 the common high set and the common low set have respectively six pieces and one piece before wrap edges. Joining labels on opposite faces produces one connected torus graph per colour. A matched pair of opposite-face sites with the same nonzero open-box label gives a unit winding, separately for each axis. Every edited site touches both common sets. Thus every assignment of the edited sites preserves these connectivity properties, not necessarily symmetry or volume. This test does not use the original chamber traversal.

The table distance $D_K$ is the maximum total variation of complete ordered label distributions over all tuples of at most $K$ offsets. Coupling at the same origin bounds it by $K$ times the disagreement fraction. Integer offsets suffice even for continuously translated unit voxels: condition on the fractional part of the common origin and use convexity. At the cube corners of side 1 (M1) or 2 (M2), remove two opposite corners for order six. The affected-origin word counts attain the bound: $D_6=9/131072$ and $D_8=3/32768$. This is not equality of exact statistical tables.

**Fields: pass by analytic inspection plus arithmetic.** A widening square current of half-width $w(t)=\min(r,\max(1/2,|t|))$ has axial component $1/(4w^2)$ and transverse components proportional to $w'/(4w^3)$ times the transverse coordinates. Its interior divergence cancels, its lateral normal trace vanishes, and the axial traces agree across slope breaks. The square fits in every high layer; multiplying the sum over $m$ disjoint channels by $L^2/m$ gives mean unit current. Cauchy–Schwarz against any affine-periodic potential gives the required lower bound. **No 3D reciprocal identity** is used.

For the upper bound, the clipped potential is Lipschitz on a cut cell, with unit axial increment. The M1 gradient avoids the high phase. In M2 the enlarged central ramp is confined to the inner transverse square: its radial slope has magnitude greater than one where the base half-width is 1-Lipschitz. Only the axial wire intersects the gradient there. Its unit-area segment of length $2D$ contributes $1/(2DL)$ to the mean squared field and $1/L^2$ to its mean axial component. In the energy weighted by $c\sigma_B$ the mixed term is therefore **$1+(c-1)/L^2$, not 1**. Both terms occur in the pinned proof. Charging both the base field and the entire ramp upper-bounds the maximum construction, since at almost every point the gradient selects one of the two pieces.

The area function of transverse distance is $4Mv^2$ before contact. For the larger cell at $v\ge16$ it is $(160+2v)^2-4\cdot32^2$ throughout the required range: neighbouring squares cover the central strips, and only four corner squares of fixed side 32 are missing. The checker sweeps rational sections as regression tests; the geometry, not three samples, justifies the whole area formula. It bounds logarithms independently by a rational atanh tail and evaluates the mixed quadratic at its stationary point. For M2 at $256^3$, $c=10^6$, the raw bounds are

$$
 k_A\ge\frac{441020693}{11008010126},\qquad
 k_B\le\frac{22011381158643624180261053}{655080526871929070944256000000}.
$$

**Controls on interpretation.** In the $256^3$ M2 example, the minimum number of high vertices whose deletion kills every nonzero axial winding is 33 in A, 17 in the displayed midpoint C and 1 in B. Deleting all high vertices on the axial seam suffices. Each retained contact has its own straight winding line; a separate central path bends around the exclusions and closes by reflection. These vertex-disjoint loops give the reverse inequality. Also, along one axis A and B have 16,524,096 and 16,524,032 equal-label nearest-neighbour starts out of 16,777,216. A checkerboard has zero. This pair is far from that reference in $D_2$; it is no counterexample to a theorem local to that reference. Nor does knowing C's statistical report give the conductivity of an unknown true mask within the allowed radius.

## 2. Planar cells: independent energy and topology checks

[audit_planar.py](audit_planar.py) rebuilds G, H, S, Z, and expands D1024 from its pinned rectangles. All seven pairs use a $1024^2$ period, balanced phases and exactly 16 edits per pair. For G240, G340, H308, H314 and D1024, explicit six-point witnesses and the coupling bound give $D_6=96/1024^2$. For S and Z this independent check uses just the upper bound. The $512^2$ cases and other finite-noise variants were replayed, not fully reimplemented.

- **Topology.** For G, S and Z, two open paths with matching opposite-face endpoints in disjoint half-strips give two disjoint high winding loops. Two seam edges suffice to cut all such windings, in either axis. The low phase in each of these cells consists of three finite pores per period. For H, a $3\times3$ lift encloses every pore meeting the central tile; translated, tightly cropped indicator arrays, not hashes of area lists, match in both samples (15 pores). The four straight-line positions and both cyclic axial run histograms also match. High-phase connectedness in these 2D tests does **not** mean both phases percolate.
- **Windows.** Cancel origins unaffected by any edit. Direct packed-word histograms for the remaining 18,048 origins for H308 ($47\times47$ windows) and 15,136 origins for H314 ($43\times43$) agree exactly. No window rotation, reflection or digest collision is needed.
- **Energy.** The only imported numerical proposal is `trial` in the pinned `finite-noise-gates/verify.py`. New code compresses identical layers independently, reconstructs every mesh cell and checks the rounded boundary values. In one dimension, quadratic nodal data $(a,b,c)$ on $0,1/2,1$ have shifted Legendre coefficients $(a+4b+c,3(c-a),2(a-2b+c))/6$. The corresponding linear formula is $(3(a+b),3(b-a),0)/6$. Take tensor products; the mass factors are $1,1/3,1/5$, the squared derivative integrals $0,4,12$, with zero derivative cross terms here. Each element is integrated by arbitrary-precision integer arithmetic and rational aspect ratios, not the original stiffness assembly or quadrature. Shared nodal traces ensure continuity. Odd longitudinal and even transverse reflections, then division of potential by two, give unit increment over the full cell without changing the quadrant energy.
- **Where reciprocity is legal.** In 2D a quarter-turn interchanges divergence-free and curl-free fields. For the square-symmetric scalar endpoints, phase reversal gives $k(X)k(X^c)=1/c$. This produces a lower bound from an upper trial on the complement. For nonsymmetric perturbations use monotonicity between symmetric endpoints, not a scalar reciprocal formula on the perturbation. In Z a smaller high set certifies the lower endpoint by monotonicity; the upper trial is bilinear.

| Pair | Contrast | Strict ratio passed in the additional check |
|---|---:|---:|
| G240 / G340 | $10^6$ / $10^4$ | 37.22 / 10.41 |
| H308 | $10^5$ / $10^6$ | 9.799 / 11.619 |
| H314 | $10^5$ / $10^6$ | 10.64 / 12.33 |
| S / Z | $10^3$ / $10^6$ | 10.15 / 1564 |
| D1024 | $10^6$ | 10570 |
| G240, $w=100,h=1/4$ envelope | $10^5$ / $10^6$ | 10.90 / 14.12 |
| D1024, $h=1/2$ envelope | $10^6$ | 5914 |

The last two rows are certificate cross-checks, not newly optimized design claims. We independently eroded and dilated complete refined arrays, not the list of boundary segments. For G240, an initial coarser mesh gave only 13.0957... at $10^6$, short of 13.1. That is an inconclusive **trial**, not an upper bound on the ratio. Six graded pieces per compressed block give the passing certificate above. H314 at $10^5$ barely cleared 10.50 on six pieces; eight provide the displayed margin. See the exact fractions rather than dividing rounded endpoints.

## 3. Perturbation stress tests and severity

**Scope-critical: independent roughness need not preserve the statistics.** In the [joint G240 family](../fabrication-tolerance/both.md), identical arm changes cancel between the two masks. The separate contact shifts leave the length unchanged, and the compensation difference is $|q_A-q_B|$. Thus disagreement area is $16(1+\max(q_A,q_B))\le52/3$, giving $D_6\le104/1024^2$. Arbitrarily independent arms are a larger family with conductivity enclosures, not this joint statistics guarantee.

For fully independent interface bands, recomputing the possible disagreement area by partition into pixel interiors, shared-edge rectangles and corner squares gives $78323999/4500000$ for G240 at $h=1/12000$ and $26052001/1500000$ for D1024 at $h=1/6000$. Both suffice. At $h=1/2$ in D1024 the eroded A and dilated B have area imbalance **4114**, symmetric difference 4118, and the union of possible disagreement sites over the full band family has area 4126. These are three different quantities. The first alone violates the $10^{-4}$ condition at one point. This control does not impose equal volume. At $h=1$ the pinned [edge](../fabrication-tolerance/README.md) and [joint](../fabrication-tolerance/both.md) notes give explicit cases with identical outputs and ratio one.

**Clarification, no change to the bound: count only middle-row defects.** In [the i.i.d. construction, §2](../fabrication-tolerance/iid.md), read “at most 25” as a cap on defects **in the middle row of a three-row band**. The binomial formula and route logic use this interpretation. For $N=992,p=0.01$ the tail above 25 is about $0.00001361$ for one row and $0.7804$ for all three; the latter interpretation would invalidate the displayed proof. A cluster of $j$ middle-row defects spans at most $2j+1$ detour columns. The two side rows are independent of that row; counting possible gap patterns and using a union bound gives the stated rational series. Distinct bands are disjoint. The four directional requirements are combined by a union bound, not by falsely assuming independent directions.

The affine normal interpolation has zero weak divergence and costs $1$ per straight pixel or $2/3$ per turn. Convexity covers shared leads; disjoint long bands and the extra charge for overlapping orthogonal strips give the costs 233 and 285. Direct integer-binomial evaluation independently confirms probabilities above 0.9962, 0.9837, 0.9333 at flip rates 0.5%, 1%, 1.5%, for the ratio above 15.05 in all directions. This concerns **D1024** with independent flips inside one period, not a correlated crack process. The statistics guarantee follows under a common XOR mask, not from independent draws in the two samples. Exact volume and symmetry need not survive.

**Pass with conditions: isolated shells.** In [the shell comparison](../fabrication-tolerance/shells.md), take a constant pre-edit background on each disjoint outer ball. In harmonic degree $\ell\ge1$ write $m=\ell+d-2$, $z=r^{\ell+m}$. The zero-inner-trace and free-inner-trace extensions give respective energy factors $(1+(m/\ell)z)/(1-z)$ and $(1-z)/(1+(\ell/m)z)$ by differentiating at the outer sphere. For $d=3,\ell\ge2$, use $z\le q/3$ when $\lambda\le\sqrt3/3$, $q=\lambda^3$; degree one gives the claimed lower factor directly. Equality of the exterior traces allows zero-extension of the corrections and preserves the mean gradient. This argument is dimension-specific but not reciprocal. The packing program was replayed with `--expand`, not independently rewritten. The baseline 3D packing applies to **M1 only**; it is not a tolerance result for M2.

## Additional controls

Run this optional snippet from the checker directory after the two main checks. It tests the M2 sign supports, seam loops, reference mismatch, D1024 area identities and both interpretations of the binomial count.

```sh
python3 -B - "$BASE" <<'PY'
from itertools import product
from math import comb
from fractions import Fraction as F
import numpy as np
import verify_cubic as vc
import audit_planar as vp
from pathlib import Path
import sys

for L in (128,256):
    a,b=vc.build(L,2)
    for k in (6,8):
        u=list(product((0,2),repeat=3))
        if k==6:
            u=u[1:-1]
        roots=np.unique(((np.argwhere(a^b)[:,None,:]-np.array(u))%L).reshape(-1,3),axis=0)
        assert len(roots) == (24 if L==128 else 192)*k
        sample=tuple(((roots[:,None,:]+np.array(u))%L).transpose(2,0,1))
        assert set(a[sample].sum(1))=={0,k//2+1}
        assert set(b[sample].sum(1))=={1,k//2}
    if L==256:
        c=b.copy()
        vc.toggle(c,[(16,48,128),(16,80,128)],True)
        vc.toggle(c,[(3,44,95)],False)
        for X,n in ((a,33),(c,17),(b,1)):
            assert X[128].sum()==n and X.all(0).sum()==n-1
            assert not X.all(0)[:3,:3].any()
            spine=[(i,0,0) for i in range(6)]
            spine += [(5+i,j,0) for i,j in
                [(0,1),(1,1),(1,2),(2,2),(3,2),(3,1),(4,1),(4,0)]]
            spine += [(i,0,0) for i in range(10,129)]
            assert all(X[i,j,k] and X[-i,j,k] for i,j,k in spine)
        assert [int((X==np.roll(X,1,0)).sum()) for X in (a,b)]==[16524096,16524032]
A,B=vp.d_pair(Path(sys.argv[1]))
for X in (A,B):
    assert np.array_equal(X,X[::-1]) and np.array_equal(X,X.T)
from scipy.ndimage import maximum_filter
def dilate(X):
    return maximum_filter(X.repeat(2,0).repeat(2,1),3,mode='wrap')
low,high=~dilate(~A),dilate(B)
assert int(high.sum()-low.sum())==4*4114
assert int((high^low).sum())==4*4118
assert vp.possible_area(A,B,F(1,2))==4126
for n,lo,hi in ((992,'0.0000136','0.0000137'),(2976,'0.7804','0.7805')):
    tail=1-F(sum(comb(n,j)*99**(n-j) for j in range(26)),100**n)
    assert F(lo)<tail<F(hi)
print("PASS: word weights, seam paths, checkerboard, area and binomial controls")
PY
```
