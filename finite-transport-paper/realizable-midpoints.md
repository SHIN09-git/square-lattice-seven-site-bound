# Realizable midpoints and a 24-edit comparison in three dimensions

**Mathematical supplement.** The inputs are the [two-phase-connected cubic masks (M2) at a fixed commit](https://github.com/SHIN09-git/square-lattice-seven-site-bound/blob/d3fc23a1a4ec35376b53b27ec2e6d90f0307b1bd/finite-voxel-gates/bipercolating.md) and their [parent tube construction](https://github.com/SHIN09-git/square-lattice-seven-site-bound/blob/d3fc23a1a4ec35376b53b27ec2e6d90f0307b1bd/finite-voxel-gates/README.md). The intermediate masks, the count and symmetry classification below, and the 24-edit variant use those inputs. They are not claims of experimental performance, priority, or formal verification.

## 1. Model and baseline

All masks here are arrays on the torus $(\mathbb Z/256\mathbb Z)^3$; unit cubes centred at the indices give a periodic continuum. The phases have conductivities $1$ and $1/c$. Two cells are adjacent only when they share a face, with periodic identification. A winding loop in direction $i$ lifts to a path of displacement $256e_i$. Let $T_K(X)$ be the family, indexed by all ordered lists of at most $K$ displacements, of word distributions obtained from mask $X$ under one common uniform translation. The distance $D_K$ is the supremum, over lists, of the total variation distance (half the $\ell^1$ distance) of the two corresponding distributions. Integer offsets suffice for these voxel masks: condition on the fractional part of the origin for real offsets, then use convexity under a common mixture. Repeated offsets are allowed.

The endpoint masks $A,B$ each have exactly $2^{23}$ high voxels and are invariant under all signed coordinate permutations. The effective conductivity tensor is thus scalar, denoted $k_X I$. The M2 difference sets have 96 elements each. In the notation $O(a,b,j)$ for the full signed-permutation orbit modulo 256,

- $A\setminus B$ consists of the orbits $O(a,b,128)$ with $(a,b)=(16,16),(48,48),(16,48),(16,80),(48,80)$;
- $B\setminus A=O(3,44,95)\cup O(3,52,95)$.

For any pair $X,Y$ the same-translation coupling gives

$$D_K(X,Y)\le K\,|X\triangle Y|/256^3.$$

For $A,B$ equality holds at $K=8$ using the vertices of $\{0,2\}^3$, and at $K=6$ after deleting the origin and $(2,2,2)$. It suffices to count only origins at which one of the queried sites changes: the other histograms cancel exactly. The [independent script](verify_cubic.py) regenerates the masks and performs the integer histogram comparisons. In particular $D_8(A,B)=3/32768$ and $D_6(A,B)=9/131072$. Near agreement is not equality of exact measurement tables.

## 2. A connected interval of masks

Write $H=A\cap B$ and $Q=(A\cup B)^c$. A finite graph check gives:

1. $H,Q$ each have 8,388,512 vertices, are connected on the torus and contain all three primitive windings.
2. Each of the 192 other vertices is adjacent to at least one vertex of $H$ and one of $Q$.

For reproducibility, the script labels the full six-neighbour graph **before** identifying opposite faces; there are six open-box pieces for $H$, one for $Q$. It builds the graph joining matching labels across each seam and tests reachability. For each axis there is a pair of opposite, coordinate-matched sites with the same nonzero open-box label. An open-box path between them plus the closing periodic edge proves primitive winding, not merely contact with opposite faces. The final adjacency test checks all six neighbours of every edit against each common set. No contraction of symmetry classes is used.

Consequently every $X$ with $H\subseteq X\subseteq A\cup B$ has both phases connected and winding: every newly assigned site joins a connected set of its colour. This is an interval of $2^{192}$ masks, **not** a statement about arbitrary errors elsewhere. Only some members have half volume or cubic symmetry.

**Exact segment property.** For each such $X$, the Hamming distances from $A$ and $B$ add to 192. By the triangle inequality and the coupling bound, for $K=6,8$,

$$
D_K(A,B)\le D_K(A,X)+D_K(X,B)
\le K\frac{|A\triangle X|+|X\triangle B|}{256^3}
=D_K(A,B).
$$

Both upper bounds are therefore individually attained. This argument does not assert isometry for two incomparable intermediate masks.

**Balanced midpoints.** Change 48 sites of each difference set from their $B$ label to their $A$ label. This gives exactly $\binom{96}{48}^2$ half-volume midpoints in the indicated interval, counting labelled masks, not translation orbits. They have

$$
D_8(A,X)=D_8(X,B)=3/65536,\quad
D_6(A,X)=D_6(X,B)=9/262144.
$$

Exactly 12 of these masks retain the specified 48-element symmetry about the fixed origin. The gate orbit sizes are $12,12,24,24,24$. A 48-site choice takes two of the three large orbits, or both small orbits and one large orbit: six choices. There are two choices for the compensation orbit, each of size 48. Signed-permutation invariance is equivalent to taking whole orbits.

## 3. A deterministic prediction obstruction

Suppose the unknown ground truth is in the half-volume, cubic-symmetric, two-phase-connected class above, with the same $c=10^6$, period and primitive windings known. An instrument supplies an order-eight family within distance $3/65536$ of the truth, with a deterministic, inclusive error bound. Even if the reported family must itself come from a mask of the same class, the family $T_8(C)$ of any of the 12 symmetric midpoints is compatible with **both** $A$ and $B$. No claim about independent random errors, an estimator given the true voxel map, or actually observing the true conductivity of $C$ is made.

The explicit endpoint bounds in §4 give $k_A/k_B>1192$ and $k_A-k_B>0.04003$. A deterministic point predictor receiving this one observation must return the same $y$ for both truths. For $y>0$ its worst multiplicative factor satisfies

$$
\max_{k\in\{k_A,k_B\}}\max(k/y,y/k)
\ \ge\ \sqrt{k_A/k_B}>\sqrt{1192}>34.52.
$$

The maximum absolute error is at least $(k_A-k_B)/2>0.020015$. The maximum ordinary relative error is at least $(k_A-k_B)/(k_A+k_B)>1191/1193>0.9983$, by adding the two error inequalities. These are worst-case lower bounds, not expected errors. At radius strictly below $3/65536$ the triangle inequality excludes a common observation for these particular endpoints; it says nothing about other pairs. The conclusion also does not preclude stability near a specially chosen reference or as the radius tends to zero on a fixed finite grid.

## 4. Conductivity of a midpoint and a separate smaller edit

Choose
$$
C=\big(B\cup O(16,48,128)\cup O(16,80,128)\big)\setminus O(3,44,95).
$$
This is one of the twelve. Independently, take
$$
V=\big(B\cup O(16,16,128)\big)\setminus O(0,89,89).
$$
The latter withdraws 12 high sites already present in the core, not one of the two M2 compensation orbits. It lies **outside** the interval in §2. The same two-colour common-set and individual-neighbour checks, now on $V,B$, give two connected and winding phases; each common set has 8,388,596 vertices. The mask $V$ is cubic-symmetric and balanced. Only 24 voxels differ, so

$$
D_8(V,B)\le 192/256^3=3/262144<0.00001145.
$$

This is an **upper bound**, not an equality claim. It is about $0.00114441\%$ in percentage units.

For clarity, here is how the existing continuum certificate transfers. In an axial coordinate $t$ centred at the periodic seam, set $r=21/2$, $w(t)=\min(r,\max(1/2,|t|))$. In a tube write $Y,Z'$ for the local transverse coordinates. Inside the square $|Y|,|Z'|<w$ take the flux
$$
q=\frac{1}{4w^2}(1,w'Y/w,w'Z'/w),
$$
and use zero outside. The square expands inside the high voxels. The field is divergence-free in the interior, is tangent to the sides and has matching normal traces at axial joins. Its cross-sectional flux is one. The disjoint retained families have $m=32,16,4$ axial tubes for $A,C,V$, respectively. In $C$ the transverse absolute coordinates are a permutation of $(16,48)$ or $(16,80)$; in $V$ they are $(16,16)$. Importantly, the script checks the entire tubes against each mask after the compensating removals, not just their gate centres.

Scaling their sum by $256^2/m$ gives mean $e_x$ and resistive energy $H_m=352256/(441m)$, since
$$
H_m=\frac{256}{m}\left[1+\frac56(2-1/r)+\frac{256-2r}{4r^2}\right].
$$
By weighted Cauchy–Schwarz against periodic-potential gradients the inverse of this energy is a conductivity lower bound. Mixing the flux with the constant field gives a sharper one. With $b=(1+c)/2$ the cross term is 1, as the flux lies in the high phase. Thus
$$
k_X\ge (H_m+b-2)/(H_m b-1).
$$
This is **not** a three-dimensional phase-interchange identity.

For the unchanged $B$, use the [M2 potential argument, §2](https://github.com/SHIN09-git/square-lattice-seven-site-bound/blob/d3fc23a1a4ec35376b53b27ec2e6d90f0307b1bd/finite-voxel-gates/bipercolating.md) with $D=237/2$, $\beta_0=334223181579/19522859200$, $\beta_*=\beta_0+(c-1)/(2D\cdot256)$ and $p=1+(c-1)/256^2$. Its upper bound is
$$
k_B\le(\beta_*b-p^2)/[c(\beta_*+b-2p)].
$$
The cross term $p$ includes the conducting spine. The independent verifier checks the nonzero-field exclusions on the full grid, rebuilds $\beta_0$ by rational cross-section arithmetic and upper-bounds logarithms by a geometric remainder for the inverse-hyperbolic-tangent series. It cannot formally verify the analytic admissibility argument.

At $c=10^6$ the exact common upper endpoint for $B$ is
$$
\frac{22011381158643624180261053}{655080526871929070944256000000}.
$$

| Comparison | Exact lower endpoint for numerator | Strict ratio floor | Order-eight distance |
|:--|:--|--:|:--|
| $A/B$ | $441020693/11008010126$ | 1192 | $3/32768$ |
| $C/B$ | $441042709/22016021134$ | 596 | $3/65536$ |
| $V/B$ | $441174805/88064087182$ | 149 | $\le 3/262144$ |

The entries are ratios of certified endpoints with the last comparison rounded **down**, not computed exact conductivities. This note does not impose matching minimum cuts or fabrication tolerances.

## Reproduction

With Python 3.10+, NumPy and SciPy, run in this directory:

    OPENBLAS_NUM_THREADS=1 python3 -B verify_cubic.py

Do not use `-O`. Compare the exact output and array digests with [the checked transcript](cubic-checks.txt). Arrays use 0/1 bytes in $(x,y,z)$ order with $z$ fastest, no header. The script also reconstructs both baseline M1 and M2 at both sizes; only M2 is used for the assertions in this note. The proof uses conventional variational inequalities plus finite computations. It is not peer review or a machine-checked proof.
