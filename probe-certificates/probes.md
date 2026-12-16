# Read the bottleneck, not the entire cube

**用少量已定位的体素，给整块材料的导电率划范围。** 两个三维样品，沿任一轴都要切断五条高相边才会断路。区别是，过门后电流能不能立刻散开，还是要在细丝里挤很久。只检查接缝、几根管道和它们周围的绝缘层，就能在下面的 $256^3$ 同割样例上把每个样品的连续导电率夹在不到两倍的范围内，且 A 的下限仍是 B 上限的 35 倍以上。每图读取的不同体素少于 3%。**这要求知道朝向、缝位，标签可靠，且此处的相导率比是百万比一。** 错开一层会拒判；把缝上的八个标签报反，甚至可以得出错误结论。不是对任意材料盲扫的承诺。

*Research draft. A deterministic sufficient certificate with abstention, not a statistical estimator, a new general variational principle or an experimental result.*

## What was tested

Use the periodic unit-voxel continuum of [the query note](query-law.md), with high conductivity 1, low $1/c$. Here $c$ need **not** exceed $L^3$. Write $k=e_x^\top K e_x$. No symmetry or known volume fraction is needed to **apply** these bounds. The benchmarks themselves are cubic and half-high. The same detector sees one specimen at a time and has no A/B identifier.

* [M1](../finite-voxel-gates/README.md): one high phase winds, the other does not.
* [M2](../finite-voxel-gates/bipercolating.md): both phases wind on both sides.
* [M3](../combined-cubic/README.md): both phases wind and their respective winding edge cuts match. Only the nominal, unperturbed masks are used here.

M1 and M2 informed the templates. M3 is a transfer check on separately constructed masks of a related design. The qualitative gate/rail geometry was known; this is not a blind random population. The detector was specified before the M3 run. A later correction to the candidate tube-size calculation counted one missing end layer, with an explicit width-one case. The hard runtime budget, all twelve query counts and all twelve returned intervals were unchanged. No material-specific field solve or full-image segmentation enters the callback.

At $c=10^6$, let $[l_A,u_A]$, $[l_B,u_B]$ denote **independent** intervals, and $W=u/l$ a single-interval width. Widths are rounded up, separations down. Only the last column compares two specimens. Fewer than 3% of $L^3$ **distinct binary labels per specimen** are read.

|Pair|Side|Labels A|Labels B|$W_A$ at most|$W_B$ at most|$l_A/u_B$ greater than|
|---|---:|---:|---:|---:|---:|---:|
|M1|128|56,252|49,152|2.459|43.244|182.92|
|M1|256|461,280|458,752|4.660|46.965|354.39|
|M2|128|57,371|50,253|2.452|2.196|63.18|
|M2|256|463,295|460,713|4.657|4.597|244.92|
|M3|128|57,275|53,601|2.452|1.518|17.41|
|M3|256|496,155|467,501|1.979|1.888|35.09|

In particular the last pair gives the exact **endpoints of the certificate**, not the exact conductivities:
$$
 k_A\in[3649/726528,\ 36445828679713/3667200000000000],\qquad
 k_B\in[41/540672,\ 146960287/1026816000000].
$$
The read fractions are 2.957314% and 2.786523% to six decimal places. A single threshold $10^{-3}$ separates these intervals. Conversely, M1-B illustrates that a strong **ranking** does not imply a narrow individual estimate. The full-geometry results linked above can be stronger.

## The detector and its cost

Register a prospective seam $x=h=L/2$ beforehand; let $t$ denote signed distance to it. Read all $L^2$ labels there. At each high centre check the adjacent $3\times3$ squares on **both** sides. Two all-high squares mark a flare; two squares high only at the centre mark a thin wire. Otherwise abstain. Check the transverse distances in the periodic maximum norm: at least 8 between flares, 3 between wires and 6 between types. The counts are $g,z$, respectively. The high-centre list comes only from this scan, not from the generating formulas.

1. Inspect the eight surrounding columns of each wire to a common odd length $\ell$, initially $3L/4-1$ and shortened if a collar label is high. The resulting collar must be low over this length. Inspect the axial centre line; near missing sites, inspect a $5\times5$ square at that layer and its two neighbouring layers. Seek disjoint simple high paths within this narrow strip by breadth-first search from one neighbour of the seam to the other, without recrossing the seam. Closing through the centre yields one axial winding. Retain only verified paths. Put $G=\sum 1/N_j$ where $N_j$ counts voxels in each retained cycle.
2. If $g>0$, use the largest affordable common odd width $w\ge3$ allowed by the conservative volume test and mutual separation. Inspect each flare's entire square funnel: layer $i$ from the seam has radius $\min(|i|,(w-1)/2)$ in voxel indices. Require all high, with disjoint supports avoiding the retained paths. The number per funnel is $\sum_i\min(2|i|+1,w)^2$. Pairwise flare distances must be at least $w$, and flare-to-wire distances at least $(w+5)/2$.
3. If $g=0$, instead inspect the largest conservatively affordable odd full slab of thickness $T$ about the seam. In the transverse torus let $D$ be the union of unit squares of columns containing any high site in this slab, together with all wire $3\times3$ patches. Let $d=|D|$ and $b$ count the one-pixel maximum-norm neighbour ring outside $D$. These are areas in voxel units. If $g>0$, set $T=1,d=b=0$ by convention.

All queried labels are cached and the detector stops before reaching 3% of $L^3$. This is a **budget cap with abstention**. It is not a guarantee of success within that budget. Missing labels explicitly reported as unknown are rejected. [The code](probes.py) specifies all cases, including absent wires or paths. The seven integers $g,z,w,\ell,T,d,b$ (unused widths set to one) and one rational $G$ suffice to evaluate the bounds at any contrast. A rational may have variable bit length. Verification data, read buffers, registration, sensor calibration and locating the appropriate structure are not free and are not counted as eight measurements.

With fixed numbers of ports, $w$ of order $\sqrt L$, fixed $T$ and fixed strip radii the **supports** require $O(L^2)$ labels. The benchmark code instead spends up to a fixed *fraction* of the volume, so that asymptotic statement is not a claim about its default budget as $L$ grows. For the separate exact decision-tree result see [query-law.md](query-law.md): its $D_8\le3/32768$ at 256 compares **the base with each switch**, not two different switches. That is another family, not these matched-cut data.

## Why unobserved bulk cannot invalidate a successful exact certificate

A quasiperiodic voltage increasing by one per period gives an upper bound $\int\sigma|\nabla U|^2/L$. Disjoint divergence-free unit-flux currents of resistances $R_j$ give a lower bound $\sum_j(1/R_j)/L$ by Cauchy–Schwarz. See [the normalization proof](query-law.md#3-two-admissible-fields). The controlling problem is not a resistor graph.

### Lower field

In a flare take $r(t)=\min(w/2,\max(1/2,|t|))$ and the square current
$$
 q=(1,r'Y/r,r'Z/r)/(4r^2),\qquad |Y|,|Z|<r,
$$
zero outside. The divergence is zero, the sides are tangent, and normal components match at the creases. The inspected funnel contains the support. Direct integration gives
$$
 R_w=1+\frac53(1-1/w)+\frac{L-w}{w^2}.
$$
For a retained wire cycle, pass uniform unit flux through each chosen interface of successive unit cubes, zero normal flux through the other faces. A straight cube costs 1. At a right angle use, after reflection and permutation, $q=(1-x,y,0)$ in $[0,1]^3$. This matches incoming and outgoing uniform flux, is divergence free and costs $2/3$. Thus resistance is at most $N_j$. Vertex disjointness and the checks above ensure disjoint current supports. Consequently
$$
 l=\max\{1/c,\ (g/R_w+G)/L\}.
$$

### Upper field: a flat ramp plus cheap local corrections

Write $V_s(t)=\operatorname{clip}(t/s,-1/2,1/2)$, odd and continued with unit voltage increment. Then
$$
 \int |V_s'|^2\,dt=1/s,\qquad J(s):=\int(V_s-V_1)^2\,dt=(s-1)^2/(12s).
$$
For a transverse 1-Lipschitz weight $\lambda\in[0,1]$, the integral along a line of the squared gradient of $(1-\lambda)V_1+\lambda V_s$ is at most $1+J(s)$ by convexity for the axial term and the Lipschitz bound for the transverse term. This is an energy bound, not an assumed current distribution.

On each wire's central unit square use $V_\ell$; across its eight neighbours blend to $V_1$ using $\lambda$ equal to one minus maximum-norm distance from the central square. The measured collar is low wherever these gradients may be nonzero. Charge the entire centre as high, giving per wire
$$
 E_{\rm wire}=1/\ell+8(1+J(\ell))/c.
$$
When there are no flares, use $V_1$ on the rest of $D$. Its only active layer is low there. Outside $D$, blend away from $V_1$ to $V_T$ with $\lambda=\min(1,\operatorname{dist}_\infty(\cdot,D))$, using $V_T$ throughout if $D$ is empty. All active layers outside $D$ are low. Thus
$$
 E_0=z E_{\rm wire}+\frac{d-9z+b(1+J(T))+(L^2-d-b)/T}{c}.
$$
The neighbour ring covers the entire interpolation zone up to measure zero.

For $g>0$, retain $V_1$ outside wire patches and transverse $8\times8$ flare patches. On a flare set $p=|t|$ and $\rho=\max(|Y|,|Z|)$. For positive $t$ subtract from $V_1$ the bilinear interpolant of the following table divided by 1,000, zero outside its domain. Reflect the voltage oddly in $t$.

|$p$ down, $\rho$ across|0|1/2|1|2|4|
|---:|---:|---:|---:|---:|---:|
|0|0|0|0|0|0|
|1/2|246|163|54|18|0|
|1|91|74|49|18|0|
|2|25|24|22|13|0|
|4|0|0|0|0|0|

These are fixed trial coefficients, not fitted specimen conductivities. Continuity at patch edges and the zero row at $p=0$ ensure an admissible potential. Charge all material as high **except** the known low part $p<1/2,\rho>1/2$ of the seam. The patch energy is at most
$$
 P(c)=3710003/6000000+5887181/(100000c).
$$
To verify this, integrate $16\rho(U_p^2+U_\rho^2)$ in the positive quadrant of $(p,\rho)$ over each grid rectangle; the square area derivative is $8\rho$, and the factor two accounts for both axial sides. Each derivative is affine in the other variable. The function named "access" in [probes.py](probes.py) performs the rational integrations. The longitudinal support fits within the period, and the distance tests forbid patch overlaps of positive volume. Hence
$$
 E_1=gP(c)+z E_{\rm wire}+(L^2-64g-9z)/c.
$$
Use $E=E_1$ when $g>0$ and $E_0$ otherwise. The bare seam ramp and uniform coefficient bounds are always available, giving
$$
 u=\min\{1,\ E/L,\ [g+z+(L^2-g-z)/c]/L\}.
$$
All this depends only on measured supports and pointwise coefficient bounds. Neither cubic symmetry nor a guessed completion is used.

## Calibration, failures and what the numbers cost

* **Same low-order information is not the claim.** M3 has equal phase fractions, both phases winding, equal minimum winding cuts and small differences in all orders up to eight. Exact low-order statistics may distinguish the pair. Under a total-variation error radius at least half their discrepancy, the midpoint of their label laws is compatible with either. The sparse probes are additional spatially registered information, not functions of those noisy laws.
* **Volume only.** At $c=10^6$ both have the same half-fraction arithmetic/harmonic bounds $[2/(c+1),(1+1/c)/2]$. The isotropic 3-D [Hashin–Shtrikman benchmark](https://doi.org/10.1063/1.1728579) has width about 100,001. The older [2-D corner-graph bound](../corner-graph-bridge/README.md) is a different guarantee: a complete labelled image plus a graph solve, width at most $11/6$ before coding. Its one-byte summary at fixed contrast is not a one-byte acquisition.
* **Exact projections as a separate baseline.** If $p_{yz}$ counts high sites on an axial line and $m_x$ counts them in its transverse plane, straight independent line currents and potentials depending only on $x$ give
$$
 \frac1{L^2}\sum_{y,z}\frac{L}{p_{yz}+c(L-p_{yz})}
 \ \le k\le\
 \frac{L}{\sum_x cL^2/[L^2+(c-1)m_x]}.
$$
Indeed the line resistances are $p_{yz}+c(L-p_{yz})$, while the plane conductances sum locally to $m_x+(L^2-m_x)/c$ and their reciprocal values set the optimal axial voltage drops. For M3 at 256 the intervals overlap and each width is about 196.59. This tests these **bounds**, not every possible use of projections. The baseline reads the whole fixture offline. A physical device returning line integrals is a different oracle; the point-query lower bound does not cover it.
* **Contrast.** For M3 the lower-to-upper separation at $c=10^3,10^4,10^5,10^6$ is respectively about $0.170,1.580,9.112,17.415$ at 128 and $0.123,1.199,9.831,35.092$ at 256. When the intervals overlap, as at $10^3$, the detector cannot rank the samples. A value below one does not imply reversal.
* **Registration and missing labels.** Translating each of the four M3 masks one layer along $x$ leaves the true conductivity unchanged. All four translated tests abstain. Flagging the central label unknown also triggers abstention. This is not a seam finder.
* **False labels.** If the reader of M3-A reports only its eight differing central-seam sites as in B, the detector accepts **B's disjoint interval** at both sizes. At 256 this is eight false readings among 467,501. No unconditional accuracy follows from a low global error rate. Under an additional idealized assumption of nine fresh independent readings per site with conditional error probability at most 1% each, majority vote gives per-site risk at most the upper tail of a binomial $(9,0.01)$ starting at five. A union bound for at most 503,316 distinct sites gives a probability below 0.00614 of any wrong majority. This costs nine times as many reads and does not cover correlated errors or misregistration.
* **Storage, not acquisition.** For $1\le c\le10^6$, encode the final interval outward in two 12-bit indices using $r=255/256$. Store the smallest $i$ with $r^i\le l$ and the largest $j$ with $r^j\ge u$. Since $r^{4095}<10^{-6}$ both fit. The decoded $[r^i,r^j]$ has width at most $r^{-2}u/l$. M3 at 256 uses hexadecimal 54949a and 9788d5; both decoded widths remain below two, with separation above 34.94. The three bytes store an answer for **one** direction and contrast, not a certificate transcript or a universal decoder for unknown materials.

## Reproduction

From the repository root, with Python 3.10+ and NumPy, run:

    python3 -B probe-certificates/calibrate.py

[calibrate.py](calibrate.py) pins and verifies all twelve raw SHA-256 hashes, checks query counts, computes exact endpoint and projection ratios, exercises false labels, unknown labels and shifted seams, and tests the outward code. Only the M3 fixture generator needs NumPy. To run the older fixtures without M3 or NumPy add the option --old. The test harness creates whole fixtures to provide an oracle, check hashes and compute separate baselines. The detector itself receives only a point callback, never the fixture or its generator. No claim is made that full-image file loading is itself sparse acquisition.

The M3 256 inputs (one 0/1 byte per voxel, $z$ fastest) have SHA-256:

    A f78df54797facdc74fd3dfe4e2ccd825fc7d5b82be49510d667c8bfed8fb91b7
    B 8ea096ea36e5c8e4f0e6bd70250ccfcaae7f732c43b69c544ad2bd2e912b2086

The deterministic calculations validate finite checks and arithmetic. The continuum admissibility argument is on this page, not delegated to a numerical solver.
