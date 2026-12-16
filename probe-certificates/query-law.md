# Thin witnesses, hidden gates and the exact cost of a label query

*Research note. Three-dimensional periodic scalar conduction. Proof and small exact checks, not peer review, a claim of priority or a materials experiment.*

A seam photograph can look identical in every specimen. Even the high fraction in **every** coordinate slice can agree. Nevertheless a few contacts immediately behind the seam can change directional conductivity by an unbounded factor. How many pointwise phase labels must be read? Here is a deliberately specified family for which the minimax expected cost is exact. The upper certificates also work on arbitrary completions of their measured supports, without a family prior.

## 1. Observation contract and result

The cubic torus has side $L=16n$, integer $n\ge4$, coordinates modulo $L$. A unit voxel is centred at each integer triple. Its scalar conductivity is 1 (high) or $1/c$ (low), $c\ge L^3$. Write $k=e_x^\top K e_x$ for the periodic homogenized conductivity in the $x$ direction. Nothing here replaces the continuum by a resistor network.

One query returns the **exact binary label at one requested voxel**. Coordinates, the family below, $L,c$ and orientation are known. The entire central seam $x=L/2$, its two coordinate permutations and all three arrays of coordinate-plane high counts are free: they are common to the family. The oracle does **not** include another arbitrary plane, region sum, line integral, current measurement or conductivity solve as one query. The algorithm may adapt to all earlier answers and use private randomness.

**Theorem.** For the explicit $1+\binom n2$ specimens below, each at half high volume with all signed coordinate permutations as symmetries, the following holds. Let $0\le\delta\le1/2$ and
$$
7\le H<\frac{16c}{17L^2}.
$$
An answer succeeds if it is a positive interval containing the true $k$ and its upper-to-lower endpoint ratio is at most $H$. Require success probability at least $1-\delta$ **on every specimen**, not just on average over a prior. Among such algorithms the minimum of the maximum expected query count is exactly
$$
 (1-2\delta)\binom n2 .
$$
The deterministic, always-correct cost is $\binom n2$. Even without trusting family membership, fewer than $10L^2$ registered labels suffice on these examples to verify the factor-seven intervals directly; this second procedure must decline the sharp claim if the observed certificate fails. The latter is an inspection cost, not an exact decision-tree constant.

The scale is therefore area, not volume, in this model. This is not a general area-cost recovery theorem for arbitrary composites. The lower bound holds even with the listed promises; the upper bound uses special successful witnesses. In particular the exact constant for the promise family is **not** a universal point-query lower bound for every instance or for noisy, aggregated or nonlocal instruments.

## 2. A common mask and one hidden switch

Write $h=L/2=8n$; an absolute coordinate is circular distance to zero. Let $I=\{2n+1,\ldots,6n\}$, so the signed band $|y|\in I$ has $L/2$ sites. An orbit means all signed permutations of the stated triple, reduced modulo $L$.

The base specimen $B$ is high on the following disjoint sets, and low elsewhere:

1. All absolute coordinates are at most $h-2$, and at least two belong to $I$.
2. One absolute coordinate is $h$ and the other two belong to $I$.
3. The orbits of $(h-1,i,4n+j)$ for $1\le i,j\le n$, $i\ne j$. These are parked contacts.
4. The first $7n^2+n$ orbits in lexicographic order of the triples $(a,b,p)$ with $1\le a<b\le2n$, $p\in I$.

The last reservoir has $4n\binom{2n}{2}$ available orbits, more than required. For each $1\le i<j\le n$, make $A_{ij}$ from $B$ by turning off the two parked orbits
$$
(h-1,i,4n+j),\quad (h-1,j,4n+i)
$$
and turning on
$$
(h-1,4n+i,4n+j),\quad (h-1,i,j).
$$
All four have size 48. The resulting 192-site difference sets are disjoint for different unordered pairs. The multiset of absolute coordinates across the two removed representatives equals that across the two added representatives. Signed permutations therefore preserve all high counts in every coordinate layer. No change meets any central seam.

For $m=L/2$, the first set has size $3m^2(L-3)-2m^3=L^3/2-9L^2/4$; the second has size $3m^2=3L^2/4$. The final two sets contribute $48[n(n-1)+7n^2+n]=3L^2/2$. Thus both phases occupy exactly half the volume. Symmetry makes $K=k\,\mathrm{Id}$ on these specimens. The usual common-origin coupling bounds the worst total variation over all ordered $s$-point label laws by $192s/L^3$ (also for real shifts by conditioning on the fractional origin). In particular $D_8\le3/32768<10^{-4}$ at $L=256$; this is an upper bound, not an equality claim.

## 3. Two admissible fields

Use $t=x-h$ wrapped to $[-h,h]$. A continuous potential $U$ gaining one unit per $x$ period, periodic transversely, gives
$$
 k\le L^{-1}\int \sigma |\nabla U|^2.
$$
A periodic weakly divergence-free current $q$ of unit axial flux through each cross section, with $R=\int |q|^2/\sigma$, gives $k\ge1/(LR)$. Indeed $\int q\cdot\nabla U=1$ by periodic integration by parts. Apply weighted Cauchy–Schwarz and minimize over the potentials. Disjoint unit currents of resistances $R_j$ give $k\ge L^{-1}\sum_j R_j^{-1}$ by adding them with weights proportional to $1/R_j$. All integrals are unnormalized volume integrals on the torus.

### 3.1 A common voltage witness

Let $V(t)$ be the unit ramp, slope 1 for $|t|<1/2$, constant $\pm1/2$ beyond. Let $W(t)$ be zero up to $|t|=1/2$, then have slope $1/2$ on the two intervals $1/2<|t|<3/2$, constant $\pm1/2$ outside. Put $u=\min(|y|,|z|)$ in continuous circular distances. Let $\phi$ equal 1 for $u\le n+1/2$, decrease linearly to zero over the next unit and stay zero. Use
$$
 U=\phi V+(1-\phi)W.
$$
Where $\phi=1$ the central voxel layer is low. In the transition at least one transverse voxel index has absolute coordinate $n+1$, and the other is at least $n+1$: all three layers are low. Where $\phi=0$ the only high sites on the two active layers of $W$ are the newly opened contacts of $A_{ij}$, eight per layer. These statements follow from the four sets above; the seam itself may be high where $W$ is flat.

The axial integrals of squared slope are 1 and $1/2$; in the transition convexity bounds this integral by 1. The transverse cost there is at most $\int(V-W)^2\,dt=1/4$ because $|\nabla\phi|\le1$. The three areas are $L^2-(L-2n-1)^2$, $(L-2n-1)^2-(L-2n-3)^2$, and $(L-2n-3)^2$. Weighting them by $1,5/4,1/2$ gives $I_0=158n^2+56n-13/2\le3L^2/4$ for $n\ge4$. Counting everything initially as low, then adding no more than $16/4$ for the active high contacts, gives
$$
 k_B\le\frac{3L}{4c},\qquad k_A\le \frac4L+\frac{3L}{4c}.
$$

### 3.2 A fast route in each switched specimen

Use the four transverse centres $(\pm(4n+i),\pm(4n+j))$ with independent signs (no interchange needed). Choose the smallest odd integer $w\ge\sqrt L$. Its half-index $(w-1)/2\le n$. Set
$$
 r(t)=\min(w/2,\max(1/2,|t|-1)).
$$
In a transverse square $|Y|,|Z|<r$ about a centre take
$$
 q=(1,r'Y/r,r'Z/r)/(4r^2),
$$
zero outside. The side flux vanishes, the interior divergence vanishes, and axial flux density matches across all slope changes. The four supports are disjoint. In the three central layers the one-voxel shaft is high by the switch and band. Elsewhere the enclosing $w$-square is high by set 1. Per tube,
$$
 R=\int\frac{1+2(r')^2/3}{4r^2}\,dt
 =3+\frac53(1-1/w)+\frac{L-2-w}{w^2}\le\frac{17}{3}.
$$
Consequently $k_A\ge12/(17L)$.

### 3.3 A wide but resistive route in the base specimen

A trivial lower bound $1/c$ would lose a factor $L$. Instead use the four squares forming the signed band $I\times I$, each side $s=4n=L/4$. In each, pass total flux one uniformly through the three central layers. The middle one is high and the other two can be costed as low. Compress successively into a single axial voxel column in the next two layers on either side, and use that straight column for the remaining $L-7$ length. Those four transition layers and the column are high by set 1.

For details, on a side interval let $f=1/s$, $g$ the indicator of one whole interior unit pixel and $G(v)=\int_{\rm left}^v(f-g)$. Then $G$ is zero at both ends and $|G|\le1$. With $u$ the local axial coordinate increasing from zero to one outwards on either side, the first layer uses
$$
 q_x=[(1-u)f(y)+u g(y)] f(z),\qquad q_y=\operatorname{sgn}(t)G(y)f(z),\qquad q_z=0 .
$$
The next uses $q_x=g(y)[(1-u)f(z)+u g(z)]$, $q_z=\operatorname{sgn}(t) g(y)G(z)$, $q_y=0$. Both match normal flux on every interface, have zero divergence and zero side flux. Use the same selected axial column on the two sides. By convexity of the square and $\int G^2\le s$, the costs are at most $1/s+1$ and $1+s$, respectively. The resistance per square is at most
$$
 (2c+1)/s^2+2(1/s+2+s)+L-7
 \le 32c/L^2+3L/2\le (67/2)c/L^2.
$$
Hence $k_B\ge8L/(67c)$.

The base ratio of endpoints is at most $201/32<7$. The switched ratio is at most $(4+3/(4L))17/12<7$. Dividing the switched lower endpoint by the base upper endpoint gives $16c/(17L^2)$.

## 4. Exact minimax calculation and a transferable inspection

Run the algorithm on $B$ and $A_{ij}$ with the same random coins. Until it queries the 192 changed sites, the two transcripts are identical. If it succeeds on both, it must query that difference set, since no allowed interval can cover both numbers. By the union bound, on $B$ the probability of hitting each prescribed set is at least $1-2\delta$. The sets are disjoint, so the expected query count on $B$ is at least $(1-2\delta)\binom n2$.

Conversely, with probability $\delta$ answer the base interval without looking, with probability $\delta$ answer the switched interval without looking, and otherwise read one specified site in every difference set, e.g. $(h-1,4n+i,4n+j)$. On the family the latter decision is exact, and the two interval formulas work without knowing $i,j$. This attains the stated cost. Random guessing is only a device to identify the sharp mathematical optimum in expectation, **not** the recommended certificate.

For a deterministic certificate that does not assume the picture was generated by the formula, inspect three complete layers $t=0,\pm1$ and check the support of §3.1. If an active quartet is present in both shoulders and the seam, test the four boxes in §3.2: at most $3L^2+4Lw^2<10L^2$ labels because $w<\sqrt L+2$. For the base test check instead the four transition layers restricted to the four squares, and the four straight columns: at most $3L^2+16s^2+4L<5L^2$. Count distinct labels, not the number of field evaluations. Both branches certify the directional result for **every** completion of the unobserved voxels if their tests pass, even without cubic symmetry or the known fraction. Otherwise abstain from claiming the narrow interval. The raw data can be streamed into pass/fail flags, counts and aperture coordinates; their small storage is not the query cost.

[Exact arithmetic and finite mask checks](query_law.py) validate the examples and constants. The all-size argument is the text above.
