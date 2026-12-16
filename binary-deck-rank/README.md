# A sharp rank-only bound for full binary decks, for every rank at least two

**研究证明稿。** 这里的秩 $r$ 是有限阿贝尔群的最少生成元数。对 $r\ge2$，保留全部平移计数时，任意这样的群上至多 $2r+2$ 点即可确定一个子集到平移；而对每个 $r$，固定用 $(\mathbb Z/60)^r$ 已能构造等成分的 $2r+1$ 点反例。因此这是**按秩取最坏情形的锐界**，不是对每个群的精确公式。二维的降能概率实例另见 [full-six-deck](../full-six-deck/README.md)；下文不依赖该稿。本文不给出首创性结论，也未经过形式化或同行评审。

## Statement and conventions

For a finite abelian group $G$ and $f:G\to\{0,1\}$, define the cumulative deck of order $k$ by the counts
$$
N_f(D)=\sum_{x\in G}\prod_{a\in D} f(x+a),\qquad D\subseteq G,\quad |D|\le k .
$$
Only translations are factored out. All offsets are allowed, not just offsets in a small window. Labelled binary counts are equivalent by inclusion-exclusion. Write $r_{\rm set}(G)$ for the least such $k$ guaranteeing recovery up to translation for all subsets.

The rank is the least number of generators, equivalently
$$
r=\max_{p\mid |G|}\dim_{\mathbb F_p}G_p/pG_p
 =\max_{p\mid |G|}\dim_{\mathbb F_p} G[p],
$$
where $G_p$ is the $p$-primary component and $G[p]$ is the kernel of multiplication by $p$. The equal dimensions follow by counting the kernel and image. A generating set must span each displayed quotient. Conversely, lifts of a basis generate the corresponding primary component by iterating modulo $p$, and componentwise lists padded to the maximum size can be combined by the Chinese remainder theorem (CRT).

**Claim.** For every integer $r\ge2$,
$$
\max_{\operatorname{rank}G=r} r_{\rm set}(G)
=r_{\rm set}\!\left((\mathbb Z/60)^r\right)=2r+2 .
$$
The witnesses have density $1/2$. The same equality holds on any rank-$r$ group surjecting onto $(\mathbb Z/60)^r$: pull back the indicators, multiplying each count by the kernel size and removing repeated projected offsets. A translation between the pullbacks would induce one downstairs.

## 1. Reducing ratios to signs

Suppose $f,g$ have the same cumulative deck up to $K=2r+2$. The empty set is trivial. For nonempty sets let $\widehat f(a)=\sum_x f(x)\overline{a(x)}$ and write $\widehat G$ additively. The Fourier transform in $d_2,\ldots,d_j$ of
$$
\sum_x f(x)\prod_{i=2}^j f(x+d_i)
$$
is $\prod_{i=1}^j\widehat f(a_i)$ with $a_1=-\sum_{i=2}^j a_i$. Repeated offsets are allowed since $f^m=f$ for $m\ge1$. Therefore all zero-sum products through length $K$ agree. In particular the two supports coincide, say $S$, with $0\in S$, and $\rho(a)=\widehat g(a)/\widehat f(a)$ is unit-modulus on $S$, equals 1 at zero and has product 1 on each such relation. Inversion of frequencies inverts the ratio.

Let $n$ be the exponent of $G$. For every unit $u$ modulo $n$, $uS=S$, and $\rho(ua)$ is obtained from $\rho(a)$ by the automorphism $\zeta_n\mapsto\zeta_n^u$ of the cyclotomic field. This uses rational input values, not general real ones.

Write $H=\langle S\rangle$ and $D=\bigcup_{a\in S} 2\langle a\rangle$. For any $x=2ma\in D$, choose units $u,v$ with $u+v=2m\bmod n$. At each odd prime dividing $n$ choose $u$ avoiding $0,2m$; at 2 choose it odd, and use CRT with $v=2m-u$. Define
$$
\psi(x)=\rho(ua)\rho(va).
$$
Two representations give a relation of length four, so this is well-defined. For relations in $D$ of length at most $r+1$ the product of $\psi$ is 1 by expansion. Thus $\psi$ is a character on each $2\langle a\rangle$ (use lengths one, two and three, hence $r\ge2$) and $\psi(2a)=\rho(a)^2$.

It extends to a character of $2H$. Indeed, for each primary component $P=(2H)_p$ the projections of $2a$ still lie in $D$, being integer multiples of $2a$ by CRT. They generate $P$. Choose $b_1,\ldots,b_k$ among them lifting a basis of $P/pP$. Then $k\le r$ because $P[p]\subseteq\widehat G[p]$ and the dual has the same elementary divisors. The lifts generate $P$: $P=\langle b_i\rangle+pP$ iterates until $p^mP=0$. Define
$$
\chi_p\left(\sum_i m_i b_i\right)=\prod_i\psi(m_i b_i).
$$
Subtracting representations uses at most $k$ terms after combining within each cyclic subgroup; this proves well-definedness, and multiplication follows on the same subgroups. Comparing with $\psi$ on $D\cap P$ uses at most $k+1$ terms. The product of the $\chi_p$ agrees with $\psi$ on $D$, since all primary projections of each $x\in D$ belong to its same doubled cyclic subgroup.

Extend this character from $2H$ to $\widehat G$, writing $\chi$ for the extension. For completeness, to adjoin an element $y$ to a subgroup, let $m$ be least positive with $my$ already in the subgroup and take any $m$-th root of the prescribed value there; this is consistent precisely because the return times are multiples of $m$. Now
$$
\sigma(a)=\rho(a)/\chi(a)\in\{+1,-1\}\quad(a\in S).
$$
Its products still equal 1 on all short relations. Also $\sigma(ua)=\sigma(a)$ for units $u$: the character values are $n$-th roots, and the residual signs are rational.

## 2. The parity equations cost at most $2r+2$ terms

Split $\widehat G=T\times O$ into its 2-primary and odd parts, and write $n=2^h m$, $m$ odd. Let $H_2$ be the 2-primary component of $H$, so that $V=H_2/2H_2$ has dimension $d\le r$. A 2-coordinate of a point of $S$ lies in $H_2$, by CRT. Bars below denote reduction modulo **$2H_2$**, not necessarily modulo $2T$. Write $\sigma(a)=(-1)^{e(a)}$.

We seek a linear form $\ell:V\to\mathbb F_2$ satisfying, for every pair $a=(t,u),b=(t',u)$ in $S$ with the same odd coordinate,
$$
\ell(\bar t-\bar t')=e(a)+e(b).
$$

If inconsistent, take a basis of the left-hand vectors from among the equations, assign the specified values there and choose one violating equation. Using just the basis vectors in its expansion and the violating equation gives $j\le d+1$ pairs whose differences sum to zero in $V$, while their right-hand sides sum to 1. The first $j-1$ differences are independent; this includes a possible violation at the zero vector.

Form the frequency list $a_i,-b_i$. Its odd total is zero, the 2-total $z$ belongs to $2H_2$, and the sign product is $-1$. The endpoint images span dimension $s\ge j-1$ in $V$. Add $d-s$ pairs $c,-c$ from $S$ to complete that span, without affecting either total or sign product. The length is at most
$$
2(j+d-s)\le 2(d+1)\le K.
$$
The signed 2-coordinates $t_i$ of this list generate $H_2$, by the same lifting argument as above. Thus $-z=2\sum_i m_i t_i$ for integers $m_i$. Multiply the $i$-th frequency by a unit congruent to $1+2m_i$ modulo $2^h$ and to 1 modulo $m$. This preserves every sign and odd coordinate, and makes the 2-total exactly zero. The resulting short relation with negative sign product is a contradiction.

The form exists. Dividing $\sigma$ by the character $(-1)^{\ell(\bar t)}$ on $H$, extended to the full dual as before, leaves signs $\tau$ constant on edges with the same odd coordinate.

## 3. Why the binary restriction kills all remaining signs

Here are two routes to the last step. Either suffices.

**Support graph.** Regard $(t,u)\in S$ as an edge joining $t$ to $u$; retain incident vertices only. For any component with vertex sets $A\subseteq T$, $B\subseteq O$, each set is independently stable under units of its exponent. Indeed, CRT lets us multiply just one coordinate by a unit while keeping the other fixed, so an edge stays in the same component.

The Fourier projection $f_C$ onto the component is equally the projection onto $A$ along the first factor alone or onto $B$ along the second alone. No other support edge has an endpoint there. The first convolution kernel on the primal 2-factor has values
$$
|T|^{-1}\sum_{t\in A}t(x)
$$
with integer numerators: the sum is an algebraic integer fixed by all cyclotomic automorphisms. Thus $f_C$ takes values in $|T|^{-1}\mathbb Z$ and, by the other representation, in $|O|^{-1}\mathbb Z$. The denominators are coprime, so $f_C$ is integer-valued. Orthogonality and $f=\sum_C f_C$ imply
$$
\sum_{C,x}\big(f_C(x)^2-f_C(x)\big)=\sum_x\big(f(x)^2-f(x)\big)=0 .
$$
Every summand on the left is nonnegative for integers. So each component is itself binary in space; being nonzero, it has positive mean. Each must then contain the unique DC edge $(0,0)$, proving connectivity.

Also, for $a=(t,u), b=(t,v)$, choose $w\equiv-1\bmod 2^h,\ w\equiv-2\bmod m$. This is a unit and
$$
a+a+wa=(t,0)=b+b+wb.
$$
The six-term relation gives $\sigma(a)^3=\sigma(b)^3$, hence equality of signs, preserved on dividing by the form in Section 2. Thus $\tau$ is constant along both kinds of adjacency; connectivity gives $\tau\equiv\tau(0)=1$.

**Independent odd-projector check.** Alternatively remove the two characters by translating $g$ to $g'$; this is possible by finite biduality. Let $B$ consist of the odd coordinates at which $\tau=-1$. This is a union of unit orbits. If $P_B$ is projection in the odd factor alone, then
$$
f-g'=2P_B f .
$$
As above, $P_Bf$ has odd denominator dividing $|O|$. Since $2P_B f$ is integral and bounded in modulus by 1, it must be zero (an odd-denominator rational cannot equal $\pm1/2$). This check uses the odd-projector idea in the cyclic work cited below.

In either route the original ratio is the restriction of a character of $\widehat G$ to $S$. Fourier inversion gives a translation, proving the upper bound. The graph conclusion itself need not hold for multisets: on $\mathbb Z/2\times\mathbb Z/3$, the rows $(4,1,1),(0,3,3)$ have Fourier support $(0,0),(1,1),(1,2)$.

## 4. A fixed-exponent lower family in every rank $r\ge2$

Let $x\in(\mathbb Z/60)^r$, put $\alpha_j=x_j\bmod2$, $u_j=\lfloor(x_j\bmod4)/2\rfloor$, and $t=\sum_{j=1}^r2^{j-1}\alpha_j$. Choose the label $i$ by
$$
i=\begin{cases}
\min(t+1,r), &0\le t<2^r-2,\\
r+1, &2^r-2\le t<2^r .
\end{cases}
$$
All labels occur and label 1 occurs only at $t=0$. Define
$$
v_j=e_j,\quad z_j=x_j\bmod3 \quad(1\le j\le r),\qquad
v_{r+1}=\mathbf1,\quad z_{r+1}=x_1\bmod5 .
$$
The $z_i$ are mutually independent and independent of the mod-4 coordinates for a uniform $x$, even though the first and last use the same integer coordinate. This follows from CRT. With
$$
A(z)=1_{z=0}-1_{z=1},\qquad B(z)=1-|A(z)|,
$$
define spins
$$
X(x)=(-1)^{v_i\cdot u}A(z_i)+(-1)^t B(z_i),\qquad
Y(x)=(-1)^{1_{i=1}+v_i\cdot u}A(z_i)+(-1)^t B(z_i).
$$
Use $(1-X)/2,(1-Y)/2$ as indicators. The two terms have disjoint complementary support, so these are binary. Each wave term has mean zero. The filler has mean $(-1)^t/3$ on each of the first $2^r-2$ rows and $3(-1)^t/5$ on the last two, giving density $1/2$ in both sets.

Fix any list of shifts, condition on the base parity vector, and expand products of shifted spins. Labels are fixed in this conditioning. A term that changes sign must contain an odd number of label-1 wave factors $A$. Let $m_i$ count the wave factors of label $i$. Translating the base point by $30e_j$ preserves every label and private coordinate, flips the high bit $u_j$ in every shifted argument, and preserves the conditional measure. Thus a surviving term must have
$$
\sum_i (m_i\bmod2)v_i=0\quad\text{over }\mathbb F_2 .
$$
As $m_1$ is odd, all $r+1$ multiplicities are odd. Every label must in fact supply at least two factors in total: if there is a single wave and no filler of that label, its private coordinate averages the shifted $A$ to zero independently of all other factors. A difference therefore needs at least $2r+2$ factors. Expanding the indicators proves equality of the full cumulative $(2r+1)$-decks.

### Direct witness at the next order

To check nontranslation without invoking the upper bound, give two frequencies for each label. We specify characters by CRT coordinates. In the mod-4 coordinates take
$$
a_i=v_i,\qquad
b_i=2e_1\ (i\ne1),\qquad b_1=-2\mathbf1-2r e_1\pmod4 .
$$
For label $i$, append frequency $+1$ on the private $z_i$ to $a_i$ and $-1$ on $z_i$ to $b_i$; leave all other odd frequencies zero. The $2r+2$ frequencies sum to zero: $\sum_i a_i=2\mathbf1$ and the $b_i$ cancel it, while the private coordinates cancel pairwise.

Only the designated label contributes at either frequency, by the nonzero private frequency. Shifting $x_j$ by 30 shows the wave part has mod-4 frequency parity $v_i$ and the filler part parity zero, so they never interfere there. The private Fourier factors are nonzero: for $q=3,5$ they are $1-\exp(-2\pi\mathrm i/q)$ and $-1-\exp(2\pi\mathrm i/q)$ respectively. For the wave, the high-coordinate sum after removing $2^r$ is
$$
\sum_{\alpha:\,i(\alpha)=i}(-\mathrm i)^{v_i\cdot\alpha}.
$$
For $i\le r$ it is a nonempty sum of 1 and $-\mathrm i$; for $i=r+1$ the two rows differ only in their first bit, so the terms differ by a factor of $\mathrm i$ or $-\mathrm i$. Neither can vanish. For $b_i$ the parity factor cancels $(-1)^t$ for $i\ne1$, and for $i=1$ the only row is $\alpha=0$. Again the sums are nonzero.

Consequently just the first wave coefficient changes sign. All chosen frequencies are nonzero, so passing to indicators multiplies every coefficient by $-1/2$ in both sets. The zero-sum products differ. The sets are not translates and their decks first differ at order $2r+2$.

## 5. Reproducibility and scope

From this directory, Python 3.10+ with assertions enabled and no third-party packages:

    python -B check_rank.py
    python -B check_connectivity.py

The first checks the parity minimization, balance and separating-frequency construction for ranks 2 through 14 and independently evaluates the witness coefficients over all $60^r$ points at ranks 2 and 3 in the exact cyclotomic ring. The second exhausts all 4,095 and 262,143 nonempty subsets of $(\mathbb Z/2)^2\times\mathbb Z/3$ and $\mathbb Z/2\times(\mathbb Z/3)^2$, respectively, and checks the disconnected integer control. These finite tests do not replace the general proof.

* [Pebody (2004)](https://doi.org/10.1017/S0963548303005807): cumulative subset decks and the distinction between subsets and multisets.
* [Pebody (2017)](https://arxiv.org/abs/1607.05675): the elementary 2-group case has its own reconstruction behavior; no claim here that every group of the same rank attains the worst case.
* [Casper and Orozco (v2)](https://arxiv.org/abs/2503.21022v2): rational-valued higher autocorrelations, with general rank bound $3r+3$ and rational-valued witnesses. The present upper bound uses the binary constraint essentially.
* [Babanskyy (candidate cyclic proof, 2026), §7](https://hexagonmath.org/2610.00616v1): the odd-denominator projector idea in the second route. This note does not assume the cyclic result, and the main proof here requires $r\ge2$.

This is a research draft, not a priority claim. No noise robustness, computational efficiency, or consequence for fixed-span decks is asserted.
