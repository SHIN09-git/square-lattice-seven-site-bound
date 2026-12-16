# B. 固定边长时的误差界与接近全宽所需的噪声量级

以下仍是三维、两相各半、48 元立方对称、同一偶数边长 $L$，但两图 $s,t$ **不必互补**。用[首页](README.md)的 $D_K,E_K,R_K$ 与 $W=U-V$；$\log$ 为自然对数。实际测量若只控制每张图到一份外部表的误差，绝对误差或总变差须先用三角不等式。

## 1. 计数格

$L^3 E_K$ 是整数。若两图首次在 $q\le K$ 点有不同的标签律，取见证元组。每个真边缘都相同，所以翻转任一位都使对应标签字计数差变号。所有 $2^q$ 字的差的绝对值相同且至少为 1，故 $D_K\ge 2^{q-1}/L^3$。由于两图平衡，$q\ge2$。

结合[秩三有限群的八点恢复](../manuscripts/five-deck-six-deck/README.md)，有 $E_8<1/L^3$ 或 $D_8<2/L^3$ 就必平移相同。若前七阶完全相同，$D_8<128/L^3$ 就足够。误差均取 $10^{-4}$ 时，这三条充分条件分别覆盖偶数 $L\le20,26,108$；不表示下一个偶数就有反例。

## 2. 低阶信息如何限制整个反差区间

置
$$
 b=\frac{1-\sqrt\eta}{1+\sqrt\eta},\qquad
 a=\frac13,\qquad c=\frac{b(b^2-a)}{1-ab^2},\qquad T_p(x)=\frac{x+p}{1+px}.
$$

记 $P$ 为零均值周期梯度的正交投影，$\Pi$ 为常值投影，$A=2P-I+\Pi$。让 $A$ 逐列作用于矩阵场，$|M|_0^2=\operatorname{tr}(M^*M)/3$。对体素 $Q_v$ 定义

$$
 h_v=\left(\int_{Q_0}|A({\bf1}_{Q_v} I)|_0^2\right)^{1/2},
 \qquad H_L=\sum_v h_v .
$$

这里用的是常向量输入后的三向均方，不是任意像素内场的块算子范数。下面 §3 独立证明
$H_L\le7+2\sqrt2\log L$。

**定理 B1。** $K\ge3$，令
$$
 d_K=\min(D_K,4E_K),\qquad
 u=\min\{1,H_L^2 d_K/(1-a^2)\}.
$$
则

$$
 \boxed{\ \frac{|k_s-k_t|}{W}
 \le\min\left\{1,\ b+\frac{1-b^2}{1-c^2}\,u\right\}.\ } \tag{1}
$$

若另知 $t=-s$，还可与下式取小：

$$
 \boxed{\ \frac{|k_s-k_{-s}|}{W}
 \le\min\left\{1,\ b^2+\frac{2u}{1+\sqrt{1-u^2}}\right\}.\ } \tag{2}
$$

**证明。** 按[逐阶展开 (1)](../deck-response-law/README.md)，用复反差变量 $z$，实点 $b$ 处的归一化响应 $X_s(b)=(k_s-\sqrt\eta)/(k_s+\sqrt\eta)$ 在整个单位圆盘解析且模不超过 1。简述推导：归一化局部导率为 $(1+zs)/(1-zs)$，实部为正，周期能量配对给归一化有效导率实部为正，Cayley 变换故入圆盘。令 $p$ 为局部导率减 1 乘真实电场，取输入 $w$ 为平均电场与平均电流之和，则 $p=zs(w-Ap),\ \Pi p=X_s w$。在三方向取迹平均，因两相等体积、三维立方对称，

$$
 X_s(z)=a z^2+\gamma_s z^3+O(z^4),\qquad
 \gamma_s=\left\langle s |A(sI)|_0^2\right\rangle .
$$

二次项为 $1-2/3$，来自非零频率的梯度投影迹为 1；三次项来自 $A$ 自伴。两次 Schwarz 引理及一次圆盘自同构给

$$
 X_s(z)=z^2 T_a(z F_s(z)),\qquad
 |F_s|\le1,\qquad \alpha_s=F_s(0)=\gamma_s/(1-a^2).
$$

实反差时系数与函数值都为实。解回物理导率的分式变换，把 $F_s(b)=\pm1$ 分别送到 $U,V$，直接整理为

$$
 Y_s=\frac{2k_s-U-V}{W}=T_{-c}(F_s(b)).
$$

由 Schwarz–Pick，$T_{-b}(\alpha_s)\le F_s(b)\le T_b(\alpha_s)$。再复合 $T_{-c}$，上包络为 $T_{(b-c)/(1-bc)}$，下包络为 $T_{-(b+c)/(1+bc)}$。因 $|c|<b$，前者凹、后者凸。它们在 $\alpha=c$ 的值为 $b,-b$，导数皆为 $(1-b^2)/(1-c^2)$。比较两条切线即得
$$
 |Y_s-Y_t|/2\le b+\frac{1-b^2}{1-c^2}\,|\alpha_s-\alpha_t|/2.
$$

现在展开三次项，对共同格点平移平均。三自旋矩在位移 $0,v,w$ 处的系数为
$$
 C_{vw}=\int_{Q_0}\tfrac13\operatorname{tr}
    \big[A({\bf1}_{Q_v}I)^* A({\bf1}_{Q_w}I)\big],\qquad
 \sum_{v,w}|C_{vw}|\le H_L^2 .
$$

每个三自旋矩之差至多 $2D_K$。另用 $f=(1+s)/2$，$A$ 杀常量、在零均值场上为等距映射，故
$\gamma_s=8\langle f |A(fI)|_0^2\rangle-1$，其差也至多 $8 H_L^2 E_K$。因此 $|\alpha_s-\alpha_t|/2\le u$，得 (1)。若已知逐元组误差条，可保留 $|C_{vw}|$ 分别加权，不必统一替换成最坏误差。

**补图增强。** 这里仅使用 $X_{-s}(z)=X_s(-z)$，不是三维倒数对偶。因此
$F_{-s}(z)=-F_s(-z)$，特别是 $|\alpha_s|\le u$。若 $u=1$，(2) 平凡。否则记 $F=F_s=T_\alpha(z g(z))$，$\alpha=\alpha_s$，$|g|\le1$。归一化半差为
$$
 |Y_s-Y_{-s}|/2=\tfrac12 |T_{-c}(F(b))+T_c(F(-b))|.
$$
实参数的 $T$ 彼此交换，而且
$\max_{[-1,1]}|T_\alpha(x)-x|=2|\alpha|/(1+\sqrt{1-\alpha^2})$。
故去掉两个 $T_\alpha$ 对半差的代价至多 (2) 的第二项。余下
$$
 \tfrac12 |T_{-c}(b g(b))-T_{-c}(b g(-b))|.
$$
令 $v=g(0)$，两处 $g$ 值均在 $[T_{-b}(v),T_b(v)]$。余项至多
$$
 \frac{b^2(1-c^2)(1-v^2)}
 {(1-bcv)^2-b^2(v-bc)^2}\le b^2 .
$$
分母是两个正分母的乘积；减去 $(1-c^2)(1-v^2)$ 等于
$(1-b^2)[(v-bc)^2+c^2(1-v^2)]\ge0$。证毕。

## 3. 体素投影核的显式对数界

**引理。** 对每个偶数 $L\ge2$，有 $H_L\le7+2\sqrt2\log L$。

**证明。** 平移不变性与 $A^2=I-\Pi$ 给 $\sum_v h_v^2=1-L^{-3}$。环面格距 $\ell^\infty\le1$ 的至多 27 项之和至多 $\sqrt{27}$。$L=2$ 已完。其余均为分离体素，不涉及奇异对角项。

为保留常数，把 $A$ 分解成
$$
 A=2[P-(I-\Pi)/3]-(I-\Pi)/3.
$$
后项在分离体素上贡献总计至多 $1/3$。前项是无迹的投影核。按热核表示
$P=-\int_0^\infty\nabla^2 p_t\,dt$，在 $T=L^2/(4\pi)$ 截开；按傅里叶乘子理解即可。长时间部分在频率 $n\ne0$ 的矩阵为
$2(\hat n\hat n^\mathsf T-I/3)e^{-\pi|n|^2}$。故它与刚才 $1/3$ 的行和合计至多
$$
 1/3+(2\sqrt2/3)\big[(1+2/(e^\pi-1))^3-1\big]<0.62. \tag{3}
$$

短时间用自由热核 $(4\pi t)^{-3/2}e^{-|x|^2/(4t)}$ 周期化，取 Hessian 的无迹部分。每个实空间提升在 $r=|x|>0$ 逐项积分为
$$
 \frac{-2\Gamma(5/2,\pi r^2/L^2)}{\pi^{3/2}r^3}
   (\hat x\hat x^\mathsf T-I/3).
$$
$\Gamma(\nu,z)=\int_z^\infty t^{\nu-1}e^{-t}\,dt$。上式归一化 Frobenius 模为
$$
 \kappa(r)=\frac{G(\pi r^2/L^2)}{\sqrt2\pi r^3},\qquad
 G(x)=\Gamma(5/2,x)/\Gamma(5/2).
$$

把 $Q_0$ 中心平移到原点，置 $d=\sqrt3/2,\ R=3/2$。每个分离体素的每个实空间提升内 $|y|\ge R$。先对提升求和及 $y$ 积分用 Minkowski，再把并集放大到整个球外，所以短时间远项之和至多

$$
 \int_{|y|\ge R}\left(\int_{Q_0}\kappa(|y-x|)^2 dx\right)^{1/2}dy .
$$

令 $r=|y|$，用 $|x|\le d$ 把 $G$ 以 $G(\pi(r-d)^2/L^2)$ 控住。在半径 $r$ 的球面上用 Cauchy–Schwarz，并用直接的一维积分
$$
 \mathbb E_{\omega\in S^2}|r\omega-x|^{-6}
 =\frac{r^2+|x|^2}{(r^2-|x|^2)^4}
 \le\frac{r^2+d^2}{(r^2-d^2)^4}.
$$
于是上述积分至多
$$
 2\sqrt2\int_R^\infty G(\pi(r-d)^2/L^2)
 \frac{\sqrt{1+z}}{(1-z)^2}\frac{dr}{r},\qquad z=d^2/r^2.
$$
把根号用 $1+z/2$ 控住。括号因子超过 1 的部分可用 $G\le1$，积分至多
$$
 \tfrac12\int_0^{1/3}\frac{5/2-z}{(1-z)^2}\,dz
 =3/8+\tfrac12\log(3/2).
$$
余下的 1 用 $G$ 的尾概率计算。令 $Z$ 服从形状 $5/2$、率 1 的 Gamma 分布，故 $\mathbb EZ=5/2$。由 Fubini、Jensen 和 Cauchy–Schwarz，
$$
 \begin{aligned}
 \int_R^\infty G(\pi(r-d)^2/L^2)\,\frac{dr}{r}
 &=\mathbb E\log^+\frac{d+L\sqrt{Z/\pi}}R\\
 &\le\log(L/R)+\tfrac12\log\!\left[(R/L)^2+
       (d/L+\sqrt{5/(2\pi)})^2\right].
 \end{aligned}
$$
这里 $\log^+x=\max(0,\log x)\le\frac12\log(1+x^2)$。当 $L\ge4$，末项小于 $0.187$。由 $\log(3/2)>0.4$，合计
$$
 H_L\le\sqrt{27}+0.62+
 2\sqrt2[\log L+3/8-0.2+0.187]<7+2\sqrt2\log L.
$$
以上短时积分只在距离正的体素上用，提升尾有高斯衰减；没有将像素内场离散成常量。证毕。

## 4. 数字与量级

$L=1000,\ \eta=1/4$ 时，$W=1/14,\ b=1/3,\ c=-1/13$，$H_L<26.57$。只要 $K\ge3$：

| 两图已知误差 | 任意上述两图的绝对导率差 | 若两图还逐体素互补 |
|:---|---:|---:|
| $D_K\le10^{-4}$ | $<0.029$ | $<0.0137$ |
| $E_K\le10^{-4}$ | $<0.0442$ | $<0.032$ |
| $R_K\le10^{-4}$ | $<0.0264$ | $<0.0108$ |

相对误差一行用 $2D_K\le R_K(1-D_K)$。这些是充分上界，不是最小可能常数。固定 $L$ 的极小误差还要与 §1 的计数格结合。

**定理 B2。** 固定 $K\ge3,\ 0<\eta<1$。令 $\delta_K^*(L,\theta)$ 为同一边长 $L$、绝对导率差至少 $\theta W$ 的平衡立方对称图对的最小 $D_K$。当 $b<\theta<1$ 时，每个充分大偶数 $L$ 均有
$$
 \delta_K^*(L,\theta)=\Theta_{K,\eta,\theta}((\log L)^{-2}).
$$
换成 $E_K$ 或 $R_K$ 同样成立。若候选类只取互补图，结论覆盖更宽的 $b^2<\theta<1$。

**证明。** (1) 给一般类
$d_K\ge(\theta-b)(1-a^2)(1-c^2)/[(1-b^2)H_L^2]$；(2) 用 $2u/(1+\sqrt{1-u^2})\le2u$ 给互补类
$d_K\ge(\theta-b^2)(1-a^2)/(2H_L^2)$。用 §3 及 $R_K\ge 2D_K$ 得下界。上界均由[同一边长的全元组构造](statistics.md)给出，且构造是互补图。没有据此确定较小 $\theta$ 时的最优量级，也未声称常数在 $\eta\downarrow0$ 时一致。
