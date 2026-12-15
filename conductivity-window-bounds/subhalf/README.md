# 看到接近半个周期，宏观导电率仍不唯一

SHIN09-git · AI for Materials · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助的研究草稿

把二相材料切成所有可能的正方形显微图，**连方向和相别都保留**，但不告诉你每张图在原样品的哪个位置。再把所有方向和距离的两点统计也给你。这样的数据能不能唯一决定导电率？

在[原仓库的周期模型](../README.md)里，只要事先固定窗口边长占比 $\alpha<1/2$，答案仍是**不能**。这包括 40%、49%、49.9% 等任意固定比例。两幅图都满足四重旋转对称、两相各占一半，窗口多重集和两点统计逐项精确相同。对任意固定的相导电率 $1,\eta$（$0<\eta<1$），可以让两幅图的导电率之差随偶数边长增大收敛到**严格正**的数。

为什么？先在细棋盘上放四组改动。每组是一高一低两个圆盘，窗口一次只能看到一组，且总能在对面找到完全反色的搭档。局部统计因此完全看不出整幅图是否被反色。电场却能同时感受到多组圆盘；圆盘间两步相互作用中的一项不抵消，其符号大过剩余项的合计误差。[完整推导与常数](THEOREM.md)

- 对 $\eta=1/16$，导电率的极限差大于 $1300r^6$，其中 $r=\min\{(1/2-\alpha)/9,1/120\}$。若 $\alpha=0.49$，下界约为 $2.45\times10^{-15}$，说明**严格不唯一**，不代表工程上差别很大。
- [原三分之一结果](../threshold.md)在那个比例有更强的定量和有限尺寸保证。本稿不取代它，不证明 50% 恰为临界点，不给出达到极限误差界所需的最小边长，也不主张指数或常数最优。
- 不是实验材料测量或机器学习模型优劣判定。尚未经同行评议、形式化验证或完整文献优先权核查。

### 离线复算

在本目录执行（仅用 Python 3 标准库，测试环境 3.12）：

~~~sh
python -B verify.py
python -B pixels.py
python -B multipoles.py
~~~

1. [verify.py](verify.py) 用有理数复算格点和的上下界、算子范数与余项常数，**不**把整篇证明当成已形式化。
2. [pixels.py](pixels.py) 在边长 120、窗口 48 的例子上逐一数完 14,400 个起点；边长 3,600、窗口 1,764 的例子走精确的配对和距离检查，不穷举大直方图。程序不求有限尺寸的导电率。
3. [multipoles.py](multipoles.py) 是可选的独立浮点检查：用正弦函数按水平行累加周期核、在圆盘上逐步加密调和多项式并求和到第 20 次作用。对 $\eta=1/16$、$\lambda=1/40,1/60,1/300$，归一化的 $\chi_1/r^6$ 分别约为 3077.92、3077.53、3077.43；这些不是证明用的区间。$\chi_1=(K_1-1)/(K_1+1)$，$K_1$ 为除以 $\sqrt\eta$ 后的连续极限有效导电率。

### Abstract

For every fixed $0<\alpha<1/2$ and $0<\eta<1$, we construct two sequences of fourfold-symmetric equal-area binary periodic coefficients with phase values $1,\eta$. At every sufficiently large even side length $L$ their full oriented $\lceil\alpha L\rceil$-square patch decks and all ordered two-point counts coincide. Their scalar effective conductivities have a strictly positive limiting difference. We use exact pairing on a fine checkerboard, planar duality, and a norm-controlled expansion of the interaction of eight disks. The half-period endpoint and sharp quantitative bounds are not addressed.
