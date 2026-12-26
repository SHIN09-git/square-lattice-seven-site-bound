# 七点统计预测方格交换降能概率的锐界

**SHIN09-git · 预印本 v1.0.0 · 2026-11-30**

[阅读预印本（PDF）](preprint.pdf) · [论文源码](preprint.tex) · [复算程序](verify.py) · [固定版本](https://github.com/SHIN09-git/square-lattice-seven-site-bound/releases/tag/v1.0.0)

关于局部统计能否确定有效导电率，后续研究给出了三分之一窗口的反例。在高、低相导电率为 1 和 $1/16$ 的等面积样品中，每个偶数边长 $L\ge4$ 都能找到一对，两图的全距离两点统计、完整窗口图样频数均相同，导电率差超过 $1/25000$。指定的 $6690\times6690$ 样品对给出约 $1.080\times10^{-4}$ 的差。[导电率证明及复算（v1.3.0）](conductivity-window-bounds/threshold.md)

在一幅含 149 条降能键的分相样品上，已知五点及以下统计后，按局部频数区间判据，最少再测五种六点形状即可确定答案，共有 11 组最小解。在另外 167 幅样品上，各组均能缩窄一部分区间，新增的精确解均为零。[最小组合、证明与跨样品检验（v1.2.0）](experiments/quench/six-site-combinations/README.md) · [四点至六点的对照](experiments/quench/terminal_orders.md)

[分相模拟与数据（v1.1.0）](experiments/quench/README.md)追踪了 168 条随机混合物的演化轨迹，并给出从单幅构型的六点统计计算误差区间的方法。在 $0.8T_c$ 的末次观测，$128\times128$ 方格上 16 幅样品均可精确求出降能概率。到了 $512\times512$，四幅样品的区间都有正宽度，中点预测的误差上限平均为 0.00715 个百分点。

在等成分二元周期方格上，均匀选择一条最近邻键，尝试交换两个端点。每条异种最近邻键具有相同的正能量代价。本文计算一次交换使总能量**严格下降**的概率能够被预测到多准。

观测量包括**所有方向、所有距离**的两点排列频率，以及一个预定窗口内**至多七个格点**的全部带标签排列频率。对每个固定坐标跨度 $R\ge3$（窗口边长为 $R+1$ 个格点），令 $E_L(R)$ 表示边长 $L$ 上所有预测器可达到的最小最坏绝对误差。我们证明

$$
\lim_{\substack{L\to\infty\\ L\text{ even}}} E_L(R)
=\sup_{\substack{L\ge4\\ L\text{ even}}} E_L(R)=\frac{5}{64}.
$$

$5/64$ 是 **7.8125 个百分点的绝对误差**。相同输入下，两幅构型的降能概率之差可逼近 $5/32$。每个固定的有限尺寸都严格低于相应上确界。论文给出一对显式的等成分周期构型，并证明局部窗口、跨边界窗口及任意远位移的两点计数均满足约束。

## 复算

需要 Python 3.10 或以上版本，仅使用标准库。在仓库根目录运行

    python verify.py

程序枚举八点邻域的 256 种填法，核对两种奇偶组的降能计数为 32 和 12。随后从坐标生成三对完整样品，以整数卷积核对每个位移的 BB 计数，比较局部七点边缘分布，并逐键重算能量。等成分时，每个位移上的 BB 计数确定 AA、AB、BA 的计数。

| $L$ | $R$ | 甲的降能键数 | 乙的降能键数 | 候选键数 | 概率差的一半 |
|---:|---:|---:|---:|---:|---:|
| 194 | 3 | 6,096 | 3,536 | 75,272 | 160/9409 |
| 256 | 6 | 7,968 | 4,488 | 131,072 | 435/32768 |
| 384 | 6 | 32,224 | 15,144 | 294,912 | 2135/73728 |

表中的半差给出相应尺寸的误差下界。对于 $L=16384$、$R=6$，仅计入方块内部的键，公式给出的下界为 $2573025/33554432$，约 7.6682 个百分点。脚本也核对了这个分数。跨尺寸的上确界 $5/64$ 由论文的上下界证明给出。

## English summary

**A sharp 5/64 bound for predicting downhill exchanges from seven-site statistics on the square lattice.** For every fixed window span of at least three lattice spacings, even exact pair statistics at every displacement together with all labelled local marginals on up to seven sites leave a sharp minimax absolute error of 5/64 in the limit of even side lengths. The target is one uniformly selected nearest-neighbor exchange on an equiatomic binary square torus with a uniform positive energy penalty per unlike bond. A spin-product expansion gives the upper bound. Explicit finite pairs match the data exactly and approach the bound. The manuscript is in Chinese with an English abstract.

## 编译与引用

使用包含 ctex、Fandol、amsmath、amssymb、booktabs、geometry、xcolor 和 hyperref 的 XeLaTeX 环境。从仓库根目录连续编译两次以解析交叉引用。

    xelatex -interaction=nonstopmode -halt-on-error preprint.tex
    xelatex -interaction=nonstopmode -halt-on-error preprint.tex

建议引用为 SHIN09-git（2026），《七点统计预测方格交换降能概率的锐界》，预印本 v1.0.0。[版本记录](https://github.com/SHIN09-git/square-lattice-seven-site-bound/releases/tag/v1.0.0)

本稿的推导、文字整理与复算程序编写使用了 OpenAI Codex 辅助。

## 授权 / License

本版采用 [SHIN09 Research License 1.0](LICENSE)。符合条件的独立用户可以借助 Claude 开展研究，也可以自行评测 Claude 并发表结果。Anthropic 及代其行事者不得使用许可覆盖的材料训练或评测 AI 模型或系统。[基础条款](MITNC-1.1.txt)和[适用范围](LICENSING.md)列出具体条件和例外。

This release uses the [SHIN09 Research License 1.0](LICENSE). Eligible independent users can use Claude for research and publish their own evaluations of Claude. Anthropic and those acting for it may not use covered material to train or evaluate AI models or systems. See the [Base Terms](MITNC-1.1.txt) and [scope and exceptions](LICENSING.md).
