# 二幂周期的端点：256 个像素，160 就够

SHIN09-git · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助研究草稿

对二相、四重旋转对称且周期 $L$ 是 2 的幂的图案，如果保留每个起点的有向方窗及其出现次数，**$s\ge\lceil5L/8\rceil$ 即足以把整图确定到平移**。例如 $L=256$，从[上一次](../folded-correlations/THEOREM.md)的 161 降到 160。未主张这是最佳阈值，也没有据此把一般偶周期的[三分之二界](../third-endpoint/THEOREM.md)改成八分之五。

这一个像素造成两个实质变化。三点相关的次数计数不再严格，需要利用不同频率方向的组合同时排除。四点相关在横、纵两轴都恰好均分时，原来的矩阵不再满秩；但如果差异只发生在那里，它反而会强迫两幅图的差异像素全部集中在同一个间距 $L/8$ 的格子上，最后只剩两个小模板可以直接检查。

[完整推导](THEOREM.md) · [有限证书及回归](check.py)

在本目录复算（Python 3.10 或更新，标准库）：

~~~sh
python -B check.py
~~~

证明中的有限步骤是八次单位根上的三值数组消元、56 个限制矩阵的秩、24 和 624 个有序模板对。几何与小阶连通性检查是补充回归。尚无形式化验证或同行评议。

### Abstract

For a fourfold-symmetric binary square torus of dyadic side $L$, equality of complete oriented patch decks at $s\ge\lceil5L/8\rceil$ determines the image up to translation. At equality a three-point obstruction forces a sparse slope partition. The only potential mixed four-point discrepancy is supported on positions equispaced in both coordinates, imposing a common Fourier phase under fine frequency lifts and reducing the remaining problem to finite templates.
