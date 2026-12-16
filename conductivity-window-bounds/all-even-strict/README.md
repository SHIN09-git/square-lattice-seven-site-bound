# 严格大于八分之五的完整方窗：所有偶周期

[本步主证明](THEOREM.md) · [原问题](../README.md)

对于周期为偶数、具有四重旋转对称性的二相图，**完整有向方窗边长严格大于整周期的 5/8 时，全部起点的窗口频数已经把整图确定到平移**。因此这个范围内不会有两幅平移不等价的图在窗口统计完全相同的同时产生电导差。没有额外要求给出旋转中心或两点表。

上一阶段还留下二幂因子很大的周期。这一次比较同一张频率网格的两个方向：沿列补齐颜色最多增加全网的 11/64；但沿某些行补出来的颜色都必须在这些列增量里，合起来至少占 18,543/102,400。两者差 943/102,400，排除最后的分支。

**不是最优阈值声明。** [下界](../subhalf/THEOREM.md)说明固定比例小于 1/2 时可保留正的极限电导差；本步未解决 1/2 至 5/8 之间的普适阈值，也不包含端点等号。这里只讨论精确、无噪声的全窗口多重集，不是有限采样或机器学习模型误差。

## 本步复核

需要标准 C++17 编译器与 Python 3.10+ 标准库。在本目录运行，构建产物放在临时目录：

```sh
c++ -std=c++17 -O3 -Wall -Wextra -pedantic expansion.cpp -o /tmp/window-expansion
/tmp/window-expansion
python -B projection.py
python -B consistency.py
```

- [expansion.cpp](expansion.cpp) 对 10,007 对掩码做有限整数检验。两种线性上界中的一种必须对**同一掩码对的所有允许取整**都有效。
- [projection.py](projection.py) 对 28,920 个闭区间格逐一作整数外包，得到 18,659/160,000，小于推导使用的 3/25。
- [consistency.py](consistency.py) 核对常数与 15 个小、中尺寸上的单位轨道，是额外回归测试。

## 解析依赖

本文是一组工作笔记的最后一步，不能只运行本目录的程序就当作整篇证明已经形式化。

1. [锚点与反号小块](../anchor-recovery/THEOREM.md)、[三点及混合相关](../folded-correlations/THEOREM.md)、[四角分支](../column-corners/THEOREM.md)。
2. [移位关系](../shift-closure/THEOREM.md)、[对角标记与三分之二端点](../third-endpoint/THEOREM.md)、[奇半周期与乘积空间估计](../odd-half-period/THEOREM.md)、[真周期分支](../one-extra-prime/THEOREM.md)。
3. [薄条](../thin-markers/THEOREM.md)、[菱形与稀疏三循环](../diamond-markers/THEOREM.md)、[单位位移排除](../unit-branch/THEOREM.md)、[双步位移的投影条件](../double-branch/THEOREM.md)。

以各目录内列出的证明及有限检验为准。前置工作中引用了加法组合、张量分拆的外部定理。上述各阶段的旧边界是当时的进展，不是对本篇范围的额外限制。
