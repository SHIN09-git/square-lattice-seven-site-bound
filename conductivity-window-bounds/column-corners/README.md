# 不限周期的四角筛选

SHIN09-git · AI for Materials · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助研究草稿

**任意偶数周期 $L$**，只要有向完整方窗的边长 $s>11L/16$，四重对称二相周期图就由这些方窗的出现次数唯一确定到平移。于是[原模型](../README.md)的导电率最坏误差为零。比如 $L=240$ 时，原先足够的 180 现在可以降到 166。

怎么排除[四个锚点只剩一次对调](../anchor-recovery/THEOREM.md)的歧义？先把半周期对角平移会变号的部分抽出来。用附近各列的差异像素数筛选，发现任何残存的歧义都被挤到四个窄角。再用两点统计证明，这四角甚至必须是同一小图样按指定符号平移四次。如此严格的排列，可以用已有的[混合四点关系](../folded-correlations/THEOREM.md)排除。

[完整证明](THEOREM.md) · [整数检查](check.py)。严格大于的边界未含在这里。周期为 2 的幂时，仍可直接用先前更强的 $s>5L/8$。一般图的最佳分界尚未确定；本文不是声称小于或等于此界就一定不能恢复。未经同行评议或形式化验证。

在本目录离线运行（仅 Python 3 标准库）：

~~~sh
python -B check.py
~~~

- 17,550 个一维折叠位置配置，含 602 个恰有两种不可见提升的情形；
- 56,487 个对称列集合，562 个通过首轮距离筛选，其中 54 个仍有跨组近邻，须再做中部筛选；
- 在样例素数域中核对 11,968 个奇奇频率分解与 32 个混合零和四频组。这些测试只核对离散步骤，不代替任意尺寸的推导。

### Abstract

For every even $L$, the oriented square patch deck of side $s>11L/16$ determines a fourfold-symmetric binary square torus up to translation. A local fourth-order identity for the component odd under a diagonal half-translation yields a sieve on occupied columns. A Laurent-polynomial factorization then confines the remaining obstruction to four translated corner copies, excluded by mixed fourth-order correlations.
