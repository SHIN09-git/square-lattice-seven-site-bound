# 八分之五以上的方窗，能补出没拍到的三点关系

SHIN09-git · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助研究草稿

[上一份推导](../anchor-recovery/THEOREM.md)证明了，一般偶数周期达到四分之三时，完整有向方窗的频数已能确定四重对称的二相图到平移。这里给出更小窗口下的两层结果：

- **全部偶数周期**：只要 $s>5L/8$，数据就唯一确定**所有**三点关系，即使这三个点从没在同一张照片中出现。
- **周期是 2 的幂**：同一条件还唯一确定**整图**到平移，导电率最坏误差为零。例如 $L=256$，边长 161 即足够，不再需要 192。

想法是把每个坐标折回半个周期，利用横、纵两个方向重新摆放各点。看不见的三点关系若有差异，差异既要局限在很短的区域，又要分居两个互斥的频谱。这两件事在这里不能同时满足。二幂周期还可以只解出一部分四点关系，用一个零和四频组排除最后的交换。

[完整推导](THEOREM.md) · [离线有理数检查](check.py)。本稿暂不主张八分之五是最佳常数；证明严格要求大于，不涵盖端点。二幂的恢复结论没有自动推广到任意偶数周期。未经同行评议或形式化验证。

在本目录运行（仅 Python 3 标准库）：

~~~sh
python -B check.py
~~~

脚本穷举 $L=2,4,\dots,50$ 的一维折叠三点及四点摆放、所有五行的特征标限制与六列的所有非空子集，并核对至 $L=32$ 的二幂频率代数。证明对任意相应周期的结论不依赖这些尺寸的枚举。

### Abstract

For fourfold-symmetric binary square tori of even side $L$, equality of oriented patch decks of side $s>5L/8$ implies equality of all three-point correlations. For dyadic $L$ it also implies equality of the full images up to translation. The argument combines short spatial support with disjoint frequency support, followed by a restricted Walsh-matrix recovery of mixed four-point terms.
