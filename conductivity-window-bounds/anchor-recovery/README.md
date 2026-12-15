# 方窗够大时，怎样从计数找回整幅材料图？

SHIN09-git · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助研究草稿

在[原来的周期导电模型](../README.md)里，窗口有方向、相标签和出现次数，但丢掉了起点。这里不增加任何观测，反而连原先提供的全位移两点表也不必另给。

| 问题 | 可以证明的范围 |
|---|---|
| 同样的数据最多对应几种全图？ | 窗边长超过半周期，至多两种（平移视为同一种），唯一未排除的是指定的独立交换 |
| 何时一定只剩一种？ | 窗边长达到周期的四分之三就够，有限偶数周期也覆盖，导电率最坏误差严格为零 |
| 互为反色的两图能差多大？ | 超过半周期必为平移；达到或渐近逼近半周期，固定相对比度时导电率差一致趋零；任何固定的更小比例都可有[正的极限差](../subhalf/THEOREM.md) |

**为什么没有坐标还能找回位置？** 例如一块自身转 90° 后不变的图样，通常和它在全图中的三个旋转副本一起出现。把它的出现次数除以 4 看余数，就能看出它在几个特殊位置出现了几次。对只转 180° 不变的图样也做一次奇偶检查，四个锚点上的大块就几乎被找齐了。再用傅里叶零点和一个四点图样排除最后的交换。

[完整证明](THEOREM.md)区分了**任意两图**与**互补对**。半周期到四分之三之间的一般情形仍未全部解决；不能把这两个不同的界合并成一个已知的最佳阈值。这是无噪声的精确计数论证，不是从随机采样的显微图直接恢复实验样品的算法。未经同行评议或形式化验证，不主张文献首创。

在本目录离线运行，仅需 Python 3 标准库：

~~~sh
python -B check.py
python -B check.py --eight
~~~

第一条穷举两种旋转中心下边长 2、4、6 的二相图（不限面积分数），并复核三点仍无法区分、四点才区分的端点小阵列。第二条还覆盖边长 8 的等面积二相图。程序使用完整整数图样作比较，不拿哈希相同代替图样相同。穷举只为复核，不代替普遍性证明。

### Abstract

A fourfold-symmetric binary image on a square torus of even side $L$ is determined up to translation by its oriented square patch deck once the patch side is at least $\lceil 3L/4\rceil$. For any side strictly larger than $L/2$ there are at most two translation classes, differing by one prescribed block exchange. For complementary pairs the ratio $1/2$ is a sharp asymptotic boundary for a positive effective-conductivity gap at fixed contrast; no such sharpness is asserted for general pairs.
