# 任意偶周期：超过三分之二的方窗确定整图

SHIN09-git · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助研究草稿

对于四重旋转对称的二相周期方图，给出所有位置、方向固定且保留相标签的方窗多重集。只要边长 $s>2L/3$，就能确定整图到平移，导电率最坏误差为零。例如 $L=600$ 时，原来一般偶周期的[充分条件](../column-corners/THEOREM.md)要求至少 413；现在 401 已经足够。不需要先验给出旋转中心或两点统计。

新的一步是把“只能看到附近几列”变为“其实已能测试所有移位”。若还存在两种拼法，两端系数会强制列计数满足同一条短递推。再用一个关于循环群加法的结构定理，推出这些列一定有半周期重复，于是可以用之前的四角方法排除歧义。

[完整证明](THEOREM.md) · [引用的 Lev 定理](https://arxiv.org/pdf/math/0508179#page=7) · [精确回归](check.py)

在本目录用 Python 3 标准库复算：

~~~sh
python -B check.py
~~~

检查包括折叠位置的可见性、不等跨度的合成端点、左右递推、有限循环群的分离引理以及商群参数。它们不是任意尺寸的证明，也没有复证所引用的结构定理。

本篇不处理恰好三分之二，也不证明这是最优分界。[二幂周期](../folded-correlations/THEOREM.md)仍有更好的 $s>5L/8$ 条件。一般周期的半周期附近仍未解决。

### Abstract

For binary fourfold-symmetric square tori of even period $L$, complete oriented patch decks of side $s>2L/3$ determine the image up to translation. We turn a local family of admissible column weights into all translates by a reciprocal endpoint recurrence. Lev's elementary-pair quotient theorem then forces a period in the folded column counts, reducing the problem to the earlier corner factorization. This is a sufficient bound, not a claim of sharpness.
