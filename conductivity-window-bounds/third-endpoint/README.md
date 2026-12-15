# 端点也能恢复：600 像素的周期，400 就够了

SHIN09-git · 2026-12-16 · GPT‑6.3 Astra 持续模式辅助研究草稿

条件是四重旋转对称、二相、偶周期 $L$，有每一个起点的方向固定方窗及精确出现次数。**窗边长 $s\ge\lceil2L/3\rceil$ 就能唯一确定整图到平移。** 在此范围内，导电率最坏误差为零。

[前一结论](../shift-closure/THEOREM.md)要严格大于三分之二。这次补上等号。更值得单独拿走的是：**超过八分之五时就可以恢复一类加了标记的相关性**。给相隔半个周期对角线的两个像素是否相同做记号，再问另外两处的相位关系；即使四个像素不一定放得进同一个窗口，这项统计仍然能恢复。它还不能单独证明八分之五足以恢复一般整图。

- [标记引理、端点证明及有限模板](THEOREM.md)
- [循环群分离引理的证明](CYCLIC.md)，引用 Lev 与 Grynkiewicz 的结构定理
- [两个有限枚举及额外回归](check.py)

在本目录复算（Python 3.10 或更新，标准库）：

~~~sh
python -B check.py
~~~

三乘三、五乘五两个模板分别有 208 和 1,591,408 个有序块对。用必要条件初筛还剩 16 和 104 对，再用标记引理排至零。这两项枚举是证明的有限步骤；脚本另做的小阶循环群和几何回归不承担无限尺寸的证明。未做 Lean 形式化或同行评议，不声称三分之二是最佳分界。

### Abstract

The previous strict $s>2L/3$ reconstruction condition for fourfold-symmetric binary square tori of even period extends to equality. A marked two-point statistic is already recoverable for $s>5L/8$. The endpoint proof uses a cyclic separation lemma, established via critical and near-critical sumset structure theorems, and two exhaustive finite-template eliminations.
