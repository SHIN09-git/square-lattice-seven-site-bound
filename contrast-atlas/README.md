# 图解：看完小窗，还是会漏掉导电通道

[两组 60×60 周期样品](../contrast-reversal/README.md)的可重画说明。第一张问统计相同能否保证导电率相近；第二张问同一几何的排序会不会随材料参数改变。深色相为 1，浅色相为 $0<\eta<1$。不是实物照片、实测数据或电流模拟图。

* **S**：两图同时平移，所画黄、红路线完全落在逐边相连的高导格和低导格中，长度按格数分别为 110 和 100。它们跨越的周期边首尾对齐。路线只用于说明，导电率界来自独立的、逐格守恒的连续电流试探与二维对偶。$\eta=10^{-6}$ 时，$k_0>0.028475$，$k_1<0.00003279$，故比值超过 868。两图有同样的 2,186 种完整 $4\times4$ 图样及相同计数。改为 $5\times5$ 后每图各有 3,450 种图样，按出现次数一一配对，各剩 1,044 个起点。
* **Q**：当 $1/\eta=9$ 时，$10^6(k_0-k_1)\in[-5.607,-5.604]$；当 $1/\eta=16$ 时，该量在 $[24.015,24.018]$。图中颜色仅标出导电率排序，交点按横轴比例标在 12.011 附近。两点不足以证明只有一次翻转；**唯一性和交点区间**用[全段有理多项式及节点检验](../contrast-reversal/README.md#3-剩余反差如何排除漏掉两次翻转)。

## 复算与重画

在本目录运行 Python 3.10+，保留断言，保留上游同级研究目录。

```
python -B atlas_checks.py --windows-only
python -B atlas_checks.py
python -B draw.py
```

首条只需标准库，重算 S 的小窗、路径和连续通量证书。第二条加上 Q 的八份试探复算，需 NumPy、SciPy（cg 支持 rtol）和 threadpoolctl。最后一条会重复核验并在当前目录生成两页矢量 `contrast-atlas.pdf` 及分图 `contrast-atlas-1.png`、`contrast-atlas-2.png`；另需 PyMuPDF、fontTools 和 Noto CJK 字体。默认从 `/usr/share/fonts/opentype/noto` 取 `NotoSansCJK-Regular.ttc`、`NotoSansCJK-Bold.ttc`、`NotoSerifCJK-Bold.ttc`（简中索引 2），也可用环境变量 `CJK_DIR` 指定目录。绘图仅嵌入所用字形子集，不附带独立字体文件；不同字体和库版本可能改变排版或文件哈希。

本目录不替代全五点相等、完整参数范围以及排序唯一性的证明。完整复核仍须运行 [compact.py](../contrast-reversal/compact.py)、[sign_proof.py](../contrast-reversal/sign_proof.py)、[energies.py](../contrast-reversal/energies.py) 三个脚本。
