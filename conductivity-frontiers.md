# 导电率三线研究：证明稿与复算材料

本包是周期二元体素模型的数学研究稿。不是制样或实验报告，未同行评审。前三组是本轮结果，其余目录是复算所依赖的旧稿。

## 1. 更一般的定律

看 [二维、三维及任意维的指数](deck-response-law/README.md) 和 [固定一对样品的全反差下界](uniform-contrast-transfer/README.md)。二维等体积四重对称的标量结果不能直接套到三维全立方对称材料：完整五点统计的最坏误差在三维是六次而不是七次；七点仍可遗漏八次项，八点才统一保证精确。该阶数针对全部周期，不保证固定分辨率出现明显差距。全反差证明未给出可用的最小样品尺寸或实用误差常数。

## 2. 比六点表廉价的预测特征

看 [稀疏电阻图的证明与小样本](corner-graph-bridge/README.md)。在二维周期正方像素模型，给定分割图、相导率和方向，用一个图电导值即可把连续导电率夹在上下端之比不超过 11/6 的区间。相导率之比不超过一百万且图求解满足指定认证精度时，一字节存档仍给出上下端之比小于 2 的区间。不用生成六点表，但仍须有图像和解一次稀疏方程；不是一字节原始成像，也不是直接保证排名。S 样例用码即可认证两图超过 500 倍；A 的码区间重叠；Q 上图值会排反，区间拒判。

[较小的连通反例](cluster-obstruction/README.md)和[更强但巨大的分析反例](cluster-information-limit/README.md)解释了为什么「有路」不够：双向笔直贯通、高相分量及低相孔洞等信息均相同，仍可有差异。这些反例不否定测量瓶颈容量；也未证明能从两三点表和几个低成本实体测量得到同样的精度。

## 3. 有噪声时的稳定性

看 [定义、定理与复算索引](noisy-deck-stability/README.md)。仅靠不限周期的有限阶统计，所有联合分布很接近也不能保证导率接近。反过来，若已知理想参考，并能控制不符合其局部图样的窗口比例，误差可以随比例线性收缩。例：相导率 1 与 1/4 的理想棋盘导电率为 0.5；总体异常 4×4 窗口率至多 0.01%，则任意方向误差小于 0.000752。这个数不是任意材料保证，也不能把有限抽样频率当成总体频率。

## 补遗

- [三重旋转的完整五点结果](threefold-triple-lattice/README.md)。
- [六重旋转对称与三点摘要](sixfold-triple-recovery/README.md)。
- [一个 64 位编码覆盖整个反差区间](contrast-code64/README.md)。

## 复算

从此目录运行，下列脚本均在本轮独立重跑。Python 保留 assert（不要加 -O）。一般定律脚本需要 NumPy、threadpoolctl；图值及回放需要 NumPy、SciPy，局部恒等式脚本需要 SymPy；其余见各目录说明。

- `OPENBLAS_NUM_THREADS=1 python -B deck-response-law/verify.py`
- `python -B uniform-contrast-transfer/templates.py`
- `python -B cluster-information-limit/check_frames.py`
- `python -B cluster-obstruction/rings.py`
- `cd corner-graph-bridge; python -B audit.py; OPENBLAS_NUM_THREADS=1 python -B replay.py`
- `cd noisy-deck-stability; python -B check.py`

这些复算验的是精确常数、离散模板和小样本证书，不是靠枚举验证巨型样品，也不替代解析证明。

## 噪声稳定性后续

- [三维全立方对称：有限阶统计噪声下的完整导率区间](noisy-cubic-voxels/README.md)。

- [512² 与 1024² 有限尺寸反例与复算](finite-noise-gates/README.md)。
- [二维噪声稳定性独立审阅](noisy-deck-audit/audit-zh.md)：有限尺寸界须有至少三阶统计，主结论不变。
- [256² 的计数刚性：万分之一强制平移等价](finite-noise-rigidity/pair-zh.md)。
- [六对样品的精确最大总变差、256² 宽松对照](finite-noise-gates/exact-decks.md)；[256² 刚性的纯解析补遗](finite-noise-rigidity/ap-analytic-zh.md)。

## 现实尺寸与制造误差

- [两张图都双向贯通、六点统计仍接近](percolating-gates/README.md)：1024²，在一万倍相反差下连续导率相差十倍以上。
- [原 D1024 的独立边界扰动与整像素失效](fabrication-tolerance/README.md)：严格容差界；此项仍是一通一断的旧构型。
- [128³ 与 256³ 的严格三维反例](finite-voxel-gates/README.md)：两相各半且全立方对称，八点最大总变差低于万分之一。
- [双贯通图对的联合制造容差](fabrication-tolerance/both.md)：共模粗糙边缘、独立有限接点误差下，仍过六点统计门槛并相差十倍以上。
- [双贯通、同孔形和同短窗直方图的二维反例](percolating-gates/pore-exchange.md)：严格十倍导率差；此处窗口为单窗统计。
- [分散局部缺陷的二维与三维调和壳界](fabrication-tolerance/shells.md)：可认证大量隔离缺陷；不适用于细接点或成串裂纹。
- [双图双相均三轴贯通的有限三维反例](finite-voxel-gates/bipercolating.md)：两个尺寸的四个相区各只有一个共面连通分量。
- [同最小删边数的短、长蛇形反例](percolating-gates/serpentine.md)：在 1,000 倍相反差下已有严格十倍差。
- [旧 D1024 全图独立随机翻相界](fabrication-tolerance/iid.md)：包括接口，不以试验频率估算；共用翻转图时另保统计误差。
- [真实的三维统计中点与 24 体素变更反例](finite-transport-paper/realizable-midpoints.md)：可实现观测下的预测下界和独立复算。
- [少量微观查询的严格预测界](probe-certificates/query-law.md)：分开验证点标签的查询成本和不依赖先验族的局部证书。
- [三维两相、同绕行最小割的有限反例](combined-cubic/README.md)：128³、256³ 的未扰动基准；不预先声称制造容差。
- [同一对三维反例的联合制造容差](combined-cubic/tolerance.md)：贯通、相同最小割与精确八点误差可共同保持。
- [已定位稀疏探测的跨族复算](probe-certificates/probes.md)：在 256³ 同割样本上读取不足 3% 的标签，单图导率区间倍宽低于 2；有错位和标签负控。
- [独立核验、复算记录与查新](finite-transport-paper/verification.md)：[最接近先例及比较](finite-transport-paper/prior-art.md)、[检索式](finite-transport-paper/search-queries.txt)。

### Follow-up: Registered probes after structured perturbations

[Five-port sparse-probe addendum (Chinese)](registered-probes/README.md) gives independently selectable geometry edits within the published envelope and two explicit directional certificates: under 1% or 3% exact voxel reads, the certified A/B separation exceeds 11.33 or 26.15 at phase contrast $10^6$. The acceptance checks require registered, exact labels, not arbitrary noisy sensing. The directory includes exact arithmetic and replay output.
