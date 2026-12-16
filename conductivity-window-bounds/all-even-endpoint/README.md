# 八分之五：所有偶周期，包含端点

[定理与最后一步](THEOREM.md) · [严格不等式](../all-even-strict/THEOREM.md) · [半周期以下的反例](../subhalf/THEOREM.md)

四重旋转对称、两相、正方偶周期的图，完整有向方窗只要达到整周期的 **5/8（向上取整）**，全部平移起点的窗口多重集就确定整图到平移。此前恰差一格的是 8 的倍数周期，例如周期 24 由 16 格降到 15 格。这里不称 5/8 最优，不说采少量窗口即可重建，也不是对实测样品的验证。

## 读法

1. [四锚点](../anchor-recovery/THEOREM.md) 把非平移歧义限制为两组反号小块。[所有偶周期严格界](../all-even-strict/README.md)解决严格大于的情形，且给出前序依赖。
2. [轴标记](../axis-endpoint/THEOREM.md)、[全方向标记](../marker-endpoint/THEOREM.md) 处理次数刚好到达插值极限时的额外情形。
3. [真周期](../period-endpoint/THEOREM.md)排除低阶重复，[闭菱形](../diamond-endpoint/THEOREM.md)与[闭弧证书](../diamond-endpoint/SPARSE.md)把余下分为两个频移分支。
4. [最后一步](THEOREM.md)保留恰为 1/4 的切片，以正误差预算排除两支。引用的群论结构定理及张量分拆定理分别在对应笔记中列明。整个工作是研究证明草案，仍需外部复核。

## 复算

从本目录运行（Python 3.10 以上标准库，整链另需命令名为 `c++` 的 C++17 编译器）：

```sh
python -B closed.py
python -B projection_closed.py
python -B replay.py
```

前两行是本步专用证书。最后一行已包括前两行，另在临时目录编译前文的固定整数枚举，并依序运行整条证明链上的有限检查与回归，共 23 个 Python 脚本及 1 个 C++ 枚举。失败即停；不请求网络、不下载数据。它不验证解析证明本身，不包括另一个方向的导电率下界构造，也不包括可选的小尺寸 `--eight` 穷举。复算须保留仓库中各同级目录。
