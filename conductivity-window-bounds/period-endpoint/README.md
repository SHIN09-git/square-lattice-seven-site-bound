# 八分之五等号：真周期分支

[证明](THEOREM.md) · [全方向标记](../marker-endpoint/THEOREM.md)

排除列计数的所有真周期。边界上的四角乘积可能恰好占满次数，改用模 4 分类和带奇奇频移的仿射纤维。三点恢复后不必假设四点全部恢复，只用均分位置的混合余项。

在本目录用 Python 3.10 以上复算：

```sh
python -B check.py
python -B -c "import runpy; runpy.run_path('../odd-half-period/check.py')['microtiles'](); runpy.run_path('../dyadic-endpoint/check.py')['mixed_rank']()"
```

第一行是 35,040 个仿射映射、435,507 个和集检查和 582,400 个混合四频组的构造回归；其中组数按生成次数计，不代表互不重复。第二行复核所引的有限模板：14 对均无解，56 个矩阵均满秩。未把一般端点恢复当成输入。
