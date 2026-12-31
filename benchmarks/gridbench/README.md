# 电网 SpGEMM 三后端基准

[测试方法与复现命令](three_method.md) · [输入来源](method.md) · [结果汇总](three_summary.csv)

下载本目录后在浏览器打开 three.html，或直接查看 CSV。样本来自 00ad475，覆盖 Native、AOCL-Sparse 和 GraphBLAS 的 i4、i8 构建。普通乘法强制选择供应商实现。公开计划统一执行 Native，独立专项分别测试各库的固定结构更新策略。

复测时请在仓库根目录用 PowerShell 复制到新的构建目录，避免覆盖已保存的实验数据。若目标目录已有结果，请先备份或使用独立工作区。

    Copy-Item -Recurse benchmarks/gridbench build_i4/gridbench
    Set-Location build_i4/gridbench

从 [MATPOWER 8.1](https://github.com/MATPOWER/matpower/tree/8.1/data) 取 case9241pegase.m、case13659pegase.m 和 case_ACTIVSg70k.m 放入该目录。按测试说明运行脚本。prepare.py 会重新生成 matrices.json，请与仓库中的哈希值核对。
