# 电网 SpGEMM 三后端基准

[测试方法与复现命令](three_method.md) · [输入来源](method.md) · [结果汇总](three_summary.csv)

下载本目录后在浏览器打开 three.html，或直接查看 CSV。样本来自 00ad475，覆盖 Native、AOCL-Sparse 和 GraphBLAS 的 i4、i8 构建。普通乘法强制选择供应商实现。公开计划统一执行 Native，独立专项分别测试各库的固定结构更新策略。

复测时请在仓库根目录用 PowerShell 复制到新的构建目录，避免覆盖已保存的实验数据。若目标目录已有结果，请先备份或使用独立工作区。

    Copy-Item -Recurse benchmarks/gridbench build_i4/gridbench
    Set-Location build_i4/gridbench

从 [MATPOWER 8.1](https://github.com/MATPOWER/matpower/tree/8.1/data) 取 case9241pegase.m、case13659pegase.m 和 case_ACTIVSg70k.m 放入该目录。按测试说明运行脚本。prepare.py 会重新生成 matrices.json，请与仓库中的哈希值核对。

## SpGEMM 优化前后对比

以 5a7fd60 为基线，比较符号分析、计划内存、供应商结果转换和直接换值输出 CSR。下载本目录后打开 four.html 查看交互报告。

[复测方法](four_method.md) · [性能与内存汇总](four_summary.csv) · [精度检查](four_accuracy.csv) · [Ybus 追加测量](four_ycheck.csv)

## Native SpGEMM 并行合并、工作区与批量计算

以 60e9a6c 为基线。下载本目录后打开 pzero.html，选择算例、位宽和线程上限。复数 Ybus 专项独立比较自动调度、固定 4 线程与作用域内绑核的连续和间隔调用。

[复现步骤](pzero_method.md) · [性能汇总](pzero_summary.csv) · [尾延迟](pzero_tail.csv) · [内存](pzero_memory.csv) · [误差](pzero_accuracy.csv)

## Native SpGEMM 短行排序、首次写入、索引压缩与复数乘法

以 4f6890d 为基线。下载本目录后打开 pone.html，选择算例、位宽和线程上限。复数 Ybus 专项独立比较两版自动调度和作用域内绑核的连续和间隔调用。

[复现步骤](pone_method.md) · [性能汇总](pone_summary.csv) · [尾延迟](pone_tail.csv) · [内存](pone_memory.csv) · [误差](pone_accuracy.csv)

## Native SpGEMM 常驻线程、固定分区与低延迟等待

以 acbeb6f 为基线。下载本目录后打开 ptwo.html，选择算例、位宽和线程上限。复数 Ybus 专项独立比较新旧默认调度、作用域内绑核、常驻线程和常驻绑核的连续和间隔调用。

[复现步骤](ptwo_method.md) · [性能汇总](ptwo_summary.csv) · [尾延迟](ptwo_tail.csv) · [内存](ptwo_memory.csv) · [误差](ptwo_accuracy.csv) · [交替复测](ptwo_paired.csv)
