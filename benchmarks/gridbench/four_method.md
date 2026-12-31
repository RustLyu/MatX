# MatX · SpGEMM 优化前后对照

基线为 5a7fd60，优化后为工作区新增符号分析分区、紧凑行内位置、供应商输出直接转换、CSR 换值接口的实现。测试平台为 Windows x64，Intel i7-14700K，MSYS2 UCRT64 GCC 16.1，Release。使用 MatX 的 Native 静态、GraphBLAS 静态、AOCL-Sparse i4 静态及 i8 动态构建。两次构建的基准程序独立保存，i8 AOCL 使用各自版本的 MatX DLL。测试使用 MATPOWER 8.1 的 6 份原始 CSR 输入，运行汇总前校验 matrices.json 中的 SHA256。算例来源和组装方法见 method.md。

## 设计

对 Ybus 复数矩阵和 Jacobian 实数矩阵计算 A²，双精度。线程上限为 1 和 8，绑定逻辑 CPU 2 或 0/2/4/6/8/10/12/14，关闭动态团队，OpenBLAS 限为 1。3 轮测试轮换线程和版本顺序。普通乘法组的部分轮次有独立编译任务在逻辑 CPU 16–23 上运行，仍可能共享末级缓存和内存带宽。最终修改仅影响计划分析，Plan 组全部使用最终版本与原基线重新交错测量。每轮每个算例、位宽、线程、版本、后端各用独立进程，每项单列第一次调用、预热一次、再取 5 个样本。报告给出 15 个样本中位数，four_quartiles.csv 列出首轮计时的跨进程中位数及四分位数。性能比先按同一输入计算两版耗时之比，再在 6 个算例间取中位数。小差异可能落在计时波动范围内。

- Native、AOCL-Sparse、GraphBLAS 的 product 使用已压缩 CSR，含输出分配和转换。先检查 AUTO 走 Native，再强制选择构建指定的后端并验证实际路径。rebuild 每步复制新值到 COO、压缩一次并计算 A²。原值与按存储下标 i 乘以 1 + 0.001 × ((i mod 19) − 9) 的扰动值交替。
- Plan 独立进程使用 Native 构建测量。公开计划在三种构建中均由 Native 实现。analyze 包含上一计划的释放。numeric 在预分配数组上计算，前后版本均直接借用新值指针。direct 是新增的 matx_spgemm_numeric_csr_d/z，复用已创建的 CSR 句柄，直接读取原数组。两种计划输出保留结构零，普通乘法丢弃精确零。
- direct_gain 比较旧 Native 换值重建和新 direct 稳态。它包括省去 COO 拷贝、排序压缩、重复符号处理和重建结果的收益。旧版已有纯数值数组接口，单独以 numeric_speedup 比较。direct_ten_gain 估算 10 次旧换值重建与一次分析加 10 次新 direct 的比值，未计第一次分配 CSR 的开销。

## 内存与精度

- capacity 为计划内所有向量 capacity 乘元素宽度之和，含预留空间，排除对象头、分配器开销和用户输入输出。i4/i8 公共索引始终为 32/64 位，内部乘积位置采用单个计划内的最小可用宽度。
- rss 为 Windows GetProcessMemoryInfo 提供的 PeakWorkingSetSize，单位 MiB。取 3 个独立进程中位数。在普通乘法或符号分析完成后、精度验证前记录，含输入、辅助数组、DLL、线程私有工作区和临时分配。Plan 峰值在数值输出分配前采集。initial 是读取并准备公共输入后的工作集高水位，delta 为同进程峰值差。计划容量和进程峰值不能相加。普通乘法峰值不用于推断换值接口的峰值。程序日志第二个 #peak 包含前一轮参考验证，汇总不使用它。
- 参考计算用 long double 独立累加。普通乘法、重建及 direct 以 8 列随机探针比较 (A²)X 与 A(AX)，含 SpMM 舍入。numeric 另逐项检查原值、更新值下所有结构位置及数值，full 和 full_alt 为相对 Frobenius 误差。按三轮最大值汇总，上限 1e-12。此处未测拓扑变化、LU 或完整潮流仿真。

## 复现

在各版本源码目录准备 build_i4/gridbench 和 build_i8，见 three_method.md 的依赖及 CPU 掩码要求。将 opt.cpp、opt.py 以及输入放在各自 build_i4/gridbench 中。基准读取私有计划布局，须使用对应版本源码和库。准备好该版本的 6 个构建后执行以下命令。

1. 在基线工作区执行 python -X utf8 opt.py before4，把生成的 before4 目录复制到新版同一相对位置。
2. 在新版工作区执行 python -X utf8 opt.py after4，再执行 python -X utf8 opt.py run。
3. 在新版执行 python four_summary.py 和 python four_report.py。

结果包提供原始运行记录、基准源码、汇总脚本和报告，不包含可执行文件、动态库或原始算例。

## 追加测量

针对 i4 复数纯数值阶段的高波动，主测试结束后在 8 线程配置单独交错复测 4 轮，每轮 31 次。four_ycheck.csv 含三组 Ybus 的 744 个样本，不混入主表。使用 python ycheck.py 复现。主测试中的两组计划记录已在压缩包中归并至 before4 和 after4。
