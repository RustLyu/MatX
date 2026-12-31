# MatX 00ad475 · 三后端电网 SpGEMM 复测

测试使用上轮 MATPOWER 8.1 的相同 6 个输入。每个文件的 SHA256 按 matrices.json 检查。来源、算例说明和生成步骤见 method.md 。所有结果仅适用于这组低度数网络的 A²。未测不同左右矩阵、改变拓扑或完整潮流耗时。

## 测量边界

- Windows x64，i7-14700K，MSYS2 UCRT64 GCC 16.1，Release。MatX Native 与 GraphBLAS 使用静态构建，AOCL-Sparse i4 静态、i8 动态。i4 和 i8 为 MatX 32、64 位索引，GraphBLAS 直接测试的 CSR pack 接口使用 uint64_t，内部索引由库决定。数值为双精度实数 J 和双精度复数 Ybus。
- 每组 3 轮，每轮先单独记录一次，预热一次，采集 7 个样本。线程上限 1 和 8，分别绑逻辑 CPU 2 和 0/2/4/6/8/10/12/14，动态团队关闭，OpenBLAS 限 1。线程上限不保证内核使用全部线程。每轮轮换后端、位宽或矩阵顺序。先跑三种公开接口构建，再跑独立专项。计时中位数为 21 个样本的中位数，three_quartiles.csv 包含四分位数与每轮首个计时的中位数。首个计时不代表进程冷启动。小幅差异应结合波动判断。
- product 使用预压缩 CSR 和 MatX SpGEMM，包含输出创建和适配层开销。每个输入先检查 AUTO 实际走 Native，再设 MATX_CSR_PROVIDER，核验乘法报告的后端与构建匹配。rebuild 在换值后重新压缩 COO 一次，再计算 product。两种值按原始值和乘以 1 + 0.001 × ((i mod 19) − 9) 的扰动值交替，i 为存储下标。
- analyze / numeric 是各构建调用 MatX 公开计划接口的分析和纯数值时间。验证三者实际均走 Native。numeric 使用现成值指针和预分配输出，保留结构零。plan_ten = analyze + 10 × numeric。
- setup / step 直接比较固定拓扑更新策略。每步都将新值复制一次，计时截止于各自产生可用结果，不含输出转为统一格式。Native 使用 MatX 计划、预分配结果和原始数组。AOCL 先创建 CSR 句柄及描述符，计 setup 为 sp2m 的 nnz_count，step 为换值和重复 finalize，重新计算列索引及数值。GraphBLAS 的 setup 创建 A 和 C 并打包输入，step 解包 CSR，换值，重新打包，调用 GrB_mxm 并等待 MATERIALIZE。它复用输入结构数组和输出句柄，每步仍做乘法结构工作。GraphBLAS 在本机沿用 MatX 关闭 JIT 的配置。各方案的内部结果布局、计算工作量和复用程度不同。
- ten 为 setup + 10 × step 的估算。setup 包含替换旧计划或旧矩阵的释放，不含用户缓冲区分配、AOCL 初始句柄创建以及公共输入准备。因此该指标用于估算迭代成本。时间单位均为 ms。按算例计算耗时比后取中位数。

## 精度

参考用独立 long double 累加，判定上限 1e-12。tri_product_err、tri_rebuild_err 对比 (A²)X 与 A(AX) 的相对 Frobenius 误差，X 为固定种子 8 列探针，含 SpMM 的舍入。公开计划与固定结构专项除了两组探针，还逐行验证全部列位置及数值，包括漏项、重复和额外位置。plan_full_err、step_full_err 是原值与扰动值中较大的逐项相对 Frobenius 误差。每个误差字段取三轮最大值。three_accuracy.csv 最后一列在 full 和 full_alt 记录输出位置数，其余记录最大绝对误差。不同指标请分别比较。

## 复现

将 benchmarks/gridbench 复制到仓库下的 build_i4/gridbench，在该目录运行。使用 Python 3、NumPy、SciPy 和 method.md 列出的 MATPOWER 文件准备输入。需 build_i4 和 build_i8 下已有 native-static、static 及 i4 的 aocl-static、i8 的 aocl-shared，均开启 MATX_BUILD_BENCHMARKS，且已构建并安装对应依赖。脚本从 Ninja 读取参数。移植时先核对 CPU 掩码、工具链和依赖路径。测试脚本及报告均在构建目录。

    python prepare.py
    python -X utf8 tri.py build
    python tri.py quick
    python tri.py run
    python -X utf8 fixed.py build
    python fixed.py quick
    python fixed.py run
    python three_summary.py
    python three_report.py

包内含基准源文件、脚本、运行日志和结果，不含原始算例、二进制矩阵和可执行文件。
