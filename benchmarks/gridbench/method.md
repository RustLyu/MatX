## MATPOWER 8.1

- [MATPOWER 8.1 源数据](https://github.com/MATPOWER/matpower/tree/8.1/data)，三个文件名和 SHA256 见 matrices.json 和 prepare.py。
- PEGASE 9241、13659。C. Josz 等，[AC Power Flow Data in MATPOWER and QCQP Format](https://arxiv.org/abs/1603.01533)。S. Fliscounakis 等，[Contingency ranking with respect to overloads](https://doi.org/10.1109/TPWRS.2013.2251015)。
- [Texas A&M ACTIVSg70k](https://electricgrids.engr.tamu.edu/electric-grid-test-cases/activsg70k/)。A. B. Birchfield 等，[Grid Structural Characteristics as Validation Criteria for Synthetic Networks](https://doi.org/10.1109/TPWRS.2016.2616385) 和 [Power Flow Convergence and Reactive Power Planning in the Creation of Large Synthetic Grids](https://doi.org/10.1109/TPWRS.2018.2813525)。

## 生成与验证

按 MATPOWER 支路状态、变比、相移、线路充电、节点并联导纳和 baseMVA 组装复数 Ybus。以原始电压幅值和相角构造网络注入的极坐标导数，取 PV、PQ 相角与 PQ 电压幅值对应的方阵 J。未另行求解潮流或加入控制器导数。J 的随机方向中心差分相对误差在 4.39e-11 到 4.85e-11 之间。CSR 坐标排序、合并重复项、去除显式零。在两个索引宽度和全部后端中使用同一份二进制文件。测试覆盖一次矩阵状态下的重复乘法，不含潮流迭代、LU 或拓扑变化。
