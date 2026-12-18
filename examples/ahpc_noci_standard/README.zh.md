# AHPC-NOCI 标准流程

[English](README.md)

请先读 [TUTORIAL.zh.md](TUTORIAL.zh.md)，再阅读 [00_system_define/ethene_dimer.yaml](00_system_define/ethene_dimer.yaml) 中的注释。本版本采用 `schema_version: 4`，只提供这一个标准算例目录。路线是 C1 对称性下的 OpenMolcas 单体 CASSCF 计算、OpenMolcas 的 RICD 或 CD 积分和 AHPC-NOCI。准备阶段使用 CPU；阶段 05 默认使用 CPU，安装 GPU 环境后可以用 `runtime.use_gpu: true` 启用 GPU 加速。

各分子的点群在 `molecules.<id>.symmetry` 下声明，本版本只能运行 C1。阶段 01 默认对选定的根计算单态 CASPT2，设置 `caspt2.enabled: false` 可以关闭。可以修改的 OpenMolcas 输入模板在 [00_system_define/templates](00_system_define/templates/README.zh.md) 下，算例里的模板优先于安装目录中的默认模板。后端及其阶段接口见 [BACKEND_CONTRACT.zh.md](BACKEND_CONTRACT.zh.md)。

单个分子的不同态之间也可以做 NOCI，见 [ethene_monomer.zh.yaml](00_system_define/ethene_monomer.zh.yaml) 和教程中的“单分子 NOCI”一节。

```text
00_system_define/       各个输入文件（YAML）、XYZ 和初始轨道
  templates/            可以修改的 OpenMolcas 输入模板
    openmolcas/         cas.in、caspt2.in、fragment_reference.in、aggregate_reference.in、integrals_ricd.in、integrals_cd.in
01_fragment_states/     各输入文件共用的单体 CASSCF 计算，如 f/GS0/S1
02_fragment_placement/  <project>/：片段坐标和旋转后的轨道
03_common_orbitals/     <project>/：公共轨道基和 .vec/.det
04_integrals/           <project>/：.one/.sys/factors.jld2
05_noci/                <project>/：NOCI 输入、结果和检查点
```

`f` 表示一种分子，`f_99` 和 `f_03` 是这种分子的两个片段。片段的顺序由 `mebf_table` 的行顺序决定，与编号的大小无关；标签的下划线两侧可以是任意字母数字串。详见教程。同一种分子、同一套几何、同一个态只做一次单体计算，各片段共用它的 RasOrb 和 CI 数据，之后各自把轨道旋转到自己的位置。

活性空间和初始轨道是否合理，以及活性空间的分析和选取，都由你负责。各个输入文件彼此独立，与名字和运行顺序无关，只按分子、几何和态的定义共用阶段 01 的单体计算：已经完成的直接复用，缺少的才计算。阶段 02–05 对每个 `project` 分别生成，每个 `project` 只使用自己的数据。

算例中的脚本只找到当前的 YAML 并调用 PATH 中的 `noci-prepare`，计算代码统一在安装目录中维护。只检查而不计算：

```bash
noci-prepare check 00_system_define/ethene_dimer.yaml
noci-prepare plan 00_system_define/ethene_trimer.yaml
```

`run_all.sh` 会启动计算，只想阅读时不要执行。
