# AHPC-NOCI 标准算例教程

[English](TUTORIAL.md)

本教程配套同目录的输入文件（`schema_version: 4` 的 YAML）和 00–05 六个阶段的目录，说明输入怎么写、每个阶段做什么、各阶段的输出怎样衔接。本版本可以运行的路线是：C1 对称性，CPU，用 OpenMolcas 做单体 CASSCF 计算，用 OpenMolcas 的 RICD 或 CD 生成因子化积分，最后做 AHPC-NOCI。

## 方法概述

NOCI（nonorthogonal configuration interaction，非正交组态相互作用）用分子片段的波函数构造整个体系的电子结构。先把聚集体划分成片段，给每个片段指定一个态（乙烯可以取 S0、S1、T1 或离子态 D+、D-），再把各片段态波函数的反对称化乘积作为基函数，这样的基函数称为多电子基函数（many-electron basis function, MEBF）。不同 MEBF 的轨道互不正交，所以要求解的是广义本征值问题 $\mathbf{H}\mathbf{C} = \mathbf{S}\mathbf{C}\mathbf{E}$，其中 $\mathbf{H}$ 和 $\mathbf{S}$ 分别是 Hamilton 矩阵和重叠矩阵。`mebf_table` 的每一列定义一个 MEBF，即各片段分别取哪个态。

把所有片段的轨道取并集并去掉线性相关的部分，得到一组公共轨道基（CommonOrb 基）。把每个 MEBF 的波函数和双电子积分都变换到这组基上之后，积分只需要变换一次，就可以用于所有 MEBF 之间的矩阵元。这一做法来自 Kathir 2020 *J. Chem. Theory Comput.*，对应本流程的阶段 03 和 04。

NOCI.jl 有两种实现。AHPC-NOCI 是本项目发展的算法，把活性空间哈密顿量预收缩（active-space Hamiltonian precontraction, AHPC）、多项式行列式导数收缩和自旋字符串对复用结合在一起，可以直接使用 Cholesky 分解或密度拟合得到的因子化积分。G-NOCI 是 GronOR 原始 NOCI-F 方法（Straatsma 2022 *J. Chem. Theory Comput.*）的 Julia 重写，使用完整的四中心双电子积分，也是检验 AHPC-NOCI 正确性的参照实现。标准输入文件只选用 AHPC-NOCI 配合因子化积分的路线。

| 阶段 | 目录 | 内容 |
| --- | --- | --- |
| 00 | `00_system_define` | 输入文件、坐标、初始轨道和 OpenMolcas 输入模板。 |
| 01 | `01_fragment_states` | 各单体在各态的 CASSCF 计算（可选 CASPT2 能量），在输入文件之间共用。 |
| 02 | `02_fragment_placement` | 把每个片段平移、旋转到它在聚集体中的位置，轨道作同样的旋转。 |
| 03 | `03_common_orbitals` | 构造公共轨道基，把片段波函数写成公共基下的 `.vec`、`.det` 文件。 |
| 04 | `04_integrals` | 生成聚集体的因子化积分并变换到公共轨道基。 |
| 05 | `05_noci` | 生成 NOCI 输入并运行 AHPC-NOCI。 |

## 单分子 NOCI

NOCI 也可以用于单个分子的不同态之间：把这个分子当作唯一的片段，每个 MEBF 是它的一个态。[ethene_monomer.yaml](00_system_define/ethene_monomer.yaml) 定义了乙烯的 S0 和 S1 两个单重态 MEBF，使用同一套输入格式和 00–05 流程，中文注释版是 `ethene_monomer.zh.yaml`。相关的输入片段如下，它只是完整示例的一部分，需要用完整示例运行：

```yaml
geometry:
  aggregate: geometry/ethene_GS0.xyz
fragments:
  f_01: {molecule: f, geometry: GS0, frozen_orbitals: false}
system:
  charge: 0
  spin_multiplicity: 1
mebf_table:
  - [f_01, S0, S1]
```

同一个片段的各个态可以使用各自优化得到的轨道，阶段 02、03 照常进行，使所有波函数和积分处在同一个公共轨道基下。单片段 MEBF 只有一个片段，自旋耦合系数为 1。片段态以 $M_S$ 最大的分量（$M_S = S$）的行列式展开作为输入，程序把它归一化；这一构造对 G-NOCI 和 AHPC-NOCI 是一样的。`mebf_table` 每一列的片段电荷之和必须等于 `system.charge`，各片段态的多重度必须能耦合成 `system.spin_multiplicity`；对单个片段，这就排除了把电荷或自旋多重度不同的态放在同一个计算里的做法。

在初始化后的算例目录中，第一条命令只检查输入，第二条会启动计算：

```bash
noci-prepare plan 00_system_define/ethene_monomer.yaml
bash run_all.sh ethene_monomer.yaml
```

## 1. 开始之前需要准备什么

本流程从单体和聚集体的几何出发；结构优化和频率计算在它之前完成。请先完成单体的结构优化和频率计算（确认是极小值、没有虚频），并准备好聚集体的几何。

每种分子的每套几何需要一份 XYZ 坐标（单位 Angstrom）、一份与该几何、基组和 AO 中心顺序匹配的初始轨道文件（RasOrb 格式），以及每个需要计算的态的 CASSCF 设置。同一个分子的不同态可以共用一份初始轨道，也可以各用各的。活性空间由你提供的初始轨道决定，程序按给定的活性空间计算；活性空间的选取、轨道的排列以及所得的根是否是你要的态，都由你判断。程序负责的是检查输入能否解析、各处引用是否一致、计算是否正常结束、输出文件是否完整。

聚集体 XYZ 按片段分成连续的几块，块的顺序与 `mebf_table` 的行顺序一致，每块内部的原子顺序与对应单体的 XYZ 和 RasOrb 文件中的 AO 中心顺序一致。同种元素的原子同样要保持声明的顺序：程序只按原子的先后顺序建立对应。

## 2. 分子、几何、片段和态

输入文件用四个层次描述体系，后面各节会反复用到这几个词。

- **分子**：`molecules.f` 声明一种分子，例如乙烯；`molecules.g` 可以是丁二烯。分子种类以你的声明为准。
- **单体几何**：`molecules.f.geometries.GS0` 是这种分子的一套几何，有自己的 XYZ 和初始轨道。同一种分子可以有多套几何，例如 `GS0` 和 `GS1`。
- **片段**：`fragments.f_99` 是聚集体中的一个片段，用 `molecule` 指明分子种类，用 `geometry` 指明使用哪套单体几何。`f_99` 和 `f_03` 是两个乙烯片段，`g_05` 是一个丁二烯片段。
- **片段态**：某个片段上的某个态，例如 `f_99` 的 S1。`mebf_table` 的每一格是一个片段态。

分子名可以是任意非空的 ASCII 字母数字串。示例用 f、g 这样的短名，写成 `molecules.ethene` 同样可以，并且省去了另外的 `name` 字段。点群在各分子自己的 `molecules.<id>.symmetry` 下声明，而不是在 `geometry` 下设一个全局的点群；当前版本只能运行 C1，其他点群只能通过输入格式检查。态设置里的 OpenMolcas `symmetry: 1` 是态所属不可约表示的编号，与分子的点群是两回事。

片段标签必须恰好含一个下划线，两侧各是非空的 ASCII 字母数字串，区分大小写，空格、连字符和路径字符会被拒绝。示例把小写的分子代号和两位数字连在一起，如 `f_99`，但 `ethene_left2`、`9_A7` 这样的标签同样是合法的。片段属于哪种分子只看 `fragments.<label>.molecule`，标签的前半部分可以任意取；片段的先后顺序只由 `mebf_table` 的行顺序决定，与编号的大小和 YAML 里的书写顺序都无关。

同一种分子、同一套几何的多个片段共用同一个单体计算。`f/GS0/S1` 表示“分子 f 在 GS0 几何下的 S1 态”，f_99 和 f_03 都引用它时，阶段 01 只计算一次；阶段 02 再把得到的轨道分别旋转到两个片段各自的位置，得到 `f_99_S1.orb` 和 `f_03_S1.orb`。阶段 03 输出的 `.vec` 文件是片段波函数在公共轨道基下的表示，已经包含该片段的位置，所以每个片段各有一份 `.vec`。

修改了某套单体几何的内容（坐标、初始轨道等）之后，请给它换一个名字；只改内容而不换名字，会与同名的旧计算冲突。

## 3. 选择安装版本并建立算例目录

按[安装指南](../../docs/tutorials/NOCI_Installation_Walkthrough.zh.md)安装 NOCI.jl，其中包含 OpenMolcas4NOCI。RICD 的 `CHH5` 导出需要 OpenMolcas4NOCI，版本须在 `OpenMolcasCompatibility.toml` 列出的范围之内（v26.10.0 只接受 26.06.2）。CPU 路线只依赖 CPU 环境，无需 CUDA.jl、GPU、CondaPkg 或 MicroMamba.jl；安装 OpenMolcas 时用到的独立 micromamba 只在安装时使用。

请使用所选版本目录下的 `noci-prepare`，不要用安装根目录下跨版本的分发入口：

```bash
NOCI_INSTALL="$HOME/bin/NOCI.jl/v26.10.0"   # 换成实际安装的版本目录
source "$NOCI_INSTALL/bin/noci-environment.sh"
export PATH="$NOCI_INSTALL/bin:$PATH"
command -v noci-prepare
noci-prepare init "$HOME/noci_cases/ethene"
cd "$HOME/noci_cases/ethene"
```

`init` 把整个标准算例目录（输入、脚本、模板、初始轨道和文档）复制到一个新的算例目录，该目录必须尚不存在；之后的计算结果都写在这个算例目录里。算例里的脚本只调用安装目录中的 `noci-prepare`，计算代码在安装目录的 `scripts/preparation/` 下统一维护，请让那里的代码留在原处，只修改算例目录里的输入。Julia 可执行文件、Julia 项目和 OpenMolcas 启动器由安装环境通过 `JULIA_BIN`、`NOCI_JULIA_PROJECT` 和 `NOCI_OPENMOLCAS4NOCI` 指定，算例里的脚本因此与这些路径无关。

## 4. 阶段 00：输入文件

先打开 `00_system_define/ethene_dimer.yaml`，它的每个主要区块都有注释。所有相对路径都相对于这个 YAML 所在的目录解析，与执行命令时所在的工作目录无关。每个 YAML 是一份完整的定义，不继承别的 YAML 的内容。

| 区块 | 填写内容 |
| --- | --- |
| `schema_version`、`project`、`method` | 输入格式版本（本流程为 4）、输出标识、方法（固定为 `ahpc_noci`）。 |
| `geometry` | 聚集体 XYZ，只用来确定各片段的目标位置和取向。 |
| `cas` | CASSCF 计算的后端、AO 基组，以及 OpenMolcas 单体计算使用的 RICD 或 CD 设置。 |
| `caspt2` | 是否计算单态 CASPT2，以及 IPEA 位移、虚位移和最大迭代数。 |
| `templates` | OpenMolcas 输入模板的路径；省略时先用算例里的同名文件，再用安装目录里的默认模板。 |
| `molecules` | 分子种类、各自的点群、单体几何（XYZ 和初始轨道）以及各态的 CASSCF 设置。 |
| `fragments` | 每个片段使用哪种分子、哪套单体几何，以及是否冻核。 |
| `system` | 聚集体的总电荷和总自旋多重度。 |
| `mebf_table` | 每行一个片段、每列一个 MEBF 的态表。 |
| `common_orbitals` | 公共轨道基的线性相关阈值。 |
| `integrals` | 聚集体积分的后端、方法（RICD 或 CD）和阈值。 |
| `screening` | NOCI 中行列式对的筛选阈值。 |
| `runtime` | Julia 线程数、BLAS 线程数、分块工作区大小和 Julia 垃圾回收的堆大小提示。 |
| `output` | 是否写检查点。 |

### 单体 CASSCF 设置和根的选择

单体计算的积分近似（`cas.integral_method` 和 `cas.generation_threshold`）与阶段 04 的聚集体积分是分开声明的。例如 `ethene_dimer_cd.yaml` 的单体设置与 RICD 示例完全相同，只把聚集体积分换成 CD，所以阶段 01 的单体计算可以自动复用，而公共轨道基和积分各算各的。如果改了单体计算的积分方法或阈值，单体计算的定义就变了，原先的结果就属于另一个计算，需要重新算。

OpenMolcas 的 `nactel` 是活性电子数，`inactive` 是双占据的非活性轨道数，`ras2` 是活性轨道数，`multiplicity` 是该片段态的自旋多重度。`ciroot` 和 `rlxroot` 指定要计算的根：`ciroot: "1 2; 2"` 表示只对第 2 个根做态特定的 CASSCF（第一个数是轨道优化中参与平均能量的根的个数，这里是 1；第二个数是 Davidson 迭代中 CI 小矩阵的维数，必须不小于所求根的序号；分号后的数是所要优化的根的序号），`rlxroot: 2` 指明导出的是第 2 个根的轨道和 CI 系数，即 `RasOrb.2` 和 `VecDet.2`。后处理读取能量时也按这个根号，不根据文件名推测。这些设置需要你自己确定，程序按你给定的活性空间计算。

### 初始轨道

初始轨道可以给一个默认值，也可以按态覆盖：

```yaml
initial_orbitals:
  default: orbitals/ethene_ccpvdz_seed.RasOrb
  S1: orbitals/ethene_s1special.RasOrb
```

这样 S1 使用单独的文件，其余的态使用 `default`；也可以不写 `default`，把每个态逐一列出。示例中的 `ethene_s1special.RasOrb` 只作说明，需要你自己提供，标准算例引用的都是已有的文件。态名拼错会报错。默认值展开之后，每个态实际使用的初始轨道文件参与判断两次单体计算是否相同，所以简写和逐态完整写法在计算的定义上是等价的。

### 冻核

`fragments.f_99.frozen_orbitals` 是布尔值，缺省为 `false`，表示不冻核；设为 `true` 时，程序自动冻结该片段的芯轨道，这一项只接受布尔值。芯轨道数由单体 XYZ 中各个原子的双占据芯轨道数相加得到（Li 到 Ne 每个原子 1 个，Na 到 Zn 每个原子 5 个，依此类推）：乙烯 C2H4 有 2 个芯轨道，丁二烯 C4H6 有 4 个。只有芯轨道属于冻核的对象，其余 inactive 轨道保持原样。

你需要把芯轨道放在 inactive 块的最前面。程序把 `true` 展开为冻结最前面的 $N$ 个轨道（$N$ 为芯轨道数），各态 inactive 轨道数是否一致、轨道的化学性质和活性空间的排列，都按你给定的来。自动计数只针对全电子计算，ECP 和自定义的冻核选择不在当前版本的约定之内。`--structure-only` 检查跳过 XYZ，也就跳过计数；正式检查和运行之前会读取 XYZ 得到芯轨道数。阶段 03 输出冻核轨道数和因线性相关而移除的轨道数，阶段 04 自动读取，你无需再填数字。

### 公共轨道基的线性相关阈值

`common_orbitals.threshold`（缺省 `1.0e-5`，示例中显式写出）是构造公共轨道基时的线性相关阈值：对各片段轨道的并集做正交化时，重叠矩阵本征值的绝对值小于或等于该值的组合被丢弃。它与各种积分近似的阈值相互独立。

### CASPT2

CASPT2 默认开启：省略整个 `caspt2` 区块或其中的 `enabled`，都按 `true` 处理，示例 YAML 中也显式开启。

```yaml
caspt2:
  enabled: true
  ipea_shift: 0.0
  imaginary_shift: 0.2
  max_iterations: 80
```

两个位移的单位是 Hartree。示例数值只用来说明输入，请根据体系自己选择。

阶段 01 在同一个单体计算中先导出 CASSCF 的 RasOrb 和 VecDet 文件，再对选定的根做单态 CASPT2（`Multistate = 1 <rlxroot>`，见 [OpenMolcas CASPT2 手册](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/caspt2.html)）。进入 NOCI 的始终是 CASSCF 波函数，CASPT2 只提供能量：完成记录和阶段 03 的 `.det` 文件分别记录该根的 CASSCF 能量和 CASPT2 能量。阶段 05 先给出未修正的 NOCI 矩阵和能量，再把每个 MEBF 中各片段的 CASPT2 相关能（CASPT2 能量减去 CASSCF 能量）之和作为该 MEBF 的能量修正，加到 Löwdin 正交化基下 Hamilton 矩阵的对角元上，变换回来重新求解，得到 CASPT2 修正后的结果。

关闭 CASPT2 时两种能量相同，修正量为零。启用或修改 CASPT2 参数会改变单体计算的定义，没有做 CASPT2 的旧结果就属于另一个计算。要跳过 CASPT2 时请显式写 `caspt2.enabled: false`。

### 输入模板

实际使用的 OpenMolcas 输入模板在 [00_system_define/templates](00_system_define/templates/README.zh.md) 下，可以在你自己的算例中修改。模板的选择顺序是：YAML 的 `templates` 中明确给出的路径优先；没有指定时，先找 00 目录下的同名模板，仍没有才使用安装目录 `scripts/preparation/templates` 下的默认模板。明确给出的路径必须存在，否则报错，而不使用默认模板。占位符 `{{UPPER_CASE_KEY}}` 只做文本替换，OpenMolcas 自己的 `$Project` 和 `$CurrDir` 保持原样。模板的内容参与判断单体计算是否相同，修改模板之后，旧的计算结果就算作另一个计算。

### MEBF 表和总自旋

二聚体示例有 6 个 MEBF，按列依次是 S0S0、S1S0、S0S1、D+D-、D-D+ 和 T1T1：

```yaml
mebf_table:
  - [f_99, S0, S1, S0, D+, D-, T1]
  - [f_03, S0, S0, S1, D-, D+, T1]
```

S0S0 是两个片段都在基态；S1S0 和 S0S1 是一个片段发生局域激发的单重态；D+D- 和 D-D+ 是片段之间的电荷转移态；T1T1 是两个三重态片段，可以耦合成总单重态、三重态或五重态，本例取总单重态。总自旋在 `system.spin_multiplicity` 中声明，片段取 T1 并不意味着整个体系是三重态。自旋耦合由程序完成：每个片段态用 $M_S = S$ 分量的行列式展开表示，程序用自旋降算符生成其余的 $M_S$ 分量，再按 Clebsch–Gordan 系数组合成总自旋确定的 MEBF。示例中的各列都能以这种方式耦合成总单重态。

三聚体示例的三个片段都使用乙烯的 GS0 几何，它的 6 个 MEBF 如下，其中有两个含两个 T1 片段（第三个片段分别为 S0 和 T1）：

```yaml
mebf_table:
  - [f_99, S0, S1, D+, D-, T1, T1]
  - [f_03, S0, S0, D-, D+, T1, S0]
  - [f_12, S0, S0, S0, S0, S0, T1]
```

### 两种积分近似

阶段 04 有两种得到因子化双电子积分的方式可供选择，它们的阈值含义各不相同。

- **RICD**：OpenMolcas 用 aCD/acCD 方法在线生成原子辅助基，把双电子积分表示为辅助基上的 Cholesky 向量。`generation_threshold` 是生成原子辅助基的阈值，与 CD 的分解阈值是两回事。
- **CD**：对双电子积分做 Cholesky 分解，`generation_threshold` 是分解阈值。

AHPC-NOCI 使用辅助函数正交归一（度量为单位矩阵）的积分因子，RICD 和 CD 的因子本身就是这一形式；积分的来源和阈值随因子文件一起记录。后端及其阶段接口见 [BACKEND_CONTRACT.zh.md](BACKEND_CONTRACT.zh.md)。

## 5. 检查和规划

在算例根目录执行：

```bash
bash 00_system_define/run.sh ethene_dimer.yaml
noci-prepare plan 00_system_define/ethene_trimer.yaml
noci-prepare plan 00_system_define/ethene2_butadiene.yaml
```

这些命令只做检查。检查的内容包括：允许的字段、标签和引用，XYZ 的分块和原子顺序，所需的初始轨道文件是否存在，电荷和自旋的组合，参数的类型和取值范围，以及后端程序的版本和功能；活性轨道的化学性质和能量计算都在检查的范围之外。

`plan` 还会列出需要计算的片段态。乙烯二聚体有 5 个单体计算（S0、S1、T1、D+、D- 各一个），态表的 12 格对应 10 个不同的片段态；三聚体有 5 个单体计算，18 格对应 11 个不同的片段态；乙烯加丁二烯的示例有 7 个单体计算。只计算态表中出现的态。

`check` 和 `plan` 还接受 `--structure-only`，它只检查 YAML 的字段和取值，不读 XYZ 文件和初始轨道文件，也不检查后端程序，适合在几何和轨道文件尚未就位时先检查输入文件。

## 6. 每个阶段的四种模式

阶段 01–05 都通过 `noci-prepare stage` 驱动（算例里的 `run.sh` 和 `run_all.sh` 是它的包装），每个阶段有四种模式：

| 模式 | 做什么 | 是否有数值计算 |
| --- | --- | --- |
| `prepare` | 检查上一阶段的输出，生成任务目录和输入文件，写出可以提交的任务清单 `tasks_to_submit.txt`。 | 不启动量化计算；阶段 02 会做小规模的几何对齐。 |
| `compute` | 运行本阶段的外部量化计算或最终的 NOCI 计算。 | 有。 |
| `finalize` | 检查计算是否正常结束，整理输出，写出本阶段的结果文件。 | 有：轨道旋转、公共轨道基构造和积分变换都在这一步进行，CASSCF 和 SEWARD 计算保持完成时的状态。 |
| `all` | 依次执行以上三步。 | 有。 |

`finalize` 要做实质性的数值计算，可能相当耗时。使用队列系统时，可以先 `prepare`，把 `tasks_to_submit.txt` 中的 OpenMolcas 输入提交到队列，算完之后再 `finalize`。集群、账号、调度器和 SSH 设置留给你的运行环境，提交方式也由它决定。阶段 05 是 Julia 程序，需要调度的是它的 `compute` 命令。后面阶段的 `prepare` 需要上一阶段完整的结果，所以要从空目录按顺序逐阶段推进。

下面的命令会启动乙烯二聚体的完整计算，只想阅读时不要执行：

```bash
bash run_all.sh ethene_dimer.yaml
```

分阶段执行与它等价：

```bash
bash 01_fragment_states/run.sh ethene_dimer.yaml all
bash 02_fragment_placement/run.sh ethene_dimer.yaml all
bash 03_common_orbitals/run.sh ethene_dimer.yaml all
bash 04_integrals/run.sh ethene_dimer.yaml all
bash 05_noci/run.sh ethene_dimer.yaml all
```

需要手工提交 CASSCF 计算时，第一阶段改为：

```bash
bash 01_fragment_states/run.sh ethene_dimer.yaml prepare
# 把 tasks_to_submit.txt 列出的任务提交到计算环境；在当前机器上直接运行则用下面这条命令。
bash 01_fragment_states/run.sh ethene_dimer.yaml compute
bash 01_fragment_states/run.sh ethene_dimer.yaml finalize
```

`runtime` 中的 Julia 线程数和 BLAS 线程数在启动 NOCI 计算时分别生效。`scratch_mb` 是分块收缩的工作区大小，`heap_size_hint_mb` 是给 Julia 垃圾回收的堆大小提示，两者都只涉及工作区和垃圾回收，而不是总内存的上限。

## 7. 各阶段做什么

### 01：单体 CASSCF 计算

每个单体计算只做一次。任务目录是 `01_fragment_states/f/GS0/S1/` 这样的路径，其中有输入、输出、CASSCF 得到的 RasOrb 和 VecDet 文件、任务定义和完成记录。`01_fragment_states/bindings/<project>/f_99_S1.RasOrb` 是供该算例中各个片段态引用的副本，计算本身仍然只做一次。

程序通过比较两次单体计算的输入来判断它们是否相同，比较的内容是：分子、几何和态，分子点群，解析后的坐标和原子顺序，CASSCF 设置和启用的 CASPT2 参数，实际使用的输入模板的路径、大小、修改时间和全文，初始轨道文件的路径、字节数和修改时间，以及 OpenMolcas 程序的版本信息。输出则检查文件是否存在、大小、修改时间和正常结束标志。“大小和修改时间都没变、内容却被替换”的情况在这种比较下看不出来；更换了计算输入时，请使用新的几何名称，或者删除受影响的单体计算及其后续结果。

### 02：把单体结果放到片段位置

对每个片段，程序按你声明的原子对应关系，用 Kabsch 算法求出使 RMSD 最小的旋转和平移，把单体坐标叠合到它在聚集体中的位置，写出 `matrix_f_99.txt`、`placed_f_99.xyz`，以及由各片段拼成的 `aggregate.xyz`。原子对应关系按声明的顺序使用；是否匹配同种元素的原子、几何是否合理，都需要你根据 RMSD 自行判断。

片段的内部几何始终是单体计算时的几何，聚集体 XYZ 只决定片段的位置和取向。也就是说，片段轨道取自单体计算，随片段整体旋转和平移，不随片段内部的形变而改变。随后程序对每个位置做一次 C1 对称性下的单电子积分计算，得到 RunFile 和 OneInt 文件，再用同一个旋转矩阵旋转该片段各态的轨道。阶段 03、04 和最后的几何信息都使用这里生成的 `aggregate.xyz`，保证旋转后的轨道和积分对应同一份几何。

### 03：公共轨道基

CommonOrb 把当前输入文件需要的各片段态的轨道取并集，构造公共轨道基（文件 `COMMONORB`），并把每个片段波函数写成公共基下的 `f_99_S1.vec`（轨道系数）和 `f_99_S1.det`（CI 系数和能量）。内部文件映射中带有 CommonOrb 工具要求的 project 前缀，最终的文件名和 NOCI 输入中不带这个前缀。

`.det` 中的能量取你指定的根，冻核设置来自阶段 00 的布尔选项和自动计数，因线性相关而移除的轨道数必须从 CommonOrb 的输出中读到，读不到时报错，不默认取零。

### 04：积分

RICD 模板在 `&GATEWAY` 段写 `RICD` 和 `CDThreshold`，在 `&SEWARD` 段只写 `CHH5`；CD 模板的 `&GATEWAY` 段省略 `RICD`，在 `&SEWARD` 段写 `Cholesky`、`ThrCholesky` 和 `CHH5`。所有输入都是 C1，不含 `&EXPBAS`。`CHH5` 是 OpenMolcas4NOCI 提供的 SEWARD 关键字，把 AO 基下的双电子积分因子连同单电子算符导出为一个可移植的 HDF5 目录；它要求 C1 对称性，并且 `&GATEWAY` 段的 `RICD` 与 `&SEWARD` 段的 `Cholesky` 二者只能出现一个，同时出现会被拒绝。

随后程序读取导出的 Cholesky 向量，用阶段 03 得到的 `COMMONORB` 以及冻核轨道数和移除轨道数，把它们变换到公共轨道基，写出三个文件：`integrals.one`（公共轨道基下的单电子积分）、`integrals.sys`（核排斥能等体系信息）和 `factors.jld2`（双电子积分因子，行为对称的轨道对 $p \le q$，列为 Cholesky 向量）。冻核时，单电子积分换成包含芯电子贡献的有效单电子算符，并配有相应的能量常数。这一流程跳过完整的四中心双电子积分（`.two` 文件），因子始终保持因子化形式。

### 05：AHPC-NOCI

程序自动生成 `05_noci/<project>/<project>.yaml`，其中固定 `algorithm.name: ahpc-noci`、`integrals.backend: factorized`，并引用短名的波函数文件和阶段 04 的积分因子。请不要直接编辑这个文件；要修改计算设置，回到阶段 00 修改，并使用新的 `project`。

NOCI 计算写出进度文件 `.sec`、输出 `.out`、最终结果 `.json`、重叠矩阵和 Hamilton 矩阵的快照，以及可选的检查点。`finalize` 要求看到完成标志和最终的 `.json` 文件。只有计算正常结束之后，才能对矩阵元、能量和数值一致性下结论。

## 8. 多个输入文件共用阶段 01

`project` 只是阶段 02–05 输出目录的名字，复用只看计算的定义，`project` 也只对应它自己的 YAML。同一个算例目录下可以有多个输入文件，每个都是完整的定义；它们之间只有阶段 01 的单体计算是共用的，共用的依据是分子、几何、态以及相应的 CASSCF 设置和初始轨道是否相同。当前输入文件扫描自己需要的单体计算，已经算过的直接复用，缺少的才生成输入并计算，输入里因此无需出现别的 `project` 的名字。

例如乙烯二聚体和三聚体都需要 `f/GS0/S0`、`f/GS0/S1`、`f/GS0/D+`、`f/GS0/D-`、`f/GS0/T1` 这 5 个单体计算，各算一次即可，先运行哪个输入文件都可以。阶段 02 的片段放置、阶段 03 的公共轨道基、阶段 04 的积分和阶段 05 的 NOCI 则对每个输入文件各做各的。

`ethene_dimer_subset.yaml` 只含 3 个中性的 MEBF，是一个独立的计算，需要 S0 和 S1 两个单体态。如果阶段 01 已经算过它们，就直接复用，否则由它自己算；它也可以在空的算例目录里第一个运行。它的公共轨道基由它自己的态集合决定，积分也在这个公共轨道基上生成，别的计算的公共轨道基与它无关。`ethene_dimer_cd.yaml` 同样独立，只是把聚集体积分换成 CD；单体 CASSCF 的定义与 RICD 示例相同时，自动复用阶段 01 的结果。

修改同一个 `project` 的计算输入之后，程序拒绝再用它旧的阶段结果，换一个新的 `project` 就可以隔离输出。但是共用的单体计算（例如 `f/GS0/S1`）改了坐标、初始轨道或 CASSCF 设置，就属于共用计算的冲突，换 `project` 不能绕过；这时请新建一个算例目录，或者删除受影响的单体计算及其后续结果。

## 9. 中断续算和常见问题

阶段 01 中已经完成的单体计算会跳过；当前 `project` 自己的公共轨道基和积分结果可以用于续算；NOCI 矩阵组装尚未完成时，用检查点文件续算。已经完成的 NOCI 结果保持原样：修改态表或筛选阈值之后，请使用新的输出标识。每个阶段用一个独占创建的目录作为锁；看到 `.lock` 时，先确认原进程是否还在运行，只有确认是已经退出的任务留下的锁，才能手工删除。

| 现象 | 检查什么 |
| --- | --- |
| 找不到 `noci-prepare` | 是否加载了所选版本的环境，并把它的 `bin` 放在 PATH 的前面。 |
| 找不到初始轨道 | 路径相对于 YAML 所在的 00 目录解析；该态是否确实有初始轨道文件。 |
| XYZ 分块不一致 | `mebf_table` 的行顺序、各片段的原子数和原子顺序是否与轨道的 AO 中心对应。 |
| 同名单体计算冲突 | 是否改了坐标、基组、CASSCF 设置或初始轨道，却仍引用同一个分子、几何和态。 |
| 后面的阶段缺少输入 | 上一阶段是否完成了 `finalize`；不要用空文件占位。 |
| CommonOrb 没有报告移除的轨道数 | 查看 CommonOrb 的输出，不要自己填 0。 |
| RICD 的 `CHH5` 导出失败 | OpenMolcas4NOCI 的版本是否兼容；是否在启用 RICD 的同时又在 SEWARD 中写了 Cholesky 选项。 |

## 10. 运行前的自检清单

启动计算之前，可以用 `check` 和 `plan` 逐项核对下面几点。

- 单体 XYZ 的原子顺序与初始轨道文件的 AO 中心顺序一致，聚集体 XYZ 的分块与 `mebf_table` 的行顺序一致。
- 各态的 `ciroot`、`rlxroot` 和初始轨道对应你想计算的态，芯轨道位于 inactive 块的最前面。
- `mebf_table` 的每一列都是需要的 MEBF，`system.spin_multiplicity` 与之相符。
- RICD、CD 和公共轨道基的几个阈值分别设置。
- 模板与当前的积分方法一致，`caspt2` 的开关和位移符合你的预期。

`check` 和 `plan` 是只读的。`run_all.sh`、`compute` 以及带数值后处理的 `finalize` 会启动计算或写出结果，请只在算例目录的副本中运行，让标准算例的源目录保持干净。

## 参考文献

1. R. K. Kathir, C. de Graaf, R. Broer, and R. W. A. Havenith, "Reduced Common Molecular Orbital Basis for Nonorthogonal Configuration Interaction," *J. Chem. Theory Comput.* **16**, 2941–2951 (2020). [DOI: 10.1021/acs.jctc.9b01144](https://doi.org/10.1021/acs.jctc.9b01144)
2. T. P. Straatsma, R. Broer, A. Sánchez-Mansilla, C. Sousa, and C. de Graaf, "GronOR: Scalable and Accelerated Nonorthogonal Configuration Interaction for Molecular Fragment Wave Functions," *J. Chem. Theory Comput.* **18**, 3549–3565 (2022). [DOI: 10.1021/acs.jctc.2c00266](https://doi.org/10.1021/acs.jctc.2c00266)
