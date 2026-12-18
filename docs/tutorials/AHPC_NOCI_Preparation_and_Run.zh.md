# AHPC-NOCI 的准备与运行

[English](AHPC_NOCI_Preparation_and_Run.md)

本指南给出从安装到运行的简要步骤。完整的输入说明和各阶段的解释见[标准算例教程](../../examples/ahpc_noci_standard/TUTORIAL.zh.md)。

本指南使用标准算例的输入文件（`schema_version: 4`）：全程 C1 对称性，用 OpenMolcas 做单体 CASSCF 计算并对选定的根计算 CASPT2，用 RI 或 CD 生成因子化积分。请先按[安装指南](NOCI_Installation_Walkthrough.zh.md)安装。默认安装的是 CPU 环境，加 `--withgpu` 可以另外安装 GPU 环境；要让阶段 05 使用 GPU，在阶段 00 的输入文件中设置 `runtime.use_gpu: true`。

## 复制算例

```bash
NOCI_INSTALL="$HOME/bin/NOCI.jl/v26.10.0"
source "$NOCI_INSTALL/bin/noci-environment.sh"
noci-prepare init "$HOME/noci_cases/ethene"
cd "$HOME/noci_cases/ethene"
noci-prepare check 00_system_define/ethene_dimer.yaml
noci-prepare plan 00_system_define/ethene_dimer.yaml
```

`init` 把标准算例复制到你的算例目录。运行检查之前，请先修改其中的 YAML、XYZ、初始轨道和模板。单体的几何、基组、AO 顺序和所选的根需要你自己核对，活性空间的选取和判断都由你完成。`check` 和 `plan` 会检查输入和后端程序的版本，但不启动计算。没有安装后端或缺少文件时，可以加 `--structure-only` 只检查输入格式。

## 运行各阶段

下面的命令会启动计算：

```bash
bash run_all.sh ethene_dimer.yaml
```

在队列系统上运行时，每个阶段先用 `prepare`，把 `tasks_to_submit.txt` 中列出的任务提交出去，算完之后再对结果执行 `finalize`。在本机直接计算时用 `compute`，一次完成当前阶段用 `all`。阶段 05 是 Julia 程序；`finalize` 中的轨道旋转、公共轨道基构造和积分变换也是数值计算。

| 阶段 | 需要得到的文件 |
| --- | --- |
| 01 `states` | 单体 CASSCF 计算的 RasOrb 和 VecDet 文件，所选根的能量，完成记录和后端版本。 |
| 02 `placement` | 经同一个变换得到的片段 XYZ 和旋转后的轨道。 |
| 03 `commonorb` | `COMMONORB` 文件，短名的 `.vec`、`.det` 文件，冻核轨道数和移除轨道数。 |
| 04 `integrals` | 公共轨道基下的 `integrals.one`、`integrals.sys`、`factors.jld2`。 |
| 05 `run` | 自动生成的 AHPC-NOCI 输入（`factorized` 积分）、进度文件、`.out`、最终的 `.json`、矩阵快照和可选的检查点。 |

各个输入文件之间只有阶段 01 的单体计算是共用的；聚集体在每个 `project` 中有自己的公共轨道基、积分和结果。RICD 的阈值是原子辅助基的生成阈值，CD 的阈值是分解阈值，两者含义不同。CASPT2 默认开启，可以显式关闭；关闭时片段的 CASPT2 相关能修正为零，CASSCF 波函数不变。完整的四中心双电子积分文件（`.two`）不在本流程之内。

## 续算和修改

复用已有结果的前提是计算的定义、初始轨道、模板和后端版本都相同，并且结果文件完整有效。修改了聚集体方面的输入时，换一个新的 `project`；修改了共用的单体计算时，换一个几何名称或新建算例目录，只换 `project` 不能避开冲突。NOCI 矩阵组装未完成时，用检查点文件续算；已经完成的最终 `.json` 保持原样。删除陈旧的 `.lock` 之前，先确认它所属的进程已经退出。队列、账号和节点上的临时目录属于运行环境的配置，留在标准算例之外。

冻核的处理、根的选择、MEBF 和自旋的定义以及常见问题，见[标准算例教程](../../examples/ahpc_noci_standard/TUTORIAL.zh.md)。
