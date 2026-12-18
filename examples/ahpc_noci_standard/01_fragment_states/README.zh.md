# 阶段 01：单体 CASSCF 计算

[English](README.md)

本阶段计算各个片段态所依赖的单体 CASSCF 波函数。运行前，程序检查阶段 00 的定义和初始轨道文件，按分子、几何和态生成单体计算任务，并用你选定的模板渲染 OpenMolcas 的 CASSCF 输入（以及可选的 CASPT2 输入）。运行时，每个单体计算只做一次：同一种分子、同一套几何的多个片段共用同一个计算，共用它的 RasOrb 和 VecDet 文件；启用 CASPT2 时，在导出 CASSCF 波函数之后，对同一个根计算 CASPT2 能量。运行后，程序确认计算正常结束、所选根的能量和输出文件都在，写出完成记录，并在 `bindings/<project>/` 下为各个片段态建立引用副本。

任务目录是 `f/GS0/S1/` 这样的路径。f_99 和 f_03 都引用这个任务，不同的输入文件之间也可以共用。改了坐标、初始轨道、CASSCF 设置或基组之后，同名的任务会报冲突，不会沿用旧结果。

```bash
bash run.sh ethene_dimer.yaml prepare
bash run.sh ethene_dimer.yaml compute
bash run.sh ethene_dimer.yaml finalize
```

`prepare` 不启动计算，`compute` 启动 OpenMolcas 计算，`finalize` 整理结果。阶段 01 是各个输入文件之间唯一共用的计算阶段，与 `project` 的名字和运行先后都无关，任何一个 YAML 都可以最先运行。
