# 阶段 05：AHPC-NOCI

[English](README.md)

本阶段运行 NOCI 计算。运行前，程序确认阶段 03 和 04 的输出，生成 `<project>.yaml` 并检查它能否解析，其中固定使用 `ahpc-noci` 和 `integrals.backend: factorized`。运行时，用 YAML 中给定的 Julia 线程数、BLAS 线程数和工作区设置调用 NOCI，默认使用 CPU；要用 GPU，先以 `--withgpu` 安装，再在阶段 00 设置 `runtime.use_gpu: true`。运行后，程序确认最终的 `.json` 和进度文件中的完成标志，保留 `.out`、矩阵快照和可选的检查点。

进入 NOCI 的片段态只使用 `f_99_S1` 这样的短名，每个 MEBF 用它所在一列的态名标识，体系用 `project` 名称标识，输出文件也以它为前缀。在阶段 00 修改态表或筛选设置之后，已经完成的结果不能直接沿用，请使用新的 `project`，或者删除受影响的阶段结果。

```bash
bash run.sh ethene_dimer.yaml prepare
bash run.sh ethene_dimer.yaml compute
bash run.sh ethene_dimer.yaml finalize
```
