# 阶段 04：积分

[English](README.md)

本阶段生成聚集体的因子化双电子积分，并把它们变换到公共轨道基。运行前，程序读取阶段 03 的 `COMMONORB` 和冻核轨道数、移除轨道数，生成 C1 对称性的 SEWARD 输入。运行时，RICD 路线在 `&GATEWAY` 段写 `RICD` 和 `CDThreshold`，在 `&SEWARD` 段只写 `CHH5`；CD 路线在 `&SEWARD` 段写 `Cholesky` 和 `ThrCholesky`，两种写法分开使用。运行后，程序通过 NOCI 的 HDF5 导入接口读取 Cholesky 向量，把它们变换到公共轨道基，写出 `integrals.one`、`integrals.sys` 和 `factors.jld2`。

输入中不含 `&EXPBAS`，也不生成完整的四中心双电子积分（`.two` 文件）。`factors.jld2` 是第 2 版格式的因子文件，行为对称的轨道对，列为 Cholesky 向量。RICD 的 `CHH5` 导出需要 `OpenMolcasCompatibility.toml` 中列出的 OpenMolcas4NOCI 版本（v26.10.0 为 26.06.2）；积分的来源和阈值记录在因子文件中。

```bash
bash run.sh ethene_dimer.yaml all
```

每个 `project` 在自己的公共轨道基上独立生成积分，不复制其他 `project` 的因子。
