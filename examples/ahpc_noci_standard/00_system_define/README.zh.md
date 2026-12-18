# 阶段 00：体系定义

[English](README.md)

本目录下的每个 YAML 是一份完整的体系定义。请先填写分子种类及各自的点群、单体几何、初始轨道、CASSCF 设置、片段和 MEBF 表，再填写积分和运行设置。

| 文件 | 内容 |
| --- | --- |
| `ethene_monomer.yaml` | 一个乙烯分子，S0 和 S1 两个单重态 MEBF，态表只有一行。 |
| `ethene_dimer.yaml` | 乙烯二聚体，两个片段都在 GS0 几何，6 个 MEBF：S0S0、S1S0、S0S1、D+D-、D-D+、T1T1。 |
| `ethene_trimer.yaml` | 乙烯三聚体，三个片段都在 GS0 几何，6 个 MEBF，其中两个含一对 T1 片段。 |
| `ethene2_butadiene.yaml` | 两个乙烯片段（f_99、f_03）和一个丁二烯片段（g_05），演示含两种分子的体系。 |
| `ethene_dimer_subset.yaml` | 只含 3 个中性 MEBF 的独立计算；阶段 01 可以复用相同的单体计算，阶段 03、04 各自生成。 |
| `ethene_dimer_cd.yaml` | 使用 CD 的独立计算；单体 CASSCF 的定义不变，阶段 01 可以复用，之后各阶段各自生成。 |

所有相对路径都相对于该 YAML 所在的目录解析，多个 YAML 可以共用这里的 XYZ 和初始轨道。不同的计算要使用不同的 `project`，各个 `project` 彼此独立。

```bash
bash run.sh ethene_dimer.yaml
```

`run.sh` 只检查输入，计算留给后面的阶段。单体的结构优化和频率计算在阶段 00–05 之前完成，请事先准备好。

`caspt2` 默认开启，OpenMolcas 对选定的根计算单态 CASPT2，设置 `enabled: false` 可以关闭。[templates/](templates/README.zh.md) 下是可以修改的输入模板：算例里的模板优先，缺少本地的同名文件时才使用安装目录中的默认模板。

各个 `.zh.yaml` 文件与对应的 `.yaml` 文件内容相同，只是注释为中文；`.yaml` 文件的注释为英文。计算时任选其一。
