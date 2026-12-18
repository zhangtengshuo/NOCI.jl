# OpenMolcas 输入模板

[English](README.md)

`cas.in`、`caspt2.in`、`fragment_reference.in`、`aggregate_reference.in`、`integrals_ricd.in` 和 `integrals_cd.in` 是实际用来生成 OpenMolcas 输入的模板，可以在算例中修改。C1 下的单电子积分计算使用 `group = nosym`，所有默认模板都不含 `&EXPBAS`。

| 占位符 | 替换为 |
| --- | --- |
| `XYZ`、`BASIS`、`POINT_GROUP` | 当前任务的坐标文件路径、`cas.basis` 和该分子的点群；C1 渲染为 `nosym`。 |
| `GATEWAY_INTEGRAL_OPTIONS`、`SEWARD_INTEGRAL_OPTIONS` | 单体 CASSCF 计算的积分近似：用 RICD 时在 `&GATEWAY` 段写 `RICD` 和 `CDThreshold`，用 CD 时在 `&SEWARD` 段写 `Cholesky` 和 `ThrCholesky`，两者只出现其一。 |
| `GENERATION_THRESHOLD` | 阶段 04 的阈值：RICD 时是原子辅助基的生成阈值，CD 时是分解阈值。 |
| `CHARGE`、`NACTEL`、`INACTIVE`、`RAS2`、`STATE_SYMMETRY`、`MULTIPLICITY`、`CIROOT`、`RLXROOT` | 用户定义的单体态的 CASSCF 设置。 |
| `INITIAL_ORBITALS`、`STATE`、`MOLECULE`、`CARRIER_GEOMETRY` | CASSCF 计算使用的初始轨道、态名、分子种类和单体几何的名称，与片段的位置无关。 |
| `FRAGMENT` | 阶段 02 的 C1 单电子积分计算对应的片段名；共用的单体 CASSCF 计算省略片段标识。 |
| `CASPT2_BLOCK` | 渲染后的 `caspt2.in`；关闭 CASPT2 时为空。 |
| `IPEA_SHIFT`、`IMAGINARY_SHIFT`、`MAX_ITERATIONS` | 阶段 00 中的 CASPT2 参数，位移的单位是 Hartree。 |

默认的 CASPT2 输入是 `Multistate = 1 {{RLXROOT}}`，即只对选定的那个 CASSCF 根做单态 CASPT2，见 [OpenMolcas CASPT2 手册](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/caspt2.html)。RasOrb 和 VecDet 文件在 CASPT2 之前导出，之后的 NOCI 使用 CASSCF 波函数和分别记录的 CASSCF、CASPT2 能量，不用 CASPT2 的 PT2ORB 文件代替初始轨道。RASSCF 的收敛设置等原生选项可以直接在模板中修改；修改模板会改变共用的单体计算的定义。
