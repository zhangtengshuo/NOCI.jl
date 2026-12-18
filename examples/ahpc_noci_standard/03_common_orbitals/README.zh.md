# 阶段 03：公共轨道基

[English](README.md)

本阶段为当前 `project` 构造公共轨道基，并把各片段的波函数写成公共基下的文件。运行前，程序确认当前 `project` 在阶段 02 的输出，生成 CommonOrb 的控制文件和文件映射，并根据 `frozen_orbitals` 的 true 或 false 自动确定冻核轨道数。运行时，对聚集体做一次 C1 对称性下的单电子积分计算。运行后，程序调用安装目录中的 CommonOrb，按当前 `project` 需要的各片段态轨道构造公共轨道基，写出 `COMMONORB`、`f_99_S1.vec` 和 `f_99_S1.det` 等短名文件，以及冻核轨道数和移除轨道数的摘要。

所有输出都在当前 `project` 的 `<project>/` 目录下，与其他 `project` 的公共轨道基无关，文件也只用它自己的。公共轨道基由当前 `project` 的态集合决定：只含部分 MEBF 的计算照常构造自己的公共轨道基，不会为了复用别的计算而保留它的轨道。同一个 `project` 中断后可以继续使用自己的完整结果。

```bash
bash run.sh ethene_dimer.yaml all
```

改变一个 `project` 的态集合之后，它的公共轨道基和积分都需要重新生成，即使阶段 01 的单体计算仍然可以复用。
