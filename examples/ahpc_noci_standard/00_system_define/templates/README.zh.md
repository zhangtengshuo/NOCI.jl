# 输入模板

[English](README.md)

这里的文件是算例自己的 OpenMolcas 输入模板，可以直接编辑。`prepare` 用选中的模板生成输入，模板本身保持原样。安装目录的 `scripts/preparation/templates/` 下有默认模板，这里保存的是标准算例的可编辑副本。

模板的选择顺序是：YAML 的 `templates.<role>` 中明确给出的路径；然后是 00 目录下的 `templates/<backend>/<默认文件名>`；最后是安装目录中的同名默认模板。明确给出的路径必须存在，否则直接报错，而不换用默认模板。相对路径相对于 YAML 所在的 00 目录解析。

```yaml
templates:
  cas: templates/openmolcas/cas.in
  caspt2: templates/openmolcas/caspt2.in
  fragment_reference: templates/openmolcas/fragment_reference.in
  aggregate_reference: templates/openmolcas/aggregate_reference.in
  integrals: templates/openmolcas/integrals_ricd.in
```

删掉 `templates` 区块之后，只要这里有同名文件就仍然会使用它；只有算例里没有对应文件时，才退回到安装目录中的默认模板。

| 角色 | 阶段 | 用途 |
| --- | --- | --- |
| `cas` | 01 | 单体 CASSCF 计算的主输入，包括波函数的导出和 CASPT2 输入的插入位置。 |
| `caspt2` | 01 | 渲染后插入 CASSCF 主输入；`caspt2.enabled: false` 时省略。 |
| `fragment_reference` | 02 | 每个片段位置的 C1 单电子积分计算（RunFile、OneInt）。 |
| `aggregate_reference` | 03 | 当前 `project` 聚集体的 C1 单电子积分计算。 |
| `integrals` | 04 | 当前后端和积分方法（RICD 或 CD）的积分输入。 |

占位符写成 `{{UPPER_CASE_KEY}}`，只做文本替换，不经过 shell 展开，也不求值；OpenMolcas 的 `$Project` 和 `$CurrDir` 留给 OpenMolcas 在运行时展开。可以添加后端支持的原生输入行；保持 C1 对称性、必要的数据导出以及后续阶段需要的数据格式，由你负责。实际使用的模板的路径、大小、修改时间和全文参与判断单体计算是否相同，修改模板之后，旧的同名计算就算作另一个计算。阶段 01 之外的结果属于产生它的 `project`，模板取自算例本身。

[openmolcas/](openmolcas/README.zh.md) 说明各个模板的用途。
