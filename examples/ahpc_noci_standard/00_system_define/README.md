# Stage 00: system definition

[中文](README.zh.md)

Each YAML file in this directory is a complete definition of one system. Fill in the molecules with their point groups, the monomer geometries, the initial orbitals, the CASSCF settings, the fragments and the MEBF table first, then the integral and runtime settings.

| File | Content |
| --- | --- |
| `ethene_monomer.yaml` | One ethene molecule with two singlet MEBFs, S0 and S1; the MEBF table has one row. |
| `ethene_dimer.yaml` | The ethene dimer with both fragments at the GS0 geometry and six MEBFs: S0S0, S1S0, S0S1, D+D-, D-D+ and T1T1. |
| `ethene_trimer.yaml` | The ethene trimer with all three fragments at the GS0 geometry and six MEBFs, two of which contain a pair of T1 fragments. |
| `ethene2_butadiene.yaml` | Two ethene fragments (f_99 and f_03) and one butadiene fragment (g_05), demonstrating a system with two kinds of molecule. |
| `ethene_dimer_subset.yaml` | An independent calculation with only the three neutral MEBFs; stage 01 can reuse the same monomer calculations, and stages 03 and 04 are generated separately. |
| `ethene_dimer_cd.yaml` | An independent calculation using CD; the definition of the monomer CASSCF calculations is unchanged, so stage 01 can be reused, and the later stages are generated separately. |

All relative paths are resolved from the directory containing the YAML file, and several YAML files may share the XYZ files and initial orbitals here. Distinct calculations use distinct `project` labels, and the `project`s are independent of one another.

```bash
bash run.sh ethene_dimer.yaml
```

`run.sh` only checks the input and leaves the calculation to the later stages. Geometry optimization and frequency calculations of the monomers come before stages 00–05; complete them beforehand.

`caspt2` is on by default, so that OpenMolcas calculates single-state CASPT2 for the selected root; set `enabled: false` to turn it off. The input templates that can be edited are under [templates/](templates/README.md); templates in the case take priority, and the installed defaults are used only if the case lacks a file of the same name.

Each `.zh.yaml` file has the same content as its `.yaml` counterpart and differs only in having Chinese comments; the comments of the `.yaml` files are in English. Either language can be used for a calculation.
