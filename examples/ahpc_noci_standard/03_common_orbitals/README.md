# Stage 03: the common orbital basis

[中文](README.zh.md)

This stage constructs the common orbital basis for the current `project` and writes the wavefunctions of the fragments in that basis. Before the calculation, the program confirms the stage-02 outputs of the current `project`, generates the control files and the file map for CommonOrb, and determines the number of frozen core orbitals from the `frozen_orbitals` setting (true or false). During the calculation, it runs a one-electron integral calculation in C1 for the aggregate. After the calculation, the program calls CommonOrb from the installation, which constructs the common orbital basis from the orbitals of all fragment states required by the current `project` and writes `COMMONORB`, files with short names such as `f_99_S1.vec` and `f_99_S1.det`, and a summary of the numbers of frozen and removed orbitals.

All outputs are in the `<project>/` directory of the current `project`. They are unrelated to the common orbital basis of any other `project` and stand entirely on their own. The common orbital basis is determined by the state set of the current `project`: a calculation that contains only some of the MEBFs constructs its own common orbital basis and takes nothing from the orbitals of another calculation for the sake of reuse. After an interruption, the same `project` can continue with its own complete results.

```bash
bash run.sh ethene_dimer.yaml all
```

After the state set of a `project` has been changed, its common orbital basis and integrals have to be generated again, even though the monomer calculations of stage 01 can still be reused.
