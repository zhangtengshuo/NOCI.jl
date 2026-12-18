# Stage 01: monomer CASSCF calculations

[中文](README.zh.md)

This stage calculates the monomer CASSCF wavefunctions on which every fragment state relies. Before the calculation, the program checks the stage-00 definition and the initial orbital files, generates one monomer calculation per molecule, geometry and state, and renders the OpenMolcas CASSCF input (and the optional CASPT2 input) from the templates you selected. During the calculation, each monomer calculation is done once: several fragments of the same molecule and geometry share one calculation, with its RasOrb and VecDet files. When CASPT2 is enabled, the CASPT2 energy of the same root is calculated after the CASSCF wavefunction has been exported. After the calculation, the program confirms that it finished normally and that the energies of the selected roots and the output files exist, writes the completion record, and creates reference copies for the fragment states under `bindings/<project>/`.

The task directories have paths such as `f/GS0/S1/`. f_99 and f_03 both refer to this task, and it is also shared between input files. After coordinates, initial orbitals, CASSCF settings or the basis set have been changed, a task of the same name raises a conflict instead of reusing the earlier results.

```bash
bash run.sh ethene_dimer.yaml prepare
bash run.sh ethene_dimer.yaml compute
bash run.sh ethene_dimer.yaml finalize
```

`prepare` stops short of starting a calculation, `compute` starts the OpenMolcas calculations and `finalize` collects the results. Stage 01 is the only calculation stage shared between input files; it is independent of the name of the `project` and of the order of execution, and any YAML file can be run first.
