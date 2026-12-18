# Standard AHPC-NOCI workflow

[English](README.md) | [中文](README.zh.md)

Start with [the tutorial](TUTORIAL.md) and the comments in [00_system_define/ethene_dimer.yaml](00_system_define/ethene_dimer.yaml). This release uses `schema_version: 4` and provides this one standard example directory. The route is OpenMolcas monomer CASSCF calculations, OpenMolcas RICD or CD integrals and AHPC-NOCI, all in C1 symmetry. Preparation runs on the CPU; stage 05 uses the CPU by default, and GPU acceleration can be enabled with `runtime.use_gpu: true` after installing the GPU environment.

The point group of each molecule is declared under `molecules.<id>.symmetry`; only C1 can be run in this release. Stage 01 calculates single-state CASPT2 for the selected root by default, and `caspt2.enabled: false` turns it off. The OpenMolcas input templates that can be edited are under [00_system_define/templates](00_system_define/templates/README.md); templates in the case take priority over the installed defaults. The backend and its stage interfaces are described in [BACKEND_CONTRACT.md](BACKEND_CONTRACT.md).

NOCI can also be applied to the different states of one molecule; see [ethene_monomer.yaml](00_system_define/ethene_monomer.yaml) and the section "Single-molecule NOCI" of the tutorial.

```text
00_system_define/       Input files (YAML), XYZ files and initial orbitals
  templates/            Editable OpenMolcas input templates
    openmolcas/         cas.in, caspt2.in, fragment_reference.in, aggregate_reference.in, integrals_ricd.in, integrals_cd.in
01_fragment_states/     Monomer CASSCF calculations shared by the input files, such as f/GS0/S1
02_fragment_placement/  <project>/ fragment coordinates and rotated orbitals
03_common_orbitals/     <project>/ common orbital basis and .vec/.det files
04_integrals/           <project>/ .one/.sys/factors.jld2
05_noci/                <project>/ NOCI input, results and checkpoints
```

`f` is one molecule, and `f_99` and `f_03` are two fragments of it. The order of the fragments is determined by the row order of `mebf_table` alone, while the size of the numbers is free, and each side of the underscore in a label may be any alphanumeric string; see the tutorial. One monomer calculation is made for each molecule, geometry and state; the fragments share its RasOrb and CI data and then rotate the orbitals to their own positions.

The analysis and selection of active spaces and the suitability of the initial orbitals are left to you. The input files are independent of each other's names and of the order of execution. They share only the monomer calculations of stage 01, on the basis of the molecule, geometry and state: finished calculations are reused and missing ones are calculated. Stages 02–05 are generated separately for each `project`, and each stands on its own data.

The scripts in the example only locate the current YAML file and call the `noci-prepare` found in PATH; the implementation is maintained in the installation. To check without calculating:

```bash
noci-prepare check 00_system_define/ethene_dimer.yaml
noci-prepare plan 00_system_define/ethene_trimer.yaml
```

`run_all.sh` starts calculations; skip it if you only want to read.
