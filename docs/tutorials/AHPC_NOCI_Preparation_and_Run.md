# Preparing and running AHPC-NOCI

[中文](AHPC_NOCI_Preparation_and_Run.zh.md)

This guide gives the short path from installation to a finished calculation. The complete description of the input and the explanation of each stage are in the [standard workflow tutorial](../../examples/ahpc_noci_standard/TUTORIAL.md).

The guide uses the input file of the standard example (`schema_version: 4`): C1 symmetry throughout, OpenMolcas for the monomer CASSCF calculations with CASPT2 for the selected root, and RI or CD for the integrals. Install NOCI.jl first with the [installation guide](NOCI_Installation_Walkthrough.md). The default installation is the CPU environment; `--withgpu` additionally installs the GPU environment. To use the GPU in stage 05, set `runtime.use_gpu: true` in the stage-00 input file.

## Copying the example

```bash
NOCI_INSTALL="$HOME/bin/NOCI.jl/v26.10.0"
source "$NOCI_INSTALL/bin/noci-environment.sh"
noci-prepare init "$HOME/noci_cases/ethene"
cd "$HOME/noci_cases/ethene"
noci-prepare check 00_system_define/ethene_dimer.yaml
noci-prepare plan 00_system_define/ethene_dimer.yaml
```

`init` copies the standard example into your case directory. Before running the checks, edit the YAML file, the XYZ files, the initial orbitals and the templates in it. Check the monomer geometry, basis set, AO ordering, and selected roots. Choose active spaces appropriate for your system and verify that they describe the states of interest. `check` and `plan` check the input and the version of the backend (OpenMolcas) without starting a calculation. When the backend or files are missing, `--structure-only` can be used to check the schema alone.

## Running the stages

The following command starts calculations:

```bash
bash run_all.sh ethene_dimer.yaml
```

On a queued system, run one stage at a time: `prepare`, then submit the outstanding tasks listed in `tasks_to_submit.txt`, and finally `finalize` on the finished results. Use `compute` to run directly on a workstation and `all` to complete the current stage in one go. Stage 05 is a Julia program; the orbital rotation, the construction of the common orbital basis and the integral transformation in `finalize` are numerical work as well.

| Stage | Required files |
| --- | --- |
| 01 `states` | RasOrb and VecDet files of the monomer CASSCF calculations, energies of the selected roots, completion records and backend versions. |
| 02 `placement` | Fragment XYZ files and rotated orbitals obtained with the same transform. |
| 03 `commonorb` | The `COMMONORB` file, short `.vec` and `.det` file names, and the numbers of frozen and removed orbitals. |
| 04 `integrals` | `integrals.one`, `integrals.sys` and `factors.jld2` in the common orbital basis. |
| 05 `run` | The generated AHPC-NOCI input (with `factorized` integrals), progress file, `.out`, final `.json`, matrix snapshot and optional checkpoint. |

Only the monomer calculations of stage 01 are shared between input files; each `project` has its own common orbital basis, integrals and results for the aggregate. The RICD threshold is the threshold for generating the atomic auxiliary basis, whereas the CD threshold is the decomposition threshold. CASPT2 is on by default and can be turned off explicitly; when it is off, the CASPT2 correlation-energy correction of the fragments is zero and the CASSCF wavefunctions are unchanged.

## Continuing or changing a calculation

Results are reused only when the definition of the calculation, the initial orbitals, the templates and the backend version are the same and the result files are complete and valid. After changing the input on the aggregate side, use a new `project`. After changing a shared monomer calculation, use a new geometry name or a new case directory; a new `project` alone leaves the conflict in place. Continue an unfinished NOCI matrix assembly from its checkpoint, and keep a finished final `.json` as it is when a calculation changes. Before removing a stale `.lock`, make sure the process that owns it has exited. Queue, account and node-scratch settings belong to the environment and stay outside the standard example.

Frozen-core handling, root selection, the definitions of MEBFs and spin, and solutions to common problems are in the [standard workflow tutorial](../../examples/ahpc_noci_standard/TUTORIAL.md).
