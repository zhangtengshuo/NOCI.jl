# AHPC-NOCI standard workflow tutorial

[中文](TUTORIAL.zh.md)

This tutorial accompanies the schema-4 YAML definitions and the stage directories 00–05 in this directory. It explains how to write the input, what each stage does and how the outputs of the stages fit together. The route that can be run in this release is C1 symmetry on CPU, with OpenMolcas for the monomer CASSCF calculations, OpenMolcas RICD or CD for the factorized integrals and AHPC-NOCI for the final calculation.

## Overview of the method

Nonorthogonal configuration interaction (NOCI) builds the electronic structure of a molecular aggregate from fragment wavefunctions. The aggregate is divided into fragments, each fragment is assigned a state (ethene, for example, can take S0, S1, T1 or the ionic states D+ and D-), and the antisymmetrized product of the fragment wavefunctions serves as a basis function. These basis functions are called many-electron basis functions (MEBFs). The orbitals of different MEBFs are mutually nonorthogonal, so NOCI solves the generalized eigenvalue problem $\mathbf{H}\mathbf{C} = \mathbf{S}\mathbf{C}\mathbf{E}$, where $\mathbf{H}$ and $\mathbf{S}$ are the Hamiltonian and overlap matrices. Each column of `mebf_table` defines one MEBF by stating which state each fragment takes.

The union of all fragment orbitals, with the linearly dependent part removed, forms a common orbital basis (the CommonOrb basis). The wavefunction of every MEBF and the two-electron integrals are transformed to this basis, so the integrals are transformed once and serve all matrix elements between MEBFs. This is the approach of Kathir 2020 *J. Chem. Theory Comput.*, and it is the content of stages 03 and 04.

NOCI.jl provides two implementations. AHPC-NOCI is the algorithm developed in this project; it combines active-space Hamiltonian precontraction (AHPC), polynomial determinant-derivative contraction and spin-string-pair reuse, and it accepts factorized integrals from Cholesky decomposition or density fitting. G-NOCI is a Julia reimplementation of the original NOCI-F method of GronOR (Straatsma 2022 *J. Chem. Theory Comput.*); it uses full four-center two-electron integrals and serves as the reference for checking the correctness of AHPC-NOCI. The standard input selects AHPC-NOCI with factorized integrals.

| Stage | Directory | Content |
| --- | --- | --- |
| 00 | `00_system_define` | Input file, coordinates, initial orbitals and OpenMolcas input templates. |
| 01 | `01_fragment_states` | CASSCF calculations of each monomer in each state (with optional CASPT2 energies), shared between input files. |
| 02 | `02_fragment_placement` | Translation and rotation of each fragment to its position in the aggregate, with the orbitals rotated in the same way. |
| 03 | `03_common_orbitals` | Construction of the common orbital basis and expression of the fragment wavefunctions as `.vec` and `.det` files in that basis. |
| 04 | `04_integrals` | Generation of the factorized integrals of the aggregate and their transformation to the common orbital basis. |
| 05 | `05_noci` | Generation of the NOCI input and the AHPC-NOCI calculation. |

## Single-molecule NOCI

NOCI can also be applied to the different states of one molecule: the molecule is treated as the only fragment, and each MEBF is one of its states. [ethene_monomer.yaml](00_system_define/ethene_monomer.yaml) defines two singlet MEBFs of ethene, S0 and S1, with the same input format and the stages 00–05; the version with Chinese comments is `ethene_monomer.zh.yaml`. The relevant part of the input is shown below. It is only part of the complete example, which has to be run as a whole:

```yaml
geometry:
  aggregate: geometry/ethene_GS0.xyz
fragments:
  f_01: {molecule: f, geometry: GS0, frozen_orbitals: false}
system:
  charge: 0
  spin_multiplicity: 1
mebf_table:
  - [f_01, S0, S1]
```

The states of the fragment may use orbitals optimized for each state; stages 02 and 03 proceed as usual, so that all wavefunctions and integrals are in the same common orbital basis. A single-fragment MEBF has a single fragment and therefore a spin-coupling coefficient of 1. Each fragment state is supplied as the determinant expansion of its highest $M_S$ component ($M_S = S$), which the program normalizes; G-NOCI and AHPC-NOCI use the same construction. The fragment charges of every column of `mebf_table` must add up to `system.charge`, and the multiplicities of its fragment states must be able to couple to `system.spin_multiplicity`; for a single fragment, this rules out mixing states of different charge or spin multiplicity.

In an initialized case directory, the first command only checks the input and the second starts calculations:

```bash
noci-prepare plan 00_system_define/ethene_monomer.yaml
bash run_all.sh ethene_monomer.yaml
```

## 1. What to prepare beforehand

The workflow starts from monomer and aggregate geometries; geometry optimization and frequency calculations come before it. Complete the monomer geometry optimizations and frequency calculations first (confirming that each geometry is a minimum without imaginary frequencies) and prepare the aggregate geometry.

Each geometry of each molecule needs an XYZ coordinate file (in Angstrom), an initial orbital file in RasOrb format that matches that geometry, the basis set and the AO center order, and the CASSCF settings of every state to be calculated. Different states of one molecule may share one set of initial orbitals or use separate ones. The active space is fixed by the initial orbitals you provide, and the program takes it as given; selecting and ordering the active orbitals and judging whether the root obtained is the state you wanted are left to you. The program checks that the input can be parsed, that references are consistent, that calculations finish normally and that output files are complete.

The aggregate XYZ file is divided into contiguous fragment blocks. The order of the blocks follows the row order of `mebf_table`, and the atom order within each block matches the monomer XYZ file and the AO center order of the RasOrb file. Atoms of the same element must likewise keep their declared order: the program associates atoms by their order alone.

## 2. Molecules, geometries, fragments and states

The input file describes the system at four levels, and the following sections use these words throughout.

- **Molecule**: `molecules.f` declares one molecule, for example ethene, and `molecules.g` may be butadiene. The molecule is whatever you declare it to be.
- **Monomer geometry**: `molecules.f.geometries.GS0` is one geometry of that molecule, with its own XYZ file and initial orbitals. One molecule may have several geometries, such as `GS0` and `GS1`.
- **Fragment**: `fragments.f_99` is one fragment of the aggregate; `molecule` states its molecule and `geometry` states which monomer geometry it uses. `f_99` and `f_03` are two ethene fragments and `g_05` is a butadiene fragment.
- **Fragment state**: one state of one fragment, for example S1 of `f_99`. Each cell of `mebf_table` is a fragment state.

The name of a molecule may be any nonempty ASCII alphanumeric string. The examples use the short names f and g; `molecules.ethene` is equally valid, so a separate `name` field is unnecessary. The point group is declared for each molecule under `molecules.<id>.symmetry` rather than as one global point group under `geometry`. Only C1 can be run in this release; other point groups pass the schema check and nothing more. The OpenMolcas `symmetry: 1` in the state settings is the index of the irreducible representation of the state, which is a different matter from the point group of the molecule.

A fragment label must contain exactly one underscore with a nonempty ASCII alphanumeric string on each side. Labels are case-sensitive; spaces, hyphens and path characters are rejected. The examples combine a lower-case molecule name with two digits, as in `f_99`, but labels such as `ethene_left2` and `9_A7` are equally valid. The molecule of a fragment is taken solely from `fragments.<label>.molecule`; the left-hand side of the label is a free choice. The order of the fragments is determined solely by the row order of `mebf_table`; the size of the numbers and the order in which they are written in the YAML file are irrelevant.

Several fragments of the same molecule and geometry share one monomer calculation. `f/GS0/S1` means "molecule f in the S1 state at the GS0 geometry"; when both f_99 and f_03 refer to it, stage 01 calculates it once, and stage 02 then rotates the resulting orbitals to the positions of the two fragments, giving `f_99_S1.orb` and `f_03_S1.orb`. The `.vec` file written in stage 03 is the fragment wavefunction expressed in the common orbital basis, and it already contains the position of that fragment, so each fragment has its own `.vec` file.

After changing the contents of a monomer geometry (coordinates, initial orbitals and so on), give it a new name; changing the contents while keeping the name conflicts with the earlier calculation of the same name.

## 3. Selecting the installation and creating a case directory

Install NOCI.jl with the [installation guide](../../docs/tutorials/NOCI_Installation_Walkthrough.md), which includes OpenMolcas4NOCI. The `CHH5` export of RICD requires an OpenMolcas4NOCI version listed in `OpenMolcasCompatibility.toml` (v26.10.0 accepts 26.06.2), and only the listed versions are accepted. The CPU route runs with the CPU environment alone, without CUDA.jl, a GPU, CondaPkg or MicroMamba.jl. The standalone micromamba executable is used only to install the native dependencies of OpenMolcas; the workflow itself does not call it.

Use the `noci-prepare` of the selected version directory rather than the version-selecting dispatcher at the root of the installation prefix:

```bash
NOCI_INSTALL="$HOME/bin/NOCI.jl/v26.10.0"   # Replace with the installed version directory
source "$NOCI_INSTALL/bin/noci-environment.sh"
export PATH="$NOCI_INSTALL/bin:$PATH"
command -v noci-prepare
noci-prepare init "$HOME/noci_cases/ethene"
cd "$HOME/noci_cases/ethene"
```

`init` copies the whole standard example directory (inputs, scripts, templates, initial orbitals and documentation) to a new case directory, which must not exist yet; all later results are written in that case directory. The scripts in the case only call the `noci-prepare` of the installation; the implementation is maintained once under `scripts/preparation/` in the installation, so leave it in place rather than copying it into the case directory. The installation environment supplies the Julia executable, the Julia project and the OpenMolcas launcher through `JULIA_BIN`, `NOCI_JULIA_PROJECT` and `NOCI_OPENMOLCAS4NOCI`, which keeps such paths out of the scripts in the case.

## 4. Stage 00: the input file

Open `00_system_define/ethene_dimer.yaml` first; each of its main blocks carries comments. All relative paths are resolved from the directory containing that YAML file, regardless of the working directory from which the commands are run. Each YAML file is a complete definition and inherits nothing from another YAML file.

| Block | Content |
| --- | --- |
| `schema_version`, `project`, `method` | Version of the input format (4 in this workflow), output label and method (fixed to `ahpc_noci`). |
| `geometry` | Aggregate XYZ file; it only fixes the target position and orientation of each fragment. |
| `cas` | Backend and AO basis set of the CASSCF calculations and the RICD or CD settings of the OpenMolcas monomer calculations. |
| `caspt2` | Whether single-state CASPT2 is calculated, and the IPEA shift, imaginary shift and maximum number of iterations. |
| `templates` | Paths of the OpenMolcas input templates; when omitted, a file of the same name in the case is used before the installed default. |
| `molecules` | Molecules, their point groups, monomer geometries (XYZ and initial orbitals) and the CASSCF settings of each state. |
| `fragments` | The molecule and monomer geometry of each fragment, and whether core orbitals are frozen. |
| `system` | Total charge and total spin multiplicity of the aggregate. |
| `mebf_table` | State table with one fragment per row and one MEBF per column. |
| `common_orbitals` | Linear-dependency threshold of the common orbital basis. |
| `integrals` | Backend, method (RICD or CD) and threshold of the aggregate integrals. |
| `screening` | Screening thresholds for determinant pairs in NOCI. |
| `runtime` | Julia threads, BLAS threads, blocked workspace size and heap size hint for the Julia garbage collector. |
| `output` | Whether checkpoints are written. |

### Monomer CASSCF settings and root selection

The integral approximation of the monomer calculations (`cas.integral_method` and `cas.generation_threshold`) is declared separately from the aggregate integrals of stage 04. For example, the monomer settings of `ethene_dimer_cd.yaml` are identical to those of the RICD example and only the aggregate integrals are changed to CD, so the monomer calculations of stage 01 are reused automatically while the common orbital basis and the integrals are computed separately. Changing the integral method or threshold of the monomer calculations changes their definition, and the earlier results then belong to a different calculation.

In OpenMolcas, `nactel` is the number of active electrons, `inactive` is the number of doubly occupied inactive orbitals, `ras2` is the number of active orbitals and `multiplicity` is the spin multiplicity of the fragment state. `ciroot` and `rlxroot` specify the root: `ciroot: "1 2; 2"` requests a state-specific CASSCF calculation on the second root (the first number is the number of roots over which the energy is averaged in the orbital optimization, here one; the second is the dimension of the small CI matrix in the Davidson iterations and must be at least the index of the requested root; the number after the semicolon is the index of the root to be optimized), and `rlxroot: 2` states that the orbitals and CI coefficients of the second root are exported as `RasOrb.2` and `VecDet.2`. The post-processing reads the energy of the same root rather than inferring it from the file name. These settings are yours to decide; the program takes the active space as given.

### Initial orbitals

Initial orbitals can be given as a default and overridden for individual states:

```yaml
initial_orbitals:
  default: orbitals/ethene_ccpvdz_seed.RasOrb
  S1: orbitals/ethene_s1special.RasOrb
```

S1 then uses its own file and the remaining states use `default`; alternatively, `default` can be omitted and every state listed explicitly. The file `ethene_s1special.RasOrb` is illustrative and has to be supplied by you; the standard example references only files that exist. A misspelled state name under `initial_orbitals` is rejected. After the default has been expanded, the initial orbital file actually used by each state enters the comparison that decides whether two monomer calculations are the same, so the short form and the full state-by-state form define the same calculation.

### Frozen core

`fragments.f_99.frozen_orbitals` is a Boolean that defaults to `false`, which leaves all orbitals unfrozen. With `true`, the program freezes the core orbitals of that fragment automatically; this entry accepts the Boolean alone. The number of core orbitals is obtained by counting the doubly occupied core orbitals of each atom of the monomer XYZ file (1 for each atom from Li to Ne, 5 for each atom from Na to Zn, and so on) and summing them: ethene, C2H4, has 2 core orbitals and butadiene, C4H6, has 4. Freezing covers the core orbitals alone; the remaining inactive orbitals are left as they are.

You must place the core orbitals at the beginning of the inactive block. The program expands `true` into freezing the first $N$ orbitals, where $N$ is the number of core orbitals; the inactive orbital counts of the states, the chemical character of the orbitals and the order of the active space are all left as you give them. The automatic count applies to all-electron calculations; ECPs and user-defined frozen-core selections are outside the agreement of this release. The `--structure-only` check skips the XYZ files and the count; the normal check and the run read them and determine the number of core orbitals. Stage 03 reports the number of frozen orbitals and the number of orbitals removed for linear dependence, and stage 04 reads them, which leaves nothing for you to enter.

### Linear-dependency threshold of the common orbital basis

`common_orbitals.threshold` (default `1.0e-5`, written explicitly in the examples) is the linear-dependency threshold used when the common orbital basis is constructed: while the union of the fragment orbitals is orthogonalized, combinations whose overlap-matrix eigenvalue is smaller than or equal to the threshold in magnitude are discarded. It is independent of the thresholds of the integral approximations.

### CASPT2

CASPT2 is on by default: omitting the whole `caspt2` block or its `enabled` flag is treated as `true`, and the example YAML files also enable it explicitly.

```yaml
caspt2:
  enabled: true
  ipea_shift: 0.0
  imaginary_shift: 0.2
  max_iterations: 80
```

Both shifts are in hartree. The example values merely illustrate the input; choose them for your own system.

Within one monomer calculation, stage 01 first exports the RasOrb and VecDet files of the CASSCF wavefunction and then calculates single-state CASPT2 for the selected root (`Multistate = 1 <rlxroot>`, see the [OpenMolcas CASPT2 manual](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/caspt2.html)). The wavefunction that enters NOCI is always the CASSCF wavefunction; CASPT2 only supplies an energy. The completion record and the `.det` file of stage 03 store the CASSCF energy and the CASPT2 energy of that root separately. Stage 05 first reports the uncorrected NOCI matrices and energies. It then takes, for each MEBF, the sum of the CASPT2 correlation energies of its fragments (CASPT2 energy minus CASSCF energy) as the energy shift of that MEBF, adds it to the diagonal of the Hamiltonian matrix in the Löwdin orthogonalized basis, transforms the matrix back and solves again, which gives the CASPT2-corrected results.

With CASPT2 disabled, the two energies are equal and the shift is zero. Enabling CASPT2 or changing its parameters changes the definition of the monomer calculation, and results obtained without CASPT2 then belong to a different calculation. Write `caspt2.enabled: false` explicitly to skip CASPT2.

### Input templates

The OpenMolcas input templates in use are under [00_system_define/templates](00_system_define/templates/README.md) and can be edited in your own case. Templates are selected in this order: first a path given explicitly under `templates` in the YAML file, then a template of the same name under the stage-00 directory, and only then the default template under `scripts/preparation/templates` in the installation. An explicitly given path has to exist; otherwise the preparation stops with an error instead of using a default. The placeholders `{{UPPER_CASE_KEY}}` are replaced as text only, while OpenMolcas's own `$Project` and `$CurrDir` are left as they are. The contents of the templates enter the comparison that decides whether two monomer calculations are the same, so a changed template makes earlier results count as a different calculation.

### The MEBF table and total spin

The dimer example has six MEBFs, with the columns S0S0, S1S0, S0S1, D+D-, D-D+ and T1T1:

```yaml
mebf_table:
  - [f_99, S0, S1, S0, D+, D-, T1]
  - [f_03, S0, S0, S1, D-, D+, T1]
```

S0S0 has both fragments in their ground state; S1S0 and S0S1 are singlets with a locally excited fragment; D+D- and D-D+ are charge-transfer states between the fragments; T1T1 has two triplet fragments, which can be coupled to a total singlet, triplet or quintet, and this example takes the total singlet. The total spin is declared in `system.spin_multiplicity`; a fragment in T1 leaves the total spin of the whole system a separate choice. The program does the spin coupling: each fragment state is represented by the determinant expansion of its $M_S = S$ component, the program generates the remaining $M_S$ components with the spin-lowering operator, and they are combined into MEBFs of definite total spin with Clebsch–Gordan coefficients. In the examples, every column can be coupled to a total singlet in this way.

All three fragments of the trimer example use the GS0 geometry of ethene, and its six MEBFs are shown below; two of them contain two T1 fragments, with S0 and T1 respectively on the third fragment:

```yaml
mebf_table:
  - [f_99, S0, S1, D+, D-, T1, T1]
  - [f_03, S0, S0, D-, D+, T1, S0]
  - [f_12, S0, S0, S0, S0, S0, T1]
```

### Two integral approximations

Stage 04 offers two ways of obtaining factorized two-electron integrals, and their thresholds mean different things.

- **RICD**: OpenMolcas generates an atomic auxiliary basis set on the fly with the aCD/acCD approach and represents the two-electron integrals as Cholesky vectors in that basis. `generation_threshold` belongs to the generation of the atomic auxiliary basis set and differs from the decomposition threshold of CD.
- **CD**: the two-electron integrals are Cholesky decomposed, and `generation_threshold` is the decomposition threshold.

AHPC-NOCI uses integral factors whose auxiliary functions are orthonormal (a unit metric). The factors of RICD and CD already have this form, and the origin and thresholds of the integrals are stored together with the factors. The backend and its stage interfaces are described in [BACKEND_CONTRACT.md](BACKEND_CONTRACT.md).

## 5. Checking and planning without calculations

In the case root directory, run:

```bash
bash 00_system_define/run.sh ethene_dimer.yaml
noci-prepare plan 00_system_define/ethene_trimer.yaml
noci-prepare plan 00_system_define/ethene2_butadiene.yaml
```

These commands only check the input. The check covers the allowed fields, labels and references, the fragment blocks and atom order of the XYZ files, the existence of the required initial orbital files, the charge and spin combinations, the types and ranges of the parameters, and the version and capabilities of the backend; the chemical character of the active orbitals and the energies lie outside its scope.

`plan` also lists the fragment states to be calculated. The ethene dimer has 5 monomer calculations (S0, S1, T1, D+ and D-); its 12 table cells give 10 distinct fragment states. The trimer has 5 monomer calculations and 11 distinct fragment states in 18 cells, and the ethene–butadiene example has 7 monomer calculations. Only states that occur in the MEBF table are calculated.

`check` and `plan` also accept `--structure-only`, which limits the check to the fields and values of the YAML file and leaves out the XYZ files, the initial orbital files and the backend program. It is useful for checking an input file before its geometry and orbital files are in place.

## 6. The four modes of each stage

Stages 01–05 are driven by `noci-prepare stage` (`run.sh` and `run_all.sh` in the case are wrappers around it), and each stage has four modes:

| Mode | What it does | Numerical work |
| --- | --- | --- |
| `prepare` | Checks the outputs of the preceding stage, creates the task directories and input files, and writes the list `tasks_to_submit.txt` of tasks that can be submitted. | No quantum-chemical calculation; stage 02 performs a small geometry alignment. |
| `compute` | Runs the external quantum-chemical calculations of the stage or the final NOCI calculation. | Yes. |
| `finalize` | Checks that the calculations finished normally, collects the outputs and writes the result files of the stage. | Yes: the orbital rotation, the construction of the common orbital basis and the integral transformation are done here, with the CASSCF and SEWARD calculations left as they finished. |
| `all` | Runs the three steps above in order. | Yes. |

`finalize` can take considerable time because it does real numerical work. On a queued system, run `prepare` first, submit the OpenMolcas inputs listed in `tasks_to_submit.txt`, and run `finalize` after they have finished. Cluster, account, scheduler and SSH settings are left to your environment, which also decides how jobs are submitted. Stage 05 is a Julia program, so it is its `compute` command, rather than an OpenMolcas input, that has to be scheduled. The `prepare` of a later stage needs the complete results of the preceding stage, so the stages have to run in order from an empty directory.

The following command starts the complete ethene dimer calculation; it is meant for a real run, so skip it if you only want to read:

```bash
bash run_all.sh ethene_dimer.yaml
```

Running the stages one by one is equivalent:

```bash
bash 01_fragment_states/run.sh ethene_dimer.yaml all
bash 02_fragment_placement/run.sh ethene_dimer.yaml all
bash 03_common_orbitals/run.sh ethene_dimer.yaml all
bash 04_integrals/run.sh ethene_dimer.yaml all
bash 05_noci/run.sh ethene_dimer.yaml all
```

To submit the CASSCF calculations by hand, replace the first stage by:

```bash
bash 01_fragment_states/run.sh ethene_dimer.yaml prepare
# Submit the tasks listed in tasks_to_submit.txt to your computing environment, or run the following command directly on this machine.
bash 01_fragment_states/run.sh ethene_dimer.yaml compute
bash 01_fragment_states/run.sh ethene_dimer.yaml finalize
```

The Julia thread count and the BLAS thread count in `runtime` take effect separately when the NOCI calculation starts. `scratch_mb` is the size of the workspace for the blocked contractions and `heap_size_hint_mb` is a heap size hint for the Julia garbage collector; both concern the workspace and the garbage collector rather than the total memory.

## 7. What each stage does

### 01: Monomer CASSCF calculations

Each monomer calculation is done once. Its task directory has a path such as `01_fragment_states/f/GS0/S1/` and contains the input, the output, the RasOrb and VecDet files obtained from the CASSCF calculation, the task definition and the completion record. `01_fragment_states/bindings/<project>/f_99_S1.RasOrb` is a reference copy for the fragment states of that case, so the calculation still runs once.

The program decides whether two monomer calculations are the same by comparing their inputs: molecule, geometry and state; point group of the molecule; parsed coordinates and atom order; CASSCF settings and the enabled CASPT2 parameters; the path, size, modification time and full text of the input templates in use; the path, size in bytes and modification time of the initial orbital file; and the identity of the OpenMolcas program. For the outputs, it checks existence, size, modification time and the normal-termination flag. A replacement of contents that leaves size and modification time unchanged is invisible to this comparison; when you change the input of a calculation, use a new geometry name or delete the affected monomer calculation and its downstream results.

### 02: Moving the monomer results to the fragment positions

For each fragment, the program uses the atom correspondence you declared and the Kabsch algorithm to find the rotation and translation with the smallest RMSD, superposes the monomer coordinates onto the position of the fragment in the aggregate, and writes `matrix_f_99.txt`, `placed_f_99.xyz` and the `aggregate.xyz` assembled from all fragments. The atom correspondence is used in the declared order, so matching like atoms and judging from the RMSD whether a geometry is reasonable are left to you.

The internal geometry of a fragment is always the geometry of the monomer calculation; the aggregate XYZ file only fixes the position and orientation of the fragments. In other words, the fragment orbitals come from the monomer calculation and are rotated and translated with the fragment as a rigid body, so they stay fixed under a deformation of the fragment itself. The program then runs a one-electron integral calculation in C1 at each position to obtain the RunFile and OneInt files and rotates the orbitals of all states of that fragment with the same rotation matrix. Stages 03 and 04 and the final geometry information all use the `aggregate.xyz` written here, which guarantees that the rotated orbitals and the integrals belong to the same geometry.

### 03: The common orbital basis

CommonOrb takes the union of the orbitals of all fragment states required by the current input file, constructs the common orbital basis (file `COMMONORB`) and writes each fragment wavefunction in that basis as `f_99_S1.vec` (orbital coefficients) and `f_99_S1.det` (CI coefficients and energies). The internal file map carries the project prefix that the CommonOrb tool requires, while the final file names and the NOCI input are free of that prefix.

The energies in a `.det` file are those of the root you selected, the frozen-core setting comes from the Boolean option and the automatic count in stage 00, and the number of orbitals removed for linear dependence must be read from the CommonOrb output; if it is missing, the stage fails instead of assuming zero.

### 04: Integrals

The RICD template writes `RICD` and `CDThreshold` in the `&GATEWAY` section and only `CHH5` in the `&SEWARD` section; the CD template leaves `RICD` out of the `&GATEWAY` section and writes `Cholesky`, `ThrCholesky` and `CHH5` in the `&SEWARD` section. All inputs are C1 and omit `&EXPBAS`. `CHH5` is a SEWARD keyword of OpenMolcas4NOCI that exports the two-electron integral factors in the AO basis, together with the one-electron operators, as a portable HDF5 directory; it requires C1 symmetry and either `RICD` in `&GATEWAY` or `Cholesky` in `&SEWARD`, and it is rejected when both are given.

The program then reads the exported Cholesky vectors and transforms them to the common orbital basis with the `COMMONORB` file of stage 03 and the numbers of frozen and removed orbitals, writing three files: `integrals.one` (one-electron integrals in the common orbital basis), `integrals.sys` (system information such as the nuclear repulsion energy) and `factors.jld2` (two-electron integral factors, with symmetric orbital pairs $p \le q$ as rows and Cholesky vectors as columns). With a frozen core, the one-electron integrals are replaced by an effective one-electron operator that includes the contribution of the core electrons, together with the corresponding energy constant. Full four-center two-electron integrals (a `.two` file) are left out of the workflow, and the factors stay in factorized form.

### 05: AHPC-NOCI

The program generates `05_noci/<project>/<project>.yaml`, in which `algorithm.name: ahpc-noci` and `integrals.backend: factorized` are fixed and which refers to the wavefunction files by their short names and to the integral factors of stage 04. Do not edit this file directly; to change the settings, edit stage 00 and use a new `project`.

The NOCI calculation writes the progress file `.sec`, the output `.out`, the final results `.json`, a snapshot of the overlap and Hamiltonian matrices and optional checkpoints. `finalize` requires the completion flag and the final `.json` file. Conclusions about matrix elements, energies and numerical consistency can only be drawn after the calculation has finished normally.

## 8. Input files sharing stage 01

`project` is only the name of the output directories of stages 02–05; reuse is based on the calculation definitions alone, and `project` refers to nothing but its own YAML file. One case directory may contain several input files. Each is a complete definition on its own; only the monomer calculations of stage 01 are shared between them, and they are shared on the basis of the molecule, geometry and state together with the corresponding CASSCF settings and initial orbitals. The current input file scans the monomer calculations it needs, reuses those already done and generates inputs for, and calculates, the missing ones, so the name of another `project` stays out of the input.

The ethene dimer and trimer, for example, both need the five monomer calculations `f/GS0/S0`, `f/GS0/S1`, `f/GS0/D+`, `f/GS0/D-` and `f/GS0/T1`; each is calculated once, whichever input file is run first. The fragment placement of stage 02, the common orbital basis of stage 03, the integrals of stage 04 and the NOCI of stage 05 are done separately for each input file.

`ethene_dimer_subset.yaml` contains only the three neutral MEBFs. It is an independent calculation that needs the two monomer states S0 and S1. If stage 01 has already calculated them, they are reused; otherwise it calculates them itself, and it can also be the first input file run in an empty case directory. Its common orbital basis is determined by its own state set and its integrals are generated in that basis; the common orbital basis of another calculation stays out of it. `ethene_dimer_cd.yaml` is likewise independent and only replaces the aggregate integrals by CD; when the definition of its monomer CASSCF calculations equals that of the RICD example, the results of stage 01 are reused automatically.

After the input of one `project` has been changed, the program refuses to reuse its earlier stage results; a new `project` isolates the outputs. If a shared monomer calculation (for example `f/GS0/S1`) has changed coordinates, initial orbitals or CASSCF settings, however, this is a conflict of the shared calculation and a new `project` leaves this conflict in place. Create a new case directory, or delete the affected monomer calculation and its downstream results.

## 9. Restart and troubleshooting

Monomer calculations that have finished in stage 01 are skipped; the common orbital basis and integral results of the current `project` can be used to continue; an unfinished NOCI matrix assembly continues from its checkpoint file. Finished NOCI results stay as they are: after changing the MEBF table or the screening thresholds, use a new output label. Each stage uses an exclusively created directory as its lock. When a `.lock` is present, first find out whether its process is still running; only a lock left by a process that has exited may be removed by hand.

| Symptom | What to check |
| --- | --- |
| `noci-prepare` not found | Whether the environment of the selected version is loaded and its `bin` comes first in PATH. |
| Initial orbitals not found | Paths are resolved from the stage-00 directory of the YAML file; whether the state really has an initial orbital file. |
| Inconsistent XYZ blocks | Whether the row order of `mebf_table` and the atom counts and atom orders of the fragments correspond to the AO centers of the orbitals. |
| Conflict of same-named monomer calculation | Whether coordinates, basis set, CASSCF settings or initial orbitals were changed while the same molecule, geometry and state are still referred to. |
| Later stage lacks input | Whether the preceding stage completed `finalize`; avoid empty placeholder files. |
| CommonOrb reports no removed-orbital count | Look at the CommonOrb output; a value of 0 entered by hand conceals the problem. |
| RICD `CHH5` export fails | Whether the OpenMolcas4NOCI version is compatible, and whether Cholesky options were written in SEWARD while RICD is enabled. |

## 10. Checklist before running

Before starting a calculation, the following points can be checked with `check` and `plan`.

- The atom order of each monomer XYZ file matches the AO center order of its initial orbital file, and the fragment blocks of the aggregate XYZ file match the row order of `mebf_table`.
- The `ciroot`, `rlxroot` and initial orbitals of each state correspond to the state you want, and the core orbitals are at the beginning of the inactive block.
- Every column of `mebf_table` is an MEBF you want, and `system.spin_multiplicity` matches it.
- The thresholds of RICD, CD and the common orbital basis are set separately.
- The templates match the current integral method, and the switch and shifts of `caspt2` are what you intended.

`check` and `plan` are read-only. `run_all.sh`, `compute` and a `finalize` with numerical post-processing start calculations or write results, so run them only in a copy of the case directory and keep the source directory of the standard example clean.

## References

1. R. K. Kathir, C. de Graaf, R. Broer, and R. W. A. Havenith, "Reduced Common Molecular Orbital Basis for Nonorthogonal Configuration Interaction," *J. Chem. Theory Comput.* **16**, 2941–2951 (2020). [DOI: 10.1021/acs.jctc.9b01144](https://doi.org/10.1021/acs.jctc.9b01144)
2. T. P. Straatsma, R. Broer, A. Sánchez-Mansilla, C. Sousa, and C. de Graaf, "GronOR: Scalable and Accelerated Nonorthogonal Configuration Interaction for Molecular Fragment Wave Functions," *J. Chem. Theory Comput.* **18**, 3549–3565 (2022). [DOI: 10.1021/acs.jctc.2c00266](https://doi.org/10.1021/acs.jctc.2c00266)
