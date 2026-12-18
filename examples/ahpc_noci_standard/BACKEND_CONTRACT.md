# CASSCF and integral backend agreement

[中文](BACKEND_CONTRACT.zh.md)

`cas.backend` and `integrals.backend` in the input file declare the programs used for the CASSCF and the integral calculations separately, and the stage directories and their responsibilities are independent of the particular quantum-chemistry program. The backend that can be used in this release is OpenMolcas4NOCI v26.06.2, which provides the CHH5 export together with the existing CommonOrb and RotateOrb tools.

| CASSCF backend | Integral backend and method | Status |
| --- | --- | --- |
| OpenMolcas | OpenMolcas RICD | The input-preparation route is implemented. Its validation end to end with real calculations is still outstanding; run the complete case in the target environment to confirm it. |
| OpenMolcas | OpenMolcas CD | As for RICD. |
| Any | Full four-center two-electron integrals | Outside this workflow. |

## Stage interfaces

Every backend works in the `prepare`, `compute` and `finalize` modes and uses the same molecule, geometry and fragment definitions and the same stage directories. The implementations live in the installation: `STANDARD_BACKENDS` declares the supported backend combinations and their capabilities, and `PREPARATION_STAGE_ADAPTERS` registers the stage handlers of each combination. A new backend is added there, with its implementation and its registration, while calculation code stays in the installation rather than in the scripts of a case. The stage directories keep their names whatever the backend, and the stages 00–05 stay as they are for users.

The point group is declared for each molecule under `molecules.<id>.symmetry`; only C1 can be run, and other point groups pass only the schema check. Mixing backends in the future requires a module that converts AO data and the registration of the new combination, while `cas.backend`, `integrals.backend`, the fragment labels, the directory layout and the responsibilities of the stages stay as they are. Parameter validation and backend-specific options can be added with a new backend; an unchanged interface leaves a new numerical feature in need of its own implementation and validation.

| Stage | Results a backend must provide |
| --- | --- |
| 01 | Orbitals, CI coefficients, energies and backend version information corresponding to the user's initial orbitals, monomer geometry, basis set and state definition; shared monomer calculations are identified by molecule, geometry and state. |
| 02 | Rotation–translation matrices, rotated orbitals and coordinates of every fragment, and the aggregate coordinates assembled in the fixed fragment order; the monomer data remain unchanged. |
| 03 | The common orbital basis that is finally retained, the `.vec` and `.det` files of every fragment state, an explicit definition of the basis, frozen-core information and the dimensional information the backend needs. |
| 04 | `integrals.one`, `integrals.sys` and `factors.jld2`, with the one-electron operator and the two-electron integral factors in one and the same common orbital basis. |
| 05 | AHPC-NOCI with `factorized` integrals, referring only to the short names of the fragment states; backend differences stay out of the algorithm dispatch. |

## Energies and input templates

The OpenMolcas calculations of stage 01 calculate single-state CASPT2 for the selected root by default; `caspt2.enabled: false` turns it off, and the energies of the selected root are passed to stage 03. Without CASPT2, the CASPT2 energy in the `.det` file equals the CASSCF energy and the shift is zero; CASPT2 only supplies an energy and leaves the CASSCF wavefunction unchanged.

All OpenMolcas calculations render a user-selected template. Templates in the case take priority over the installed defaults, and the user templates, the molecular point groups and the enabled CASPT2 parameters enter the comparison that decides whether two monomer calculations are the same. Results outside stage 01 belong to the `project` that produced them, and a `project` takes its templates from the case alone.
