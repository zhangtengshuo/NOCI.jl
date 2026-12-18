# OpenMolcas input templates

[中文](README.zh.md)

`cas.in`, `caspt2.in`, `fragment_reference.in`, `aggregate_reference.in`, `integrals_ricd.in` and `integrals_cd.in` are the templates actually used to generate OpenMolcas inputs, and they can be edited in the case. The one-electron integral calculations in C1 use `group = nosym`, and none of the default templates contains `&EXPBAS`.

| Placeholders | Replaced by |
| --- | --- |
| `XYZ`, `BASIS`, `POINT_GROUP` | Path of the coordinate file of the current task, `cas.basis` and the point group of the molecule; C1 is rendered as `nosym`. |
| `GATEWAY_INTEGRAL_OPTIONS`, `SEWARD_INTEGRAL_OPTIONS` | Integral approximation of the monomer CASSCF calculation. With RICD, `RICD` and `CDThreshold` are written in the `&GATEWAY` section; with CD, `Cholesky` and `ThrCholesky` are written in the `&SEWARD` section. Only one of the two appears. |
| `GENERATION_THRESHOLD` | Threshold of stage 04: the threshold for generating the atomic auxiliary basis with RICD, or the decomposition threshold with CD. |
| `CHARGE`, `NACTEL`, `INACTIVE`, `RAS2`, `STATE_SYMMETRY`, `MULTIPLICITY`, `CIROOT`, `RLXROOT` | CASSCF settings of the monomer state, defined by the user. |
| `INITIAL_ORBITALS`, `STATE`, `MOLECULE`, `CARRIER_GEOMETRY` | Initial orbitals, state name, molecule and name of the monomer geometry used by the CASSCF calculation; independent of the position of the fragment. |
| `FRAGMENT` | Fragment name for the one-electron integral calculation in C1 of stage 02; the shared monomer CASSCF calculation leaves out the fragment identifier. |
| `CASPT2_BLOCK` | The rendered `caspt2.in`; empty when CASPT2 is disabled. |
| `IPEA_SHIFT`, `IMAGINARY_SHIFT`, `MAX_ITERATIONS` | CASPT2 settings from stage 00; the shifts are in hartree. |

The default CASPT2 input is `Multistate = 1 {{RLXROOT}}`, i.e. single-state CASPT2 for the selected CASSCF root; see the [OpenMolcas manual](https://molcas.gitlab.io/OpenMolcas/sphinx/users.guide/programs/caspt2.html). The RasOrb and VecDet files are exported before CASPT2, and NOCI then uses the CASSCF wavefunction together with the separately recorded CASSCF and CASPT2 energies; the PT2ORB file of CASPT2 is not used in place of the initial orbitals. Native options such as the convergence settings of RASSCF can be edited directly in the templates; changing a template changes the definition of the shared monomer calculation.
