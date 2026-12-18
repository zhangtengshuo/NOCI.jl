# Stage 02: moving the monomer results to the fragment positions

[中文](README.zh.md)

This stage moves the monomer orbitals obtained in stage 01 to the positions of the fragments in the aggregate. Before the calculation, the program reads the atoms of the monomer and of the aggregate that correspond to each other, finds the rigid-body rotation and translation with the Kabsch algorithm, and writes the rotation matrices such as `matrix_f_99.txt`, the fragment coordinate files `placed_*.xyz` and the assembled `aggregate.xyz`. During the calculation, it runs a one-electron integral calculation in C1 at the position of each fragment to obtain the RunFile and OneInt files. After the calculation, RotateOrb, maintained once in the installation, rotates the monomer orbitals with the same rotation matrix, giving files such as `f_99_S1.orb` and `f_03_S1.orb`.

The internal geometry of each fragment stays that of the monomer; the aggregate coordinates only fix the position and orientation of the fragments, and the orbitals stay fixed under a deformation inside a fragment. All atoms are associated one to one in the order you declared, which leaves the AO centers of the same element in that order.

```bash
bash run.sh ethene_dimer.yaml all
```

Each `project` is written in its own `<project>/` directory, so fragments at different positions leave the shared monomer results intact.
