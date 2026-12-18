# XYZ coordinate files

[中文](README.zh.md)

Coordinates are in Angstrom. The atom order of a monomer XYZ file must match the AO center order of the initial orbital file used with it. The aggregate XYZ file is divided into contiguous fragment blocks whose order follows the row order of `mebf_table` and which each keep the atom order of the corresponding monomer; it determines the rotation and translation of each fragment. Stage 02 applies the same transform to the monomer XYZ files and the RasOrb files and assembles `aggregate.xyz` again, which all later calculations use.

The coordinates of the ethene monomer, dimer and trimer come from the earlier ethene preparation examples. The butadiene coordinates come from the established ethene/butadiene RICD reference calculation. In the ethene–butadiene example the two ethene molecules and the butadiene molecule are translated along z by 0, 3.6 and 7.2 Angstrom; this arrangement is illustrative rather than an optimized equilibrium structure.
