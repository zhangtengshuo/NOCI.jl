# Stage 04: integrals

[中文](README.zh.md)

This stage generates the factorized two-electron integrals of the aggregate and transforms them to the common orbital basis. Before the calculation, the program reads the `COMMONORB` file and the numbers of frozen and removed orbitals from stage 03 and generates the C1 SEWARD input. During the calculation, the RICD route writes `RICD` and `CDThreshold` in the `&GATEWAY` section and only `CHH5` in the `&SEWARD` section, while CD writes `Cholesky` and `ThrCholesky` in the `&SEWARD` section. The two forms are kept apart. After the calculation, the program reads the Cholesky vectors through the HDF5 import interface of NOCI, transforms them to the common orbital basis and writes `integrals.one`, `integrals.sys` and `factors.jld2`.

The inputs omit `&EXPBAS`, and full four-center two-electron integrals (a `.two` file) are left out. `factors.jld2` is a version-2 factor file with symmetric orbital pairs as rows and Cholesky vectors as columns. The `CHH5` export of RICD requires an OpenMolcas4NOCI version listed in `OpenMolcasCompatibility.toml` (26.06.2 for v26.10.0). The origin and thresholds of the integrals are stored in the factor file.

```bash
bash run.sh ethene_dimer.yaml all
```

Each `project` generates its integrals independently in its own common orbital basis and keeps the factors of other `project`s out.
