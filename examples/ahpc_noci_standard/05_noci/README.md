# Stage 05: AHPC-NOCI

[中文](README.zh.md)

This stage runs the NOCI calculation. Before the calculation, the program confirms the outputs of stages 03 and 04, generates `<project>.yaml` and checks that it can be parsed; `ahpc-noci` and `integrals.backend: factorized` are fixed in it. During the calculation, NOCI is called with the Julia thread count, BLAS thread count and workspace settings given in the YAML file, on the CPU by default. To use the GPU, install with `--withgpu` and set `runtime.use_gpu: true` in stage 00. After the calculation, the program confirms the final `.json` and the completion flag in the progress file and keeps the `.out`, the matrix snapshot and the optional checkpoints.

The fragment states that enter NOCI are referred to by short names such as `f_99_S1`, each MEBF by the state names of its column, and the system by the `project` name, which is also the prefix of the output files. After the MEBF table or the screening settings have been changed in stage 00, the finished results belong to an earlier calculation; use a new `project` or delete the affected stage results.

```bash
bash run.sh ethene_dimer.yaml prepare
bash run.sh ethene_dimer.yaml compute
bash run.sh ethene_dimer.yaml finalize
```
