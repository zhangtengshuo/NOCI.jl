# Installing NOCI.jl

[中文](NOCI_Installation_Walkthrough.zh.md)

This release supports Linux x86_64 with glibc 2.28 or newer and uses Julia 1.12.6. The default installation is the CPU version of NOCI together with OpenMolcas4NOCI 26.06.2; add `--withgpu` for CUDA support. A CPU-only installation leaves CUDA out entirely.

## Obtaining the source and reviewing the plan

Extract the selected source archive and run the installer included in it from the source root. Verify the SHA-256 of the archive before extracting it. `Install/install.sh`, `Install/release.toml` and the support files must come from the same source revision. The installer needs Bash, curl, tar, gzip, sha256sum, realpath and flock, and `noci-prepare` also needs Python 3. `Project.toml` defines the NOCI version, and `OpenMolcasCompatibility.toml` lists the accepted backend versions.

```bash
bash Install/install.sh --plan
bash Install/install.sh --plan --withgpu
```

`--plan` only prints the paths and components that would be used, leaving files and software untouched. The CPU environment is always included and comes without a separate option.

## Installing

```bash
bash Install/install.sh --execute --prefix "$HOME/bin/NOCI.jl"
# To include the optional GPU environment:
bash Install/install.sh --execute --prefix "$HOME/bin/NOCI.jl" --withgpu
```

Choose one of these two commands for an installation prefix. Use `--julia /path/to/julia` to select an existing Julia 1.12.6; an explicitly selected incompatible version is rejected. Without this option, the installer uses a compatible Julia from PATH, or downloads the pinned official archive and verifies its SHA-256. `--source-dir /path/to/source` selects the product source and `--manifest /path/to/release.toml` selects the matching installation configuration. `--no-activate` keeps the previously selected version in use after a successful installation. An existing version directory is kept as it is, and the installer refuses to install into it; use another prefix for a separate installation.

The installer first checks the direct dependencies of the selected environment (CPU or GPU), including YAML for `noci-prepare`. It then copies the product files, instantiates the Julia environment at the versions locked in `Manifest.toml`, and installs the checksum-pinned native packages with a standalone micromamba executable. The Julia environment uses the depot and project of the installation and stays separate from the default Julia environment of the account; instantiation keeps the dependency versions and leaves `Project.toml` and `Manifest.toml` as they are. The OpenMolcas program and its native dependencies are installed in separate prefixes, and a completed native dependency prefix of a compatible version can be reused.

Before activation, the installer checks the version of the backend and that its shared libraries link correctly, and it tests the CD and RICD exports with a small serial H2 calculation. With an explicit GPU installation it also checks the CUDA extension and a small Float64 device operation. The complete installation record is written only after all of these checks pass.

## Installed layout and commands

```text
~/bin/NOCI.jl/
  v26.10.0/                   Product files and noci-prepare
    optional/gpu/             Optional GPU environment and its lock files
    bin/noci-environment.sh   Generated environment script for this version
  noci -> v26.10.0            Version in use
  bin/noci                    Entry point for selecting the version
  bin/noci-prepare            Dispatcher for noci-prepare
  OpenMolcas4NOCI/
    v26.06.2-<identity>/       Installation prefix of the OpenMolcas program
    dependencies/<identity>/  Installation prefix of the native dependencies
  Julia/
    julia-1.12.6/             Downloaded when needed
    depot/                    Packages and caches managed by the installer
  installation/
    records/v26.10.0.toml     Installation record
    downloads/                Verified download cache
```

```bash
"$HOME/bin/NOCI.jl/bin/noci" --list
"$HOME/bin/NOCI.jl/bin/noci" --use v26.10.0
"$HOME/bin/NOCI.jl/bin/noci" --version
source "$HOME/bin/NOCI.jl/v26.10.0/bin/noci-environment.sh"
noci-prepare help
```

The environment script `noci-environment.sh` selects the Julia, the project, the depot and `noci-prepare` of this version. Backend compatibility is checked when backend functionality is used; a calculation that already has compatible integral data skips the backend. Package installation and dependency resolution stay outside the calculation itself. Continue with the [preparation and run guide](AHPC_NOCI_Preparation_and_Run.md).

## Optional GPU environment

The default installation is the CPU version of NOCI together with OpenMolcas4NOCI, without CUDA. Add `--withgpu` to install the GPU environment, whose dependencies are locked separately; it contains CUDA.jl 5.11.0 and the dependencies of `noci-prepare`, including YAML.

```bash
bash Install/install.sh --execute --withgpu
bash Install/install.sh --execute --withgpu --cuda-runtime 12.8
```

Without `--execute`, the installer only prints a plan. `--cuda-runtime` is optional and must be combined with `--withgpu`; choose a runtime supported by the NVIDIA device and driver. The CPU and GPU environments declare their own dependencies, and both stay separate from the default Julia environment of the account. CUDA preferences specific to the machine are written only inside the installation. The installation record stores the selected environment, and the checks before activation include the GPU part as described above.

Standard input files still use the CPU by default. Set `runtime.use_gpu: true` in the stage-00 input file to make stage 05 use the installed GPU environment; `runtime.gpu_device` or `runtime.gpu_devices` selects the devices, and the Julia thread count must be a multiple of the number of selected GPUs. The CASSCF calculations and the orbital and integral preparation run on the CPU, and the stage-05 subprocess keeps the selected Julia environment.
