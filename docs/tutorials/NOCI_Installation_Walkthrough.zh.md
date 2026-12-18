# 安装 NOCI.jl

[English](NOCI_Installation_Walkthrough.md)

本版本支持 Linux x86_64（glibc 2.28 及以上），使用 Julia 1.12.6。默认安装 CPU 版的 NOCI 和 OpenMolcas4NOCI 26.06.2；需要 CUDA 时加 `--withgpu`。只安装 CPU 版时完全不涉及 CUDA。

## 获取源码并查看安装计划

解压选定的源码包，在源码根目录运行包内自带的安装器。解压之前请核对源码包的 SHA-256。`Install/install.sh`、`Install/release.toml` 和支持文件必须来自同一个源码版本。安装器需要 Bash、curl、tar、gzip、sha256sum、realpath 和 flock，`noci-prepare` 还需要 Python 3。`Project.toml` 定义 NOCI 的版本，`OpenMolcasCompatibility.toml` 列出接受的后端版本。

```bash
bash Install/install.sh --plan
bash Install/install.sh --plan --withgpu
```

`--plan` 只打印将使用的路径和组件，文件和软件都保持原样。CPU 环境总是包含在内，无需单独的选项。

## 安装

```bash
bash Install/install.sh --execute --prefix "$HOME/bin/NOCI.jl"
# 需要可选的 GPU 环境时：
bash Install/install.sh --execute --prefix "$HOME/bin/NOCI.jl" --withgpu
```

对一个安装位置，在两条命令中选择一条执行。用 `--julia /path/to/julia` 指定已有的 Julia 1.12.6，显式指定的版本不兼容时安装器会拒绝。不指定时，安装器使用 PATH 中版本兼容的 Julia，或者下载固定版本的官方压缩包并核对 SHA-256。`--source-dir /path/to/source` 指定产品源码的位置，`--manifest /path/to/release.toml` 指定配套的安装配置。`--no-activate` 让安装成功后仍保持原来使用的版本。已经存在的版本目录保持原样，安装器拒绝往其中安装；另外安装一份时请换一个前缀。

安装器先检查所选环境（CPU 或 GPU）的直接依赖，包括 `noci-prepare` 需要的 YAML，然后复制产品文件，按 `Manifest.toml` 锁定的版本实例化 Julia 环境，并用一个独立的 micromamba 可执行文件安装校验和固定的原生依赖包。Julia 环境使用安装目录自己的 depot 和项目，与账户默认的 Julia 环境分开；实例化过程保持依赖版本，`Project.toml` 和 `Manifest.toml` 也保持原样。OpenMolcas 程序和它的原生依赖分别安装在各自的前缀下，已经装好且版本兼容的原生依赖前缀可以复用。

启用之前，安装器检查后端程序的版本和动态库的链接，并用一个 H2 的串行小算例测试 CD 和 RICD 的导出；指定 GPU 安装时，还检查 CUDA 扩展和一次 Float64 设备运算。全部通过之后才写入完整的安装记录。

## 安装后的目录和命令

```text
~/bin/NOCI.jl/
  v26.10.0/                   产品文件和 noci-prepare
    optional/gpu/             可选的 GPU 环境及其依赖锁定文件
    bin/noci-environment.sh   生成的版本环境脚本
  noci -> v26.10.0            当前使用的版本
  bin/noci                    选择版本的入口
  bin/noci-prepare            noci-prepare 的分发入口
  OpenMolcas4NOCI/
    v26.06.2-<identity>/       OpenMolcas 程序的安装前缀
    dependencies/<identity>/  原生依赖的安装前缀
  Julia/
    julia-1.12.6/             需要时下载
    depot/                    安装器管理的包和缓存
  installation/
    records/v26.10.0.toml     安装记录
    downloads/                已校验的下载缓存
```

```bash
"$HOME/bin/NOCI.jl/bin/noci" --list
"$HOME/bin/NOCI.jl/bin/noci" --use v26.10.0
"$HOME/bin/NOCI.jl/bin/noci" --version
source "$HOME/bin/NOCI.jl/v26.10.0/bin/noci-environment.sh"
noci-prepare help
```

环境脚本 `noci-environment.sh` 设置这个版本的 Julia、项目、depot 和 `noci-prepare`。使用后端功能时会检查后端是否兼容；如果已经有兼容的积分数据，计算不调用后端。软件包的安装和依赖解析都留在计算之外。接下来请阅读[准备与运行指南](AHPC_NOCI_Preparation_and_Run.zh.md)。

## 可选的 GPU 环境

默认安装 CPU 版的 NOCI 和 OpenMolcas4NOCI，不安装 CUDA。加 `--withgpu` 才安装单独锁定依赖的 GPU 环境，其中包括 CUDA.jl 5.11.0 和 `noci-prepare` 的依赖（包括 YAML）。

```bash
bash Install/install.sh --execute --withgpu
bash Install/install.sh --execute --withgpu --cuda-runtime 12.8
```

不带 `--execute` 时，安装器只打印计划。`--cuda-runtime` 是可选参数，必须与 `--withgpu` 一起使用；所选的 runtime 需要与 NVIDIA 设备和驱动兼容。CPU 和 GPU 环境各自声明所需的依赖，都不从账户默认的 Julia 环境加载包。与机器有关的 CUDA 偏好只写入安装目录。安装记录保存所选的环境；启用之前的检查同样包括 GPU 部分。

标准输入文件默认仍使用 CPU。在阶段 00 的输入文件中设置 `runtime.use_gpu: true`，阶段 05 才使用已安装的 GPU 环境；`runtime.gpu_device` 或 `runtime.gpu_devices` 选择设备，Julia 线程数必须是所选 GPU 数的整数倍。CASSCF 计算、轨道和积分的准备都在 CPU 上进行，阶段 05 的子进程沿用所选的 Julia 环境。
