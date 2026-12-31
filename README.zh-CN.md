# gpukc

[English](README.md) | [简体中文](README.zh-CN.md)

基于 GPU 的批量 PTX 到原生指令集（ISA）内核编译器（约 5,800 行代码，Apache-2.0 协议，宿主程序零外部依赖）。可在 AMD（ROCm HIP）或 NVIDIA（CUDA）GPU 上并行将数千个 NVIDIA PTX 计算内核（以及 SIMT 锁步 `tune_flags` 参数化变体）直接编译为**原生硬件二进制机器码**——支持 **NVIDIA Turing/Ampere/Ada/Hopper SASS (`sm_75`/`sm_80`/`sm_86`/`sm_89`/`sm_90`)** 动态 `.cubin` ELF 封装（零 `ptxas`、零驱动 JIT），以及 **AMD RDNA2/3/4 (`gfx1030`/`gfx1100`/`gfx1200`)** 动态 `.hsaco` ELF 封装——使同一份 NVIDIA PTX 内核无需修改即可在 NVIDIA 与 AMD GPU 上原生运行。

![端到端性能基准测试](docs/benchmark.svg)

## 编译

```bash
# 自动检测 ROCm（构建 .hsaco 编译内核）与/或 CUDA（构建 .cubin 编译内核）；宿主程序无外部依赖
make

# 如需指定 GPU 编译内核架构
make AMD_ARCH=gfx1100 CUDA_ARCH=sm_89   # Hopper H100/GH200 可使用 CUDA_ARCH=sm_90
```

## 使用方法

```bash
# 将 NVIDIA PTX 内核直接编译为可执行的 AMD RDNA3 .hsaco 或 NVIDIA sm_89/sm_90 .cubin ELF
./build/gpukc --target rdna3 --hsaco kernels/ptx/tiled_matmul.ptx -o out.hsaco
./build/gpukc --target sm89  --cubin kernels/ptx/tiled_matmul.ptx -o out.cubin
./build/gpukc --target sm90  --cubin kernels/ptx/tiled_matmul.ptx -o out_h100.cubin

# 批量编译目录中的所有 PTX 内核为任意目标原生指令集
# 目标架构：rdna2 (gfx1030), rdna3 (gfx1100), rdna4 (gfx1200), sm75, sm80, sm86, sm89, sm90
./build/gpukc --target rdna3 kernels/ptx -o out_rdna3/
./build/gpukc --target sm90  kernels/ptx -o out_sm90/

# 手动指定后端（默认 auto：HIP -> CUDA -> CPU）
./build/gpukc --backend hip  --target rdna3 --repeat 512 kernels/ptx
./build/gpukc --backend cuda --target sm89  --repeat 512 kernels/ptx
./build/gpukc --backend cpu  --target sm75  kernels/ptx
```

### 测试与基准测试

```bash
make test                                                                      # 8/8 目标架构校验 + 16/16 RX 7900 XTX RDNA3 实机执行测试
make test-sass                                                                 # 5/5 SASS 目标校验 + 16/16 H100 (sm_90) / RTX 4090 (sm_89) / RTX 2070 SUPER (sm_75) 实机执行测试
make bench                                                                     # 端到端批量编译吞吐测试（256..16,384 内核，RDNA3 & SASS）
make build/ref_amdclang.hsaco build/bench_rdna_eff && ./build/bench_rdna_eff   # 生成的 RDNA3 指令执行性能 vs amdclang++ -O3
make build/bench_sass_eff && ./build/bench_sass_eff                            # 生成的 SASS (sm_89/sm_90) 指令执行性能 vs ptxas -O3
```

## 生成指令执行性能

`gpukc` 生成的原生硬件机器码相对于 `amdclang++ -O3`（RDNA3）与 `ptxas -O3`（SASS `sm_89` / `sm_90`）的执行速度（越高越好，100% = 持平）：

![生成指令执行性能（越高越好）](docs/efficiency.svg)

## 硬件验证结果

- **内置 PTX 计算内核测试集**（[`kernels/cu/`](kernels/cu/) -> [`kernels/ptx/`](kernels/ptx/)，由 `nvcc -O2 -ptx -arch=sm_89` 生成）：**16/16 全部通过** **AMD RX 7900 XTX**（`gfx1100` `.hsaco`）、**NVIDIA GH200 H100**（`sm_90` 原生 `.cubin`，零 `ptxas` / 零驱动 JIT）、**NVIDIA RTX 4090**（`sm_89` 原生 `.cubin`，零 `ptxas` / 零驱动 JIT）以及 **NVIDIA RTX 2070 SUPER**（`sm_75` 原生 `.cubin`，零 `ptxas` / 零驱动 JIT）实机数值校验。
  - `vec_add`, `saxpy`, `fma_chain`, `mandelbrot`, `branch_select`, `bitops_hash`, `atomic_hist`, `atomic_cas`, `shared_reduce`, `tiled_matmul`, `trig_math`, `warp_shfl`, `conv1d_2d_grid`, `prefix_scan`, `nbody_step`, `softmax_row`。
- **NVIDIA `cuda-samples` 兼容性验证**：覆盖 69 个官方 [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) 项目，成功编译 **235/675** 个 `sm_89` 内核（**235/235** 通过 `nvdisasm -c` 校验）与 **236/675** 个 `rdna3` 内核；**31/31** 个 RTX 4090 实机差分执行测试（含 `BlackScholes`、`dct8x8`、`matrixMul`、`transpose`、`histogram256`、`scan`、`sortingNetworks`、`scalarProd`、`quasirandomGenerator`、`alignedTypes`、`vectorAdd` 等）结果与 `ptxas -O3` 完全一致，零静默错误编译。
- **跨后端逐比特一致**：全部 **8 个目标架构**（`gfx1030`, `gfx1100`, `gfx1200`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`）x **16 个内核** 在 AMD GPU、NVIDIA GPU 与宿主 CPU 上编译输出完全逐比特一致。
- **差分模糊测试与反汇编验证**：**1,797/1,797** 次随机 PTX 模糊测试（599 个结构化随机程序 × 3 组 `tune_flags`）在 RX 7900 XTX 实机执行零偏差，并通过跨 CU `bar.sync` 内存一致性及缓冲复用回归测试；全部 8 个目标架构 **16/16** 反汇编零错误（`llvm-objdump -d` 验证 `gfx1030`/`gfx1100`/`gfx1200`，`nvdisasm -c` 验证 `sm_75`/`sm_80`/`sm_86`/`sm_89`/`sm_90`，零非法指令、零 WAR 冒险）。
- **显式错误返回**：遇到不支持的 PTX 指令、修饰符、舍入模式、语法错误或缓冲区超限时显式返回错误码（`GPUKC_ERR_UNSUPPORTED_OP`、`GPUKC_ERR_PARSE`、`GPUKC_ERR_OUT_OF_SCRATCH`），绝不静默丢弃指令。

## 许可证

[Apache-2.0](LICENSE)
