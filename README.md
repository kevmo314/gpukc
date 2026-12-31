# gpukc

[English](README.md) | [简体中文](README.zh-CN.md)

GPU-accelerated bulk PTX-to-native-ISA kernel compiler (~5,800 LOC, Apache-2.0, zero external host dependencies). Compiles thousands of NVIDIA PTX compute kernels (or SIMT-coherent `tune_flags` parameter sweeps) in parallel on AMD (ROCm HIP) or NVIDIA (CUDA) GPUs directly to **native binary hardware machine code** — **NVIDIA Turing/Ampere/Ada/Hopper SASS (`sm_75`/`sm_80`/`sm_86`/`sm_89`/`sm_90`)** with dynamic `.cubin` ELF wrappers (zero `ptxas`, zero driver JIT), or **AMD RDNA2/3/4 (`gfx1030`/`gfx1100`/`gfx1200`)** with dynamic `.hsaco` ELF wrappers — running unmodified NVIDIA PTX kernels natively on both NVIDIA and AMD GPUs.

![End-to-End Benchmark](docs/benchmark.svg)

## Build

```bash
# Auto-detects ROCm (builds .hsaco kernel) and/or CUDA (builds .cubin kernel); host gpukc has zero deps
make

# Override GPU compiler kernel architecture if needed
make AMD_ARCH=gfx1100 CUDA_ARCH=sm_89   # or CUDA_ARCH=sm_90 on Hopper H100/GH200
```

## Usage

```bash
# Compile an NVIDIA PTX kernel directly to executable AMD RDNA3 .hsaco or NVIDIA sm_89/sm_90 .cubin ELF
./build/gpukc --target rdna3 --hsaco kernels/ptx/tiled_matmul.ptx -o out.hsaco
./build/gpukc --target sm89  --cubin kernels/ptx/tiled_matmul.ptx -o out.cubin
./build/gpukc --target sm90  --cubin kernels/ptx/tiled_matmul.ptx -o out_h100.cubin

# Bulk-compile a directory of PTX kernels to any supported native architecture
# Targets: rdna2 (gfx1030), rdna3 (gfx1100), rdna4 (gfx1200), sm75, sm80, sm86, sm89, sm90
./build/gpukc --target rdna3 kernels/ptx -o out_rdna3/
./build/gpukc --target sm90  kernels/ptx -o out_sm90/

# Select backend explicitly (default: auto -> HIP -> CUDA -> CPU)
./build/gpukc --backend hip  --target rdna3 --repeat 512 kernels/ptx
./build/gpukc --backend cuda --target sm89  --repeat 512 kernels/ptx
./build/gpukc --backend cpu  --target sm75  kernels/ptx
```

### Tests & Benchmarks

```bash
make test                                                                      # 8/8 targets bit-exact + 16/16 live RX 7900 XTX RDNA3 execution
make test-sass                                                                 # 5/5 SASS targets bit-exact + 16/16 live H100 (sm_90) / RTX 4090 (sm_89) / RTX 2070 SUPER (sm_75) execution
make bench                                                                     # End-to-end bulk throughput (256..16,384 kernels, RDNA3 & SASS)
make build/ref_amdclang.hsaco build/bench_rdna_eff && ./build/bench_rdna_eff   # Emitted RDNA3 runtime vs amdclang++ -O3
make build/bench_sass_eff && ./build/bench_sass_eff                            # Emitted SASS (sm_89/sm_90) runtime vs ptxas -O3
```

## Emitted ISA Performance

Execution speed of `gpukc`-emitted native machine code relative to `amdclang++ -O3` (RDNA3) and `ptxas -O3` (SASS `sm_89` / `sm_90`) — higher is better, 100% = parity:

![Emitted ISA Performance (higher is better)](docs/efficiency.svg)

## Hardware Verification

- **Bundled PTX compute suite** ([`kernels/cu/`](kernels/cu/) -> [`kernels/ptx/`](kernels/ptx/), generated via `nvcc -O2 -ptx -arch=sm_89`): **16/16 passed** live hardware execution against CPU reference on **AMD RX 7900 XTX** (`gfx1100` `.hsaco`), **NVIDIA GH200 H100** (`sm_90` direct `.cubin`, zero `ptxas` / zero driver JIT), **NVIDIA RTX 4090** (`sm_89` direct `.cubin`, zero `ptxas` / zero driver JIT), and **NVIDIA RTX 2070 SUPER** (`sm_75` direct `.cubin`, zero `ptxas` / zero driver JIT).
  - `vec_add`, `saxpy`, `fma_chain`, `mandelbrot`, `branch_select`, `bitops_hash`, `atomic_hist`, `atomic_cas`, `shared_reduce`, `tiled_matmul`, `trig_math`, `warp_shfl`, `conv1d_2d_grid`, `prefix_scan`, `nbody_step`, `softmax_row`.
- **NVIDIA `cuda-samples` integration**: Compiled **235/675** `sm_89` kernels (**235/235** `nvdisasm -c` clean) and **236/675** `rdna3` kernels across 69 official [`NVIDIA/cuda-samples`](https://github.com/NVIDIA/cuda-samples) projects; **31/31** live RTX 4090 differential execution tests (`BlackScholes`, `dct8x8`, `matrixMul`, `transpose`, `histogram256`, `scan`, `sortingNetworks`, `scalarProd`, `quasirandomGenerator`, `alignedTypes`, `vectorAdd`, etc.) matched `ptxas -O3` reference outputs with zero silent miscompiles.
- **Bit-exact cross-backend compilation**: **8/8 targets** (`gfx1030`, `gfx1100`, `gfx1200`, `sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_90`) x **16 kernels** compile bit-identical on AMD GPU, NVIDIA GPU, and Host CPU.
- **Differential fuzzing & disassembly**: **1,797/1,797** randomized PTX fuzzing runs (599 structured programs × 3 `tune_flags` configurations) passed live on RX 7900 XTX with zero mismatches, plus multi-CU `bar.sync` coherency and scratch-reuse regressions; **16/16** clean disassembly across all 8 targets (`llvm-objdump -d` on `gfx1030`/`gfx1100`/`gfx1200` and `nvdisasm -c` on `sm_75`/`sm_80`/`sm_86`/`sm_89`/`sm_90`, zero invalid instructions and zero WAR hazards).
- **Explicit error handling**: Unsupported PTX instructions, modifiers, rounding modes, parse errors, or scratch overflow return explicit error codes (`GPUKC_ERR_UNSUPPORTED_OP`, `GPUKC_ERR_PARSE`, `GPUKC_ERR_OUT_OF_SCRATCH`) rather than silently dropping instructions.

## License

[Apache-2.0](LICENSE)
