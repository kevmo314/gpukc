#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum { GPUKC_BACKEND_AUTO = 0, GPUKC_BACKEND_HIP = 1, GPUKC_BACKEND_CUDA = 2, GPUKC_BACKEND_CPU = 3 } GpukcBackendKind;

typedef enum {
    GPUKC_TARGET_RDNA2 = 0, // AMD gfx1030 (RX 6000)
    GPUKC_TARGET_RDNA3 = 1, // AMD gfx1100 (RX 7000)
    GPUKC_TARGET_RDNA4 = 2, // AMD gfx1200 (RX 9000)
    GPUKC_TARGET_SM75  = 3, // NVIDIA Turing (RTX 20)
    GPUKC_TARGET_SM80  = 4, // NVIDIA Ampere (A100)
    GPUKC_TARGET_SM86  = 5, // NVIDIA Ampere (RTX 30)
    GPUKC_TARGET_SM89  = 6, // NVIDIA Ada Lovelace (RTX 40)
    GPUKC_TARGET_SM90  = 7, // NVIDIA Hopper (H100/GH200)
} GpukcTargetKind;

typedef enum {
    GPUKC_OK = 0,
    GPUKC_ERR_INVALID_ARG = 1,
    GPUKC_ERR_PARSE = 2,
    GPUKC_ERR_UNSUPPORTED_OP = 3,
    GPUKC_ERR_OUT_OF_SCRATCH = 4,
    GPUKC_ERR_OUTPUT_TOO_SMALL = 5,
    GPUKC_ERR_GPU_RUNTIME = 6,
} GpukcStatus;

#define GPUKC_MAX_PARAMS 32

// tune_flags (0 = default; 32-bit SIMT search bitfield):
//   [1:0]   sched mode (0=def, 1=load-boost, 2=no-param-boost, 3=off)
//   [3:2]   inflight load throttle level (0..3)
//   [6:4]   unroll factor override (0=def, 1=1x, 2=2x, 3=4x, 4=8x)
//   [8:7]   SASS yield threshold (0..3); bit 8: RDNA delay-pack off
//   [10:9]  reg policy (0=def, 1=no-bank/pingpong, 2=no-coal/full-ren, 3=force-coal)
//   [11]    flip terminator-predicate pinning
//   [12]    disable VOPD (RDNA) / reuse bits (SASS)
//   [14:13] SASS HGMMA non-commit stall (0=1, 1=4, 2=2, 3=6)
//   [16:15],[27] SASS sm_90 LDG cache hint (0=def,1=LTC256B,2=EF+256B,3=NA+256B,4=LTC128B,5=EF+128B,6=NA,7=EL+256B)
//   [18:17] SASS write-barrier policy (0=rr, 1=pair, 2=stick, 3=solo0+rr)
//   [20:19] SASS LDG/STS initial stall (0=2/2, 1=3/2, 2=4/4, 3=2/4)
//   [22:21] SASS WGMMA sched boost (0=10, 1=25, 2=22, 3=0)
//   [23]    SASS disable HGMMA accumulator alternation
//   [24]    SASS split LDG/STS read barriers
//   [25]    SASS disable 64-bit IADD3 carry-predicate batching
//   [26]    SASS enable 32-bit loop-local re-def splitting
//   [28]    SASS yield hint on LDG/STS/HGMMA
typedef struct { uint32_t input_offset, input_size, tune_flags; } GpukcKernelJob;

typedef struct { uint16_t offset, size; uint8_t is_ptr, pad; } GpukcParamInfo;

typedef struct {
    uint32_t       status, output_offset, output_bytes;
    uint32_t       num_instructions, num_regs, shared_bytes, num_barriers, error_detail;
    uint16_t       param_bytes, max_ntid_x, max_ntid_y, max_ntid_z, mbar_count;
    uint8_t        num_params, flags;
    GpukcParamInfo params[GPUKC_MAX_PARAMS];
    char           entry_name[64];
} GpukcKernelResult;

typedef struct {
    double   upload_ms, kernel_ms, download_ms, total_ms;
    uint32_t succeeded, failed, block_size, active_workers, output_bytes_total;
} GpukcBatchStats;

typedef struct GpukcContext GpukcContext;

GpukcContext* gpukc_create(GpukcBackendKind backend, const char* kernel_path);
void          gpukc_destroy(GpukcContext* ctx);
const char*   gpukc_backend_name(const GpukcContext* ctx);
const char*   gpukc_device_name(const GpukcContext* ctx);
void*         gpukc_alloc_pinned(GpukcContext* ctx, size_t bytes);
void          gpukc_free_pinned(GpukcContext* ctx, void* ptr);

GpukcStatus gpukc_compile_batch(
    GpukcContext* ctx, GpukcTargetKind target,
    const uint8_t* packed_ptx, size_t packed_ptx_bytes,
    const GpukcKernelJob* jobs, uint32_t num_jobs,
    uint8_t* packed_out, size_t packed_out_cap_bytes,
    GpukcKernelResult* results_out, GpukcBatchStats* stats_out);

size_t gpukc_hsaco_size(const GpukcKernelResult* res);
size_t gpukc_wrap_hsaco(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res, uint8_t* out_elf, size_t out_cap);
size_t gpukc_cubin_size(const GpukcKernelResult* res);
size_t gpukc_wrap_cubin(GpukcTargetKind target, const uint8_t* sass_code, const GpukcKernelResult* res, uint8_t* out_elf, size_t out_cap);

#ifdef __cplusplus
}
#endif
