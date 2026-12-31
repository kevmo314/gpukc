#include "pipeline.hpp"

extern "C" KERNEL void gpukc_compile_batch_kernel(
    const uint8_t*        packed_ptx,
    const GpukcKernelJob* jobs,
    uint32_t              num_jobs,
    uint32_t              target,
    uint8_t*              packed_out,
    uint32_t              packed_out_cap,
    uint64_t*             out_cursor,
    GpukcKernelResult*    results_out,
    gpukc::Scratch*       scratch_pool,
    uint32_t              num_workers)
{
    uint32_t tid = gpukc::gpu_tid();
    if (tid >= num_workers) return;
    gpukc::Scratch& sc = scratch_pool[tid];
    for (uint32_t j = tid; j < num_jobs; j += num_workers)
        sc.compile_one(packed_ptx, jobs[j], target, packed_out, packed_out_cap, out_cursor, results_out[j]);
}
