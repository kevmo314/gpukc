#pragma once
#include "emit_rdna.hpp"
#include "emit_sass.hpp"

namespace gpukc {

static constexpr uint32_t AUTO_TMP_CAP = 131072;

struct Scratch {
    PtxIr ir;
    union { RdnaEmitter rdna; SassEmitter sass; };
    alignas(8) uint8_t tmp_out[AUTO_TMP_CAP];

    HD GpukcStatus compile_one(const uint8_t* in_buf, const GpukcKernelJob& job,
                               uint32_t target, uint8_t* out_buf, uint32_t out_buf_cap,
                               uint64_t* out_cursor, GpukcKernelResult& res) {
        mem_zero(&res, sizeof(res));
        if (!job.input_size) { res.status = GPUKC_ERR_INVALID_ARG; return GPUKC_ERR_INVALID_ARG; }

        GpukcStatus st = ir.parse(in_buf + job.input_offset, job.input_size, target, job.tune_flags);
        if (st != GPUKC_OK) { res.status = st; res.error_detail = ir.err_det; return st; }

        uint32_t out_len = 0, final_off = 0;
        st = (target <= GPUKC_TARGET_RDNA4) ? rdna.emit(ir, target, tmp_out, AUTO_TMP_CAP, out_len)
                                            : sass.emit(ir, target, tmp_out, AUTO_TMP_CAP, out_len);
        if (st == GPUKC_OK) {
            uint32_t align = (target <= GPUKC_TARGET_RDNA4) ? 4u : 16u;
            uint32_t reserve = (out_len + align - 1u) & ~(align - 1u);
            uint64_t off = gpu_atomic_add64(out_cursor, uint64_t(reserve));
            if (off > out_buf_cap || reserve > out_buf_cap - off) st = GPUKC_ERR_OUTPUT_TOO_SMALL;
            else {
                final_off = uint32_t(off);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(tmp_out);
                uint32_t* d32 = reinterpret_cast<uint32_t*>(out_buf + final_off);
                for (uint32_t i = 0, nw = out_len >> 2; i < nw; ++i) d32[i] = s32[i];
            }
        }
        res.status = uint32_t(st);
        res.output_offset = (st == GPUKC_OK) ? final_off : 0u;
        res.output_bytes  = (st == GPUKC_OK) ? out_len : 0u;
        res.num_instructions = ir.ninst;
        res.num_regs = ir.max_reg;
        res.shared_bytes = ir.shared_bytes;
        res.num_barriers = ir.num_barriers;
        res.error_detail = (st == GPUKC_OK) ? 0u : ir.err_det;
        res.param_bytes = ir.param_bytes;
        res.max_ntid_x = ir.max_ntid_x;
        res.max_ntid_y = ir.max_ntid_y;
        res.max_ntid_z = ir.max_ntid_z;
        res.mbar_count = ir.mbar_count;
        res.num_params = ir.num_params;
        res.flags = uint8_t((ir.has_wgmma ? 1u : 0u) | (ir.has_tma ? 2u : 0u) | (ir.has_reg_reconfig ? 4u : 0u) | (ir.is_reqntid ? 8u : 0u));
        for (uint32_t i = 0; i < ir.num_params && i < GPUKC_MAX_PARAMS; ++i) res.params[i] = ir.params[i];
        for (uint32_t i = 0; i < 64; ++i) res.entry_name[i] = ir.entry_name[i];
        return st;
    }
};

} // namespace gpukc
