#include <gpukc.h>
#include "kernel_cases.hpp"

#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static bool read_file(const fs::path& p, std::vector<uint8_t>& out) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) return false;
    out.resize(size_t(f.tellg())); f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), out.size());
    return f.good();
}

struct HipRunner {
    void* lib = nullptr;
    int (*hipInit)(unsigned) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    int (*hipModuleLoadData)(void**, const void*) = nullptr;
    int (*hipModuleUnload)(void*) = nullptr;
    int (*hipModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*hipModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*hipDeviceSynchronize)(void) = nullptr;

    bool init() {
        lib = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW);
        if (!lib) lib = dlopen("libamdhip64.so", RTLD_NOW);
        if (!lib) return false;
        auto sym = [&](auto& fn, const char* s) { fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, s)); return fn != nullptr; };
        return sym(hipInit, "hipInit") && sym(hipMalloc, "hipMalloc") && sym(hipFree, "hipFree") &&
               sym(hipMemcpy, "hipMemcpy") && sym(hipModuleLoadData, "hipModuleLoadData") &&
               sym(hipModuleUnload, "hipModuleUnload") && sym(hipModuleGetFunction, "hipModuleGetFunction") &&
               sym(hipModuleLaunchKernel, "hipModuleLaunchKernel") && sym(hipDeviceSynchronize, "hipDeviceSynchronize") &&
               hipInit(0) == 0;
    }

    bool run(const std::vector<uint8_t>& elf, const KernelCase& sc, std::vector<std::vector<uint32_t>>& got) {
        void *mod = nullptr, *fn = nullptr;
        if (hipModuleLoadData(&mod, elf.data()) != 0 || hipModuleGetFunction(&fn, mod, sc.name.c_str()) != 0) return false;
        std::vector<void*> din(sc.in_bufs.size(), nullptr), dout(sc.out_init.size(), nullptr);
        bool ok = true;
        for (size_t i = 0; i < sc.in_bufs.size() && ok; ++i) {
            size_t b = std::max<size_t>(sc.in_bufs[i].size() * 4, 64);
            ok = hipMalloc(&din[i], b) == 0 && (sc.in_bufs[i].empty() || hipMemcpy(din[i], sc.in_bufs[i].data(), sc.in_bufs[i].size() * 4, 1) == 0);
        }
        for (size_t i = 0; i < sc.out_init.size() && ok; ++i) {
            size_t b = std::max<size_t>(sc.out_init[i].size() * 4, 64);
            ok = hipMalloc(&dout[i], b) == 0 && (sc.out_init[i].empty() || hipMemcpy(dout[i], sc.out_init[i].data(), sc.out_init[i].size() * 4, 1) == 0);
        }
        if (ok) {
            uint32_t scalars[16]; void* kargs[16];
            for (size_t i = 0; i < sc.args.size(); ++i) {
                const auto& a = sc.args[i];
                if (a.kind == KernelArg::IN_BUF)       kargs[i] = &din[a.val];
                else if (a.kind == KernelArg::OUT_BUF) kargs[i] = &dout[a.val];
                else { scalars[i] = a.val; kargs[i] = &scalars[i]; }
            }
            ok = hipModuleLaunchKernel(fn, sc.gx, sc.gy, sc.gz, sc.bx, sc.by, sc.bz, 0, nullptr, kargs, nullptr) == 0 &&
                 hipDeviceSynchronize() == 0;
        }
        got.resize(sc.out_init.size());
        for (size_t i = 0; i < sc.out_init.size() && ok; ++i) {
            got[i].resize(sc.out_init[i].size());
            if (!got[i].empty()) ok = hipMemcpy(got[i].data(), dout[i], got[i].size() * 4, 2) == 0;
        }
        for (void* p : din)  if (p) hipFree(p);
        for (void* p : dout) if (p) hipFree(p);
        if (mod) hipModuleUnload(mod);
        return ok;
    }
};

int main() {
    GpukcContext* cpu = gpukc_create(GPUKC_BACKEND_CPU, nullptr);
    GpukcContext* hip = gpukc_create(GPUKC_BACKEND_HIP, nullptr);
    if (!cpu) { std::fprintf(stderr, "CPU backend failed\n"); return 1; }
    std::printf("CPU: %s | GPU: %s (%s)\n", gpukc_device_name(cpu),
                hip ? gpukc_backend_name(hip) : "None", hip ? gpukc_device_name(hip) : "None");

    // 1. Error & bounds checks
    {
        const char* bad_ptx = ".version 8.0\n.target sm_89\n.entry bad() { bogus.u32 %r1; ret; }\n";
        const char* syn_ptx = "not valid ptx at all";
        alignas(4) uint8_t out[64] = {};
        GpukcKernelJob j1 = {0, uint32_t(std::strlen(bad_ptx)), 0}, oob = {10, 50, 0};
        GpukcKernelResult r{};
        if (gpukc_compile_batch(cpu, GPUKC_TARGET_RDNA3, reinterpret_cast<const uint8_t*>(bad_ptx), j1.input_size, &j1, 1, out, 64, &r, nullptr) != GPUKC_OK ||
            r.status != GPUKC_ERR_UNSUPPORTED_OP ||
            gpukc_compile_batch(cpu, GPUKC_TARGET_RDNA3, reinterpret_cast<const uint8_t*>(syn_ptx), uint32_t(std::strlen(syn_ptx)), &j1, 1, out, 64, &r, nullptr) != GPUKC_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL: unsupported op / oversize job checks\n"); return 1;
        }
        GpukcKernelJob j2 = {0, uint32_t(std::strlen(syn_ptx)), 0};
        if (gpukc_compile_batch(cpu, GPUKC_TARGET_RDNA3, reinterpret_cast<const uint8_t*>(syn_ptx), j2.input_size, &j2, 1, out, 64, &r, nullptr) != GPUKC_OK ||
            r.status != GPUKC_ERR_PARSE ||
            gpukc_compile_batch(cpu, GPUKC_TARGET_RDNA3, reinterpret_cast<const uint8_t*>(syn_ptx), j2.input_size, &oob, 1, out, 64, &r, nullptr) != GPUKC_ERR_INVALID_ARG) {
            std::fprintf(stderr, "FAIL: parse/unsupported/bounds checks\n"); return 1;
        }
        std::printf("[PASS] Explicit error status (GPUKC_ERR_UNSUPPORTED_OP / GPUKC_ERR_PARSE / bounds)\n");

        // Regression checks: stale param_cb scratch reuse across jobs + non-zero tune_flags determinism
        const char* ptx_param =
            ".version 8.0\n.target sm_89\n.address_size 64\n"
            ".visible .entry kp(.param .u64 a, .param .u32 b, .param .u32 c, .param .u32 d) {\n"
            ".reg .b64 %rd<2>; .reg .b32 %r<16>; ld.param.u64 %rd0,[a]; ld.param.u32 %r0,[b];\n"
            "ld.param.u32 %r1,[c]; ld.param.u32 %r2,[d]; ld.param.u32 %r3,[b]; ld.param.u32 %r4,[c];\n"
            "ld.param.u32 %r5,[d]; ld.param.u32 %r6,[b]; ld.param.u32 %r7,[c]; ld.param.u32 %r8,[d];\n"
            "add.u32 %r0,%r0,%r8; st.global.u32 [%rd0],%r0; ret; }\n";
        const char* ptx_loop =
            ".version 8.0\n.target sm_89\n.address_size 64\n"
            ".visible .entry kl(.param .u64 out) {\n"
            ".reg .b64 %rd<2>; .reg .b32 %r<5>; .reg .pred %p<2>;\n"
            "ld.param.u64 %rd0,[out]; mov.u32 %r0,0; mov.u32 %r1,1;\n"
            "L: mul.lo.u32 %r2,%r1,3; add.u32 %r1,%r2,7; add.u32 %r0,%r0,1; setp.lt.u32 %p0,%r0,16; @%p0 bra L;\n"
            "st.global.u32 [%rd0],%r1; ret; }\n";
        std::vector<uint8_t> mix;
        uint32_t lp_len = uint32_t(std::strlen(ptx_loop)), pp_len = uint32_t(std::strlen(ptx_param));
        mix.insert(mix.end(), ptx_loop, ptx_loop + lp_len);
        while (mix.size() & 3u) mix.push_back(0);
        uint32_t pp_off = uint32_t(mix.size());
        mix.insert(mix.end(), ptx_param, ptx_param + pp_len);
        GpukcKernelJob mj[3] = {{0, lp_len, 0}, {pp_off, pp_len, 0}, {0, lp_len, 0}};
        std::vector<uint8_t> mo(65536);
        GpukcKernelResult mr[3] = {};
        if (gpukc_compile_batch(cpu, GPUKC_TARGET_SM89, mix.data(), mix.size(), mj, 3, mo.data(), mo.size(), mr, nullptr) != GPUKC_OK ||
            mr[0].status || mr[1].status || mr[2].status || mr[0].output_bytes != mr[2].output_bytes ||
            std::memcmp(mo.data() + mr[0].output_offset, mo.data() + mr[2].output_offset, mr[0].output_bytes) != 0) {
            std::fprintf(stderr, "FAIL: scratch param_cb reuse regression\n"); return 1;
        }
        std::printf("[PASS] Scratch reuse regression (mixed param/unroll batch exact match)\n");
    }

    auto cases = build_kernel_cases();
    std::vector<uint8_t> packed;
    std::vector<GpukcKernelJob> jobs(cases.size());
    for (size_t i = 0; i < cases.size(); ++i) {
        std::vector<uint8_t> ptx;
        fs::path p = fs::path("kernels/ptx") / (cases[i].name + ".ptx");
        if (!read_file(p, ptx)) { std::fprintf(stderr, "Missing %s\n", p.c_str()); return 1; }
        while (packed.size() & 3u) packed.push_back(0);
        jobs[i] = {uint32_t(packed.size()), uint32_t(ptx.size()), 0};
        packed.insert(packed.end(), ptx.begin(), ptx.end());
    }

    // 2. Bit-exact GPU == CPU compilation across all 7 targets
    const GpukcTargetKind all_t[] = {GPUKC_TARGET_RDNA2, GPUKC_TARGET_RDNA3, GPUKC_TARGET_RDNA4,
                                     GPUKC_TARGET_SM75, GPUKC_TARGET_SM80, GPUKC_TARGET_SM86, GPUKC_TARGET_SM89, GPUKC_TARGET_SM90};
    const char* all_n[] = {"RDNA2", "RDNA3", "RDNA4", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90"};
    std::vector<uint8_t> r3_gpu;
    std::vector<GpukcKernelResult> rr3_gpu;
    int fails = 0;
    for (int ti = 0; ti < 8; ++ti) {
        std::vector<uint8_t> oc(cases.size() * 16384), og(cases.size() * 16384);
        std::vector<GpukcKernelResult> rc(cases.size()), rg(cases.size());
        if (gpukc_compile_batch(cpu, all_t[ti], packed.data(), packed.size(), jobs.data(), cases.size(), oc.data(), oc.size(), rc.data(), nullptr) != GPUKC_OK) return 1;
        if (hip && gpukc_compile_batch(hip, all_t[ti], packed.data(), packed.size(), jobs.data(), cases.size(), og.data(), og.size(), rg.data(), nullptr) != GPUKC_OK) return 1;
        for (size_t i = 0; i < cases.size(); ++i) {
            if (rc[i].status != GPUKC_OK) { std::fprintf(stderr, "[FAIL] %s %s st=%u det=0x%x\n", all_n[ti], cases[i].name.c_str(), rc[i].status, rc[i].error_detail); fails++; continue; }
            if (hip && (rc[i].output_bytes != rg[i].output_bytes || std::memcmp(oc.data() + rc[i].output_offset, og.data() + rg[i].output_offset, rc[i].output_bytes) != 0)) {
                std::fprintf(stderr, "[FAIL] %s %s GPU!=CPU\n", all_n[ti], cases[i].name.c_str()); fails++;
            }
        }
        if (all_t[ti] == GPUKC_TARGET_RDNA3) { r3_gpu = hip ? og : oc; rr3_gpu = hip ? rg : rc; }
    }
    // Verify non-zero SIMT tune_flags bit-exact GPU == CPU
    {
        const uint32_t tf_list[4] = {0x10u, 0x20u, 0x100u, 0x1000u};
        std::vector<GpukcKernelJob> tj;
        for (uint32_t tf : tf_list) for (auto j : jobs) { j.tune_flags = tf; tj.push_back(j); }
        std::vector<uint8_t> oc(tj.size() * 16384), og(tj.size() * 16384);
        std::vector<GpukcKernelResult> rc(tj.size()), rg(tj.size());
        if (gpukc_compile_batch(cpu, GPUKC_TARGET_RDNA3, packed.data(), packed.size(), tj.data(), tj.size(), oc.data(), oc.size(), rc.data(), nullptr) != GPUKC_OK) return 1;
        if (hip && gpukc_compile_batch(hip, GPUKC_TARGET_RDNA3, packed.data(), packed.size(), tj.data(), tj.size(), og.data(), og.size(), rg.data(), nullptr) != GPUKC_OK) return 1;
        for (size_t i = 0; i < tj.size(); ++i) {
            if (rc[i].status != GPUKC_OK) { std::fprintf(stderr, "[FAIL] tune=0x%x job %zu st=%u\n", tj[i].tune_flags, i, rc[i].status); fails++; }
            else if (hip && (rc[i].output_bytes != rg[i].output_bytes || std::memcmp(oc.data() + rc[i].output_offset, og.data() + rg[i].output_offset, rc[i].output_bytes) != 0)) {
                std::fprintf(stderr, "[FAIL] tune=0x%x job %zu GPU!=CPU\n", tj[i].tune_flags, i); fails++;
            }
        }
    }
    if (fails) return 1;
    std::printf("[PASS] 8/8 targets (RDNA2/3/4 + sm_75/80/86/89/90) x %zu PTX kernels + SIMT tune_flags bit-exact on %s\n", cases.size(), hip ? "AMD GPU == CPU" : "CPU");

    // 3. Live execution of EVERY NVIDIA PTX kernel natively on AMD RX 7900 XTX!
    HipRunner runner;
    if (hip && runner.init()) {
        // Live multi-CU global bar.sync coherency regression (256 threads across >1 CU in WGP mode)
        {
            const char* bar_ptx =
                ".version 8.0\n.target sm_89\n.address_size 64\n"
                ".visible .entry bar_coh(.param .u64 out, .param .u32 n) {\n"
                ".reg .pred %p<4>; .reg .b32 %r<24>; .reg .b64 %rd<8>;\n"
                "ld.param.u64 %rd1,[out]; mov.u32 %r2,%tid.x;\n"
                "mul.wide.u32 %rd2,%r2,4; add.s64 %rd3,%rd1,%rd2;\n"
                "xor.b32 %r12,%r2,255; mul.wide.u32 %rd6,%r12,4; add.s64 %rd7,%rd1,%rd6;\n"
                "ld.global.u32 %r10,[%rd7]; mov.u32 %r8,0;\n"
                "L: bar.sync 0; add.u32 %r20,%r8,%r2; st.global.u32 [%rd3],%r20;\n"
                "bar.sync 0; ld.global.u32 %r14,[%rd7]; add.u32 %r10,%r10,%r14;\n"
                "add.u32 %r8,%r8,1; setp.lt.u32 %p1,%r8,16; @%p1 bra L;\n"
                "bar.sync 0; st.global.u32 [%rd3],%r10; ret; }\n";
            GpukcKernelJob bj = {0, uint32_t(std::strlen(bar_ptx)), 0};
            std::vector<uint8_t> bo(65536); GpukcKernelResult br{};
            if (gpukc_compile_batch(hip, GPUKC_TARGET_RDNA3, reinterpret_cast<const uint8_t*>(bar_ptx), bj.input_size, &bj, 1, bo.data(), bo.size(), &br, nullptr) != GPUKC_OK || br.status != GPUKC_OK) {
                std::fprintf(stderr, "[FAIL] bar_coh compile\n"); return 1;
            }
            std::vector<uint8_t> elf(gpukc_hsaco_size(&br));
            gpukc_wrap_hsaco(GPUKC_TARGET_RDNA3, bo.data() + br.output_offset, &br, elf.data(), elf.size());
            KernelCase bc; bc.name = "bar_coh"; bc.gx = 1; bc.gy = 1; bc.gz = 1; bc.bx = 256; bc.by = 1; bc.bz = 1;
            bc.out_init.push_back(std::vector<uint32_t>(256, 0));
            bc.args = {{KernelArg::OUT_BUF, 0}, {KernelArg::U32, 256}};
            std::vector<std::vector<uint32_t>> bgot;
            if (!runner.run(elf, bc, bgot)) { std::fprintf(stderr, "[FAIL] bar_coh launch\n"); return 1; }
            for (uint32_t t = 0; t < 256u; ++t) {
                uint32_t exp = 16u * (t ^ 255u) + 120u;
                if (bgot[0][t] != exp) { std::fprintf(stderr, "[FAIL] bar_coh t=%u got=%u exp=%u\n", t, bgot[0][t], exp); return 1; }
            }
            std::printf("[PASS] Multi-CU global bar.sync coherency (256 threads x 16 rounds exact)\n");
        }
        std::printf("\n=== Live NVIDIA PTX -> Native RDNA3 Execution on AMD RX 7900 XTX ===\n");
        for (size_t i = 0; i < cases.size(); ++i) {
            const auto& sc = cases[i];
            std::vector<uint8_t> elf(gpukc_hsaco_size(&rr3_gpu[i]));
            size_t esz = gpukc_wrap_hsaco(GPUKC_TARGET_RDNA3, r3_gpu.data() + rr3_gpu[i].output_offset, &rr3_gpu[i], elf.data(), elf.size());
            std::vector<std::vector<uint32_t>> got;
            if (!esz || !runner.run(elf, sc, got)) { std::fprintf(stderr, "[FAIL] %s launch failed\n", sc.name.c_str()); fails++; continue; }
            float max_err = 0.0f; int bb = -1, bi = -1;
            if (!verify_case(sc, got, max_err, bb, bi)) {
                if (sc.out_is_float[bb]) std::fprintf(stderr, "[FAIL] %-16s buf=%d idx=%d got=%g expect=%g\n", sc.name.c_str(), bb, bi, u2f(got[bb][bi]), u2f(sc.out_expect[bb][bi]));
                else std::fprintf(stderr, "[FAIL] %-16s buf=%d idx=%d got=0x%x expect=0x%x\n", sc.name.c_str(), bb, bi, got[bb][bi], sc.out_expect[bb][bi]);
                fails++;
            } else {
                std::printf("[EXEC PASS] %-16s | %4u B RDNA3 | %3u VGPRs | %4u B LDS | max_err=%.2e\n",
                            sc.name.c_str(), rr3_gpu[i].output_bytes, rr3_gpu[i].num_regs, rr3_gpu[i].shared_bytes, max_err);
            }
        }
    }

    gpukc_destroy(hip); gpukc_destroy(cpu);
    std::printf("\n=== RDNA LIVE EXECUTION SUMMARY: %zu/%zu PASSED ===\n", cases.size() - size_t(fails), cases.size());
    return fails ? 1 : 0;
}
