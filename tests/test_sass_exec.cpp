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

struct CudaApi {
    void* lib = nullptr;
    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDeviceGetName)(char*, int, int) = nullptr;
    int (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleUnload)(void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
    int (*cuLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*cuCtxSynchronize)(void) = nullptr;

    bool init() {
        for (const char* p : {"libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1"})
            if ((lib = dlopen(p, RTLD_NOW))) break;
        if (!lib) return false;
        auto s = [&](auto& f, const char* a, const char* b = nullptr) {
            f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, a));
            if (!f && b) f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, b));
            return f != nullptr;
        };
        return s(cuInit, "cuInit") && s(cuDeviceGetCount, "cuDeviceGetCount") && s(cuDeviceGet, "cuDeviceGet") &&
               s(cuDeviceGetName, "cuDeviceGetName") && s(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
               s(cuDevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain") &&
               s(cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") &&
               s(cuCtxSetCurrent, "cuCtxSetCurrent") && s(cuModuleLoadData, "cuModuleLoadData") &&
               s(cuModuleUnload, "cuModuleUnload") && s(cuModuleGetFunction, "cuModuleGetFunction") &&
               s(cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") && s(cuMemFree, "cuMemFree_v2", "cuMemFree") &&
               s(cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") && s(cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") &&
               s(cuLaunchKernel, "cuLaunchKernel") && s(cuCtxSynchronize, "cuCtxSynchronize") && cuInit(0) == 0;
    }

    bool run(const std::vector<uint8_t>& cubin, const KernelCase& sc, std::vector<std::vector<uint32_t>>& got) {
        void *mod = nullptr, *fn = nullptr;
        int e1 = cuModuleLoadData(&mod, cubin.data());
        int e2 = (e1 == 0) ? cuModuleGetFunction(&fn, mod, sc.name.c_str()) : -1;
        if (e1 != 0 || e2 != 0) { std::fprintf(stderr, "  [err] %s load=%d getfn=%d\n", sc.name.c_str(), e1, e2); return false; }
        std::vector<uint64_t> din(sc.in_bufs.size(), 0), dout(sc.out_init.size(), 0);
        bool ok = true;
        for (size_t i = 0; i < sc.in_bufs.size() && ok; ++i) {
            size_t b = std::max<size_t>(sc.in_bufs[i].size() * 4, 64);
            ok = cuMemAlloc(&din[i], b) == 0 && (sc.in_bufs[i].empty() || cuMemcpyHtoD(din[i], sc.in_bufs[i].data(), sc.in_bufs[i].size() * 4) == 0);
        }
        for (size_t i = 0; i < sc.out_init.size() && ok; ++i) {
            size_t b = std::max<size_t>(sc.out_init[i].size() * 4, 64);
            ok = cuMemAlloc(&dout[i], b) == 0 && (sc.out_init[i].empty() || cuMemcpyHtoD(dout[i], sc.out_init[i].data(), sc.out_init[i].size() * 4) == 0);
        }
        if (ok) {
            uint32_t scalars[16]; void* kargs[16];
            for (size_t i = 0; i < sc.args.size(); ++i) {
                const auto& a = sc.args[i];
                if (a.kind == KernelArg::IN_BUF)       kargs[i] = &din[a.val];
                else if (a.kind == KernelArg::OUT_BUF) kargs[i] = &dout[a.val];
                else { scalars[i] = a.val; kargs[i] = &scalars[i]; }
            }
            int e3 = cuLaunchKernel(fn, sc.gx, sc.gy, sc.gz, sc.bx, sc.by, sc.bz, 0, nullptr, kargs, nullptr);
            int e4 = (e3 == 0) ? cuCtxSynchronize() : -1;
            if (e3 != 0 || e4 != 0) { std::fprintf(stderr, "  [err] %s launch=%d sync=%d\n", sc.name.c_str(), e3, e4); ok = false; }
        }
        got.resize(sc.out_init.size());
        for (size_t i = 0; i < sc.out_init.size() && ok; ++i) {
            got[i].resize(sc.out_init[i].size());
            if (!got[i].empty()) ok = cuMemcpyDtoH(got[i].data(), dout[i], got[i].size() * 4) == 0;
        }
        for (uint64_t p : din)  if (p) cuMemFree(p);
        for (uint64_t p : dout) if (p) cuMemFree(p);
        if (mod) cuModuleUnload(mod);
        return ok;
    }
};

static bool sm_to_target(int sm, GpukcTargetKind& out) {
    if (sm == 75) { out = GPUKC_TARGET_SM75; return true; }
    if (sm == 80) { out = GPUKC_TARGET_SM80; return true; }
    if (sm == 86) { out = GPUKC_TARGET_SM86; return true; }
    if (sm == 89) { out = GPUKC_TARGET_SM89; return true; }
    if (sm == 90) { out = GPUKC_TARGET_SM90; return true; }
    return false;
}

int main() {
    GpukcContext* cpu = gpukc_create(GPUKC_BACKEND_CPU, nullptr);
    GpukcContext* cuda = gpukc_create(GPUKC_BACKEND_CUDA, nullptr);
    if (!cpu) { std::fprintf(stderr, "CPU backend failed\n"); return 1; }
    std::printf("CPU: %s | GPU: %s (%s)\n", gpukc_device_name(cpu),
                cuda ? gpukc_backend_name(cuda) : "None", cuda ? gpukc_device_name(cuda) : "None");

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

    int fails = 0;
    const GpukcTargetKind targets[] = {GPUKC_TARGET_SM75, GPUKC_TARGET_SM80, GPUKC_TARGET_SM86, GPUKC_TARGET_SM89, GPUKC_TARGET_SM90};
    for (GpukcTargetKind t : targets) {
        std::vector<uint8_t> oc(cases.size() * 16384), og(cases.size() * 16384);
        std::vector<GpukcKernelResult> rc(cases.size()), rg(cases.size());
        if (gpukc_compile_batch(cpu, t, packed.data(), packed.size(), jobs.data(), cases.size(), oc.data(), oc.size(), rc.data(), nullptr) != GPUKC_OK) return 1;
        if (cuda && gpukc_compile_batch(cuda, t, packed.data(), packed.size(), jobs.data(), cases.size(), og.data(), og.size(), rg.data(), nullptr) != GPUKC_OK) return 1;
        for (size_t i = 0; i < cases.size(); ++i) {
            if (rc[i].status != GPUKC_OK) { std::fprintf(stderr, "[FAIL] target=%d %s st=%u\n", int(t), cases[i].name.c_str(), rc[i].status); fails++; }
            else if (cuda && (rc[i].output_bytes != rg[i].output_bytes || std::memcmp(oc.data() + rc[i].output_offset, og.data() + rg[i].output_offset, rc[i].output_bytes) != 0)) {
                std::fprintf(stderr, "[FAIL] target=%d %s GPU!=CPU\n", int(t), cases[i].name.c_str()); fails++;
            }
        }
    }
    if (fails) return 1;
    // Verify non-zero SIMT tune_flags bit-exact GPU == CPU on sm_89 and sm_90
    for (GpukcTargetKind t : {GPUKC_TARGET_SM89, GPUKC_TARGET_SM90}) {
        const uint32_t tf_list[4] = {0x10u, 0x20u, 0x100u, 0x1000u};
        std::vector<GpukcKernelJob> tj;
        for (uint32_t tf : tf_list) for (auto j : jobs) { j.tune_flags = tf; tj.push_back(j); }
        std::vector<uint8_t> oc(tj.size() * 16384), og(tj.size() * 16384);
        std::vector<GpukcKernelResult> rc(tj.size()), rg(tj.size());
        if (gpukc_compile_batch(cpu, t, packed.data(), packed.size(), tj.data(), tj.size(), oc.data(), oc.size(), rc.data(), nullptr) != GPUKC_OK) return 1;
        if (cuda && gpukc_compile_batch(cuda, t, packed.data(), packed.size(), tj.data(), tj.size(), og.data(), og.size(), rg.data(), nullptr) != GPUKC_OK) return 1;
        for (size_t i = 0; i < tj.size(); ++i) {
            if (rc[i].status != GPUKC_OK) { std::fprintf(stderr, "[FAIL] target=%d tune=0x%x job %zu st=%u\n", int(t), tj[i].tune_flags, i, rc[i].status); fails++; }
            else if (cuda && (rc[i].output_bytes != rg[i].output_bytes || std::memcmp(oc.data() + rc[i].output_offset, og.data() + rg[i].output_offset, rc[i].output_bytes) != 0)) {
                std::fprintf(stderr, "[FAIL] target=%d tune=0x%x job %zu GPU!=CPU\n", int(t), tj[i].tune_flags, i); fails++;
            }
        }
    }
    if (fails) return 1;
    std::printf("[PASS] 5/5 SASS targets (sm_75/80/86/89/90) x %zu PTX kernels + SIMT tune_flags bit-exact on %s\n", cases.size(), cuda ? "CUDA GPU == CPU" : "CPU");

    CudaApi cu;
    if (cu.init()) {
        int ndev = 0; cu.cuDeviceGetCount(&ndev);
        for (int di = 0; di < ndev; ++di) {
            int dev = 0, mj = 0, mn = 0; char nm[256] = {};
            cu.cuDeviceGet(&dev, di); cu.cuDeviceGetName(nm, sizeof(nm), dev);
            cu.cuDeviceGetAttribute(&mj, 75, dev); cu.cuDeviceGetAttribute(&mn, 76, dev);
            int sm = mj * 10 + mn; GpukcTargetKind tgt;
            if (!sm_to_target(sm, tgt)) continue;

            std::vector<uint8_t> out(cases.size() * 16384);
            std::vector<GpukcKernelResult> res(cases.size());
            gpukc_compile_batch(cuda ? cuda : cpu, tgt, packed.data(), packed.size(), jobs.data(), cases.size(), out.data(), out.size(), res.data(), nullptr);

            void* ctx = nullptr;
            cu.cuDevicePrimaryCtxRetain(&ctx, dev); cu.cuCtxSetCurrent(ctx);
            std::printf("\n=== Live Direct-SASS Execution on %s (sm_%d, ZERO ptxas / ZERO JIT) ===\n", nm, sm);
            int dev_fails = 0;
            for (size_t i = 0; i < cases.size(); ++i) {
                const auto& sc = cases[i];
                std::vector<uint8_t> cubin(gpukc_cubin_size(&res[i]));
                size_t csz = gpukc_wrap_cubin(tgt, out.data() + res[i].output_offset, &res[i], cubin.data(), cubin.size());
                std::vector<std::vector<uint32_t>> got;
                if (!csz || !cu.run(cubin, sc, got)) { std::fprintf(stderr, "[FAIL] %s launch failed on sm_%d\n", sc.name.c_str(), sm); dev_fails++; continue; }
                float max_err = 0.0f; int bb = -1, bi = -1;
                if (!verify_case(sc, got, max_err, bb, bi)) {
                    if (sc.out_is_float[bb]) std::fprintf(stderr, "[FAIL] %-16s buf=%d idx=%d got=%g expect=%g\n", sc.name.c_str(), bb, bi, u2f(got[bb][bi]), u2f(sc.out_expect[bb][bi]));
                    else std::fprintf(stderr, "[FAIL] %-16s buf=%d idx=%d got=0x%x expect=0x%x\n", sc.name.c_str(), bb, bi, got[bb][bi], sc.out_expect[bb][bi]);
                    dev_fails++;
                } else {
                    std::printf("[EXEC PASS] %-16s | %4u B SASS | %3u regs | %4u B smem | max_err=%.2e\n",
                                sc.name.c_str(), res[i].output_bytes, res[i].num_regs, res[i].shared_bytes, max_err);
                }
            }
            cu.cuDevicePrimaryCtxRelease(dev);
            std::printf("=== sm_%d SUMMARY: %zu/%zu PASSED ===\n", sm, cases.size() - size_t(dev_fails), cases.size());
            fails += dev_fails;
        }
    }

    gpukc_destroy(cuda); gpukc_destroy(cpu);
    return fails ? 1 : 0;
}
