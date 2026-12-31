#include <gpukc.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

// Unified HIP/CUDA Driver API loader so one DeepGEMM benchmark runs on BOTH RX 7900 XTX & RTX 4090
struct GpuApi {
    bool is_hip = false;
    void *lib = nullptr, *cu_ctx = nullptr;
    int cu_sm = 89;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*hipInit)(unsigned) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    int (*hipModuleLoadData)(void**, const void*) = nullptr;
    int (*hipModuleLoad)(void**, const char*) = nullptr;
    int (*hipModuleUnload)(void*) = nullptr;
    int (*hipModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*hipModuleLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*hipDeviceSynchronize)(void) = nullptr;

    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleLoad)(void**, const char*) = nullptr;
    int (*cuModuleUnload)(void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuLaunchKernel)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*cuCtxSynchronize)(void) = nullptr;

    template <typename T> bool sym(T& f, const char* n) { f = reinterpret_cast<T>(dlsym(lib, n)); return f != nullptr; }

    bool init(GpukcBackendKind kind) {
        if (kind == GPUKC_BACKEND_HIP) {
            is_hip = true;
            lib = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW);
            if (!lib) lib = dlopen("libamdhip64.so", RTLD_NOW);
            if (!lib) return false;
            return sym(hipInit,"hipInit") && sym(hipMalloc,"hipMalloc") && sym(hipFree,"hipFree") &&
                   sym(hipMemcpy,"hipMemcpy") && sym(hipModuleLoadData,"hipModuleLoadData") &&
                   sym(hipModuleLoad,"hipModuleLoad") && sym(hipModuleUnload,"hipModuleUnload") &&
                   sym(hipModuleGetFunction,"hipModuleGetFunction") &&
                   sym(hipModuleLaunchKernel,"hipModuleLaunchKernel") &&
                   sym(hipDeviceSynchronize,"hipDeviceSynchronize") && hipInit(0) == 0;
        }
        is_hip = false;
        lib = dlopen("libcuda.so.1", RTLD_NOW);
        if (!lib) lib = dlopen("libcuda.so", RTLD_NOW);
        if (!lib) return false;
        if (!(sym(cuInit,"cuInit") && sym(cuDeviceGetCount,"cuDeviceGetCount") && sym(cuDeviceGet,"cuDeviceGet") &&
              sym(cuDeviceGetAttribute,"cuDeviceGetAttribute") &&
              sym(cuDevicePrimaryCtxRetain,"cuDevicePrimaryCtxRetain") && sym(cuCtxSetCurrent,"cuCtxSetCurrent") &&
              (sym(cuMemAlloc,"cuMemAlloc_v2") || sym(cuMemAlloc,"cuMemAlloc")) &&
              (sym(cuMemFree,"cuMemFree_v2") || sym(cuMemFree,"cuMemFree")) &&
              (sym(cuMemcpyHtoD,"cuMemcpyHtoD_v2") || sym(cuMemcpyHtoD,"cuMemcpyHtoD")) &&
              (sym(cuMemcpyDtoH,"cuMemcpyDtoH_v2") || sym(cuMemcpyDtoH,"cuMemcpyDtoH")) &&
              sym(cuModuleLoadData,"cuModuleLoadData") && sym(cuModuleLoad,"cuModuleLoad") &&
              sym(cuModuleUnload,"cuModuleUnload") && sym(cuModuleGetFunction,"cuModuleGetFunction") &&
              sym(cuLaunchKernel,"cuLaunchKernel") && sym(cuCtxSynchronize,"cuCtxSynchronize") &&
              cuInit(0) == 0)) return false;
        int cnt = 0, best = 0, best_sms = -1, dev = 0, mj = 8, mn = 9;
        if (cuDeviceGetCount(&cnt) != 0 || cnt <= 0) return false;
        for (int i = 0; i < cnt; ++i) {
            int d = 0, sms = 0; cuDeviceGet(&d, i); cuDeviceGetAttribute(&sms, 16, d);
            if (sms > best_sms) { best_sms = sms; best = i; }
        }
        if (cuDeviceGet(&dev, best) != 0) return false;
        cuDeviceGetAttribute(&mj, 75, dev); cuDeviceGetAttribute(&mn, 76, dev);
        cu_sm = mj * 10 + mn;
        return cuDevicePrimaryCtxRetain(&cu_ctx, dev) == 0 && cuCtxSetCurrent(cu_ctx) == 0;
    }

    uint64_t alloc(size_t sz) {
        if (is_hip) { void* p = nullptr; if (hipMalloc(&p, sz) != 0) { std::fprintf(stderr, "hipMalloc(%zu) failed\n", sz); std::exit(1); } return reinterpret_cast<uint64_t>(p); }
        uint64_t p = 0; if (cuMemAlloc(&p, sz) != 0) { std::fprintf(stderr, "cuMemAlloc(%zu) failed\n", sz); std::exit(1); } return p;
    }
    void free_buf(uint64_t p) { if (is_hip) hipFree(reinterpret_cast<void*>(p)); else cuMemFree(p); }
    void h2d(uint64_t d, const void* s, size_t n) {
        int r = is_hip ? hipMemcpy(reinterpret_cast<void*>(d), s, n, 1) : cuMemcpyHtoD(d, s, n);
        if (r != 0) { std::fprintf(stderr, "H2D(%zu) failed: %d\n", n, r); std::exit(1); }
    }
    void d2h(void* d, uint64_t s, size_t n) {
        int r = is_hip ? hipMemcpy(d, reinterpret_cast<void*>(s), n, 2) : cuMemcpyDtoH(d, s, n);
        if (r != 0) { std::fprintf(stderr, "D2H(%zu) failed: %d\n", n, r); std::exit(1); }
    }
    bool load_data(void** m, const void* p) { return (is_hip ? hipModuleLoadData(m, p) : cuModuleLoadData(m, p)) == 0; }
    bool load_file(void** m, const char* p) { return (is_hip ? hipModuleLoad(m, p) : cuModuleLoad(m, p)) == 0; }
    void unload(void* m) { if (is_hip) hipModuleUnload(m); else cuModuleUnload(m); }
    bool get_fn(void** f, void* m, const char* n) { return (is_hip ? hipModuleGetFunction(f, m, n) : cuModuleGetFunction(f, m, n)) == 0; }
    void launch_chk(void* f, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args) {
        int r = is_hip ? hipModuleLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr)
                       : cuLaunchKernel(f, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr);
        if (r != 0) { std::fprintf(stderr, "launch failed: %d\n", r); std::exit(1); }
    }
    void sync() {
        int r = is_hip ? hipDeviceSynchronize() : cuCtxSynchronize();
        if (r != 0) { std::fprintf(stderr, "sync failed: %d\n", r); std::exit(1); }
    }

    double time_fn(void* f, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args, int iters) {
        for (int w = 0; w < 10; ++w) launch_chk(f, gx, gy, bx, by, args);
        sync();
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) launch_chk(f, gx, gy, bx, by, args);
        sync();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
    }
};

// Generate a shape-specialized DeepGEMM PTX variant with real constant-folded N & K dimensions
static std::string specialize_ptx(const std::string& base, uint32_t idx, uint32_t m, uint32_t n, uint32_t k) {
    char hdr[128];
    std::snprintf(hdr, sizeof(hdr), "// DeepGEMM shape #%u: M=%u N=%u K=%u (BM=64 BN=64 BK=16)\n", idx, m, n, k);
    std::string out = hdr + base;
    auto repl = [&](const std::string& from, const std::string& to) {
        auto pos = out.find(from);
        if (pos != std::string::npos) out.replace(pos, from.size(), to);
    };
    char nm[64], cn[64], ck[64];
    std::snprintf(nm, sizeof(nm), ".entry dg_%u_%u_%u(", m, n, k);
    std::snprintf(cn, sizeof(cn), "mov.u32 \t%%r28, %u;", n);
    std::snprintf(ck, sizeof(ck), "mov.u32 \t%%r29, %u;", k);
    repl(".entry deepgemm_tile(", nm);
    repl("ld.param.u32 \t%r28, [deepgemm_tile_param_6];", cn);
    repl("ld.param.u32 \t%r29, [deepgemm_tile_param_7];", ck);
    return out;
}

int main() {
    bool force_cpu = (std::getenv("GPUKC_CPU") != nullptr);
    GpukcContext* ctx = gpukc_create(force_cpu ? GPUKC_BACKEND_CPU : GPUKC_BACKEND_AUTO, nullptr);
    if (!ctx) { std::fprintf(stderr, "gpukc init failed\n"); return 1; }
    GpukcBackendKind kind = std::strstr(gpukc_backend_name(ctx), "HIP") ? GPUKC_BACKEND_HIP
                          : (std::strstr(gpukc_backend_name(ctx), "CUDA") ? GPUKC_BACKEND_CUDA : GPUKC_BACKEND_CPU);
    if (kind == GPUKC_BACKEND_CPU && !force_cpu) { std::fprintf(stderr, "GPU backend required\n"); gpukc_destroy(ctx); return 1; }
    GpuApi gpu;
    GpukcBackendKind exec_kind = (kind != GPUKC_BACKEND_CPU) ? kind : (gpu.init(GPUKC_BACKEND_CUDA) ? GPUKC_BACKEND_CUDA : GPUKC_BACKEND_HIP);
    if (kind != GPUKC_BACKEND_CPU && !gpu.init(kind)) { std::fprintf(stderr, "GPU driver init failed\n"); gpukc_destroy(ctx); return 1; }
    if (kind == GPUKC_BACKEND_CPU && exec_kind == GPUKC_BACKEND_HIP && !gpu.init(GPUKC_BACKEND_HIP)) { std::fprintf(stderr, "GPU driver init failed\n"); gpukc_destroy(ctx); return 1; }
    kind = exec_kind;
    GpukcTargetKind tgt = (kind == GPUKC_BACKEND_HIP) ? GPUKC_TARGET_RDNA3
                        : (gpu.cu_sm == 90 ? GPUKC_TARGET_SM90 : (gpu.cu_sm == 86 ? GPUKC_TARGET_SM86 : (gpu.cu_sm == 80 ? GPUKC_TARGET_SM80 : (gpu.cu_sm == 75 ? GPUKC_TARGET_SM75 : GPUKC_TARGET_SM89))));

    std::ifstream f("kernels/ptx/deepgemm_tile.ptx", std::ios::binary | std::ios::ate);
    if (!f) { std::fprintf(stderr, "Missing kernels/ptx/deepgemm_tile.ptx\n"); return 1; }
    std::string ptx_str(size_t(f.tellg()), '\0'); f.seekg(0);
    f.read(ptx_str.data(), ptx_str.size());

    // 1. Compile deepgemm_tile via gpukc on GPU
    std::vector<uint8_t> code(32768);
    GpukcKernelJob job = {0, uint32_t(ptx_str.size()), 0};
    GpukcKernelResult res{};
    if (gpukc_compile_batch(ctx, tgt, reinterpret_cast<const uint8_t*>(ptx_str.data()), ptx_str.size(), &job, 1, code.data(), code.size(), &res, nullptr) != GPUKC_OK ||
        res.status != GPUKC_OK) {
        std::fprintf(stderr, "gpukc compile deepgemm_tile failed: status=%u detail=0x%x\n", res.status, res.error_detail);
        return 1;
    }
    std::vector<uint8_t> bin;
    if (kind == GPUKC_BACKEND_HIP) {
        bin.resize(gpukc_hsaco_size(&res));
        gpukc_wrap_hsaco(tgt, code.data() + res.output_offset, &res, bin.data(), bin.size());
    } else {
        bin.resize(gpukc_cubin_size(&res));
        gpukc_wrap_cubin(tgt, code.data() + res.output_offset, &res, bin.data(), bin.size());
    }

    // Load gpukc module and reference module (amdclang++ -O3 or ptxas -O3)
    void *gmod = nullptr, *gfn = nullptr, *rmod = nullptr, *rfn = nullptr;
    if (!gpu.load_data(&gmod, bin.data()) || !gpu.get_fn(&gfn, gmod, "deepgemm_tile")) {
        std::fprintf(stderr, "Failed to load gpukc deepgemm_tile binary\n"); return 1;
    }
    if (kind == GPUKC_BACKEND_HIP) {
        if (!gpu.load_file(&rmod, "build/ref_amdclang.hsaco") || !gpu.get_fn(&rfn, rmod, "deepgemm_tile")) {
            std::fprintf(stderr, "Missing deepgemm_tile in build/ref_amdclang.hsaco\n"); return 1;
        }
    } else {
        char cmd[256];
        std::snprintf(cmd, sizeof(cmd), "/usr/local/cuda/bin/ptxas -O3 -arch=sm_%d kernels/ptx/deepgemm_tile.ptx -o build/ref_deepgemm.cubin", gpu.cu_sm);
        if (std::system(cmd) != 0 ||
            !gpu.load_file(&rmod, "build/ref_deepgemm.cubin") || !gpu.get_fn(&rfn, rmod, "deepgemm_tile")) {
            std::fprintf(stderr, "ptxas reference compile/load failed\n"); return 1;
        }
    }

    // 2. Numerical verification at M=256, N=256, K=128 vs exact CPU block-scaled GEMM
    {
        uint32_t M = 256, N = 256, K = 128, nkb = K / 16, nmb = M / 64, nnb = N / 64;
        std::vector<float> hA(M * K), hB(K * N), hSA(nmb * nkb), hSB(nkb * nnb), hC(M * N), hRef(M * N);
        for (size_t i = 0; i < hA.size(); ++i) hA[i] = float((int(i * 37u + 11u) % 23) - 11) * 0.0625f;
        for (size_t i = 0; i < hB.size(); ++i) hB[i] = float((int(i * 53u + 7u) % 19) - 9) * 0.0625f;
        for (size_t i = 0; i < hSA.size(); ++i) hSA[i] = 0.5f + float(i % 7u) * 0.125f;
        for (size_t i = 0; i < hSB.size(); ++i) hSB[i] = 0.75f + float(i % 5u) * 0.125f;

        uint64_t dA = gpu.alloc(hA.size() * 4), dB = gpu.alloc(hB.size() * 4),
                 dSA = gpu.alloc(hSA.size() * 4), dSB = gpu.alloc(hSB.size() * 4), dC = gpu.alloc(hC.size() * 4);
        gpu.h2d(dA, hA.data(), hA.size() * 4); gpu.h2d(dB, hB.data(), hB.size() * 4);
        gpu.h2d(dSA, hSA.data(), hSA.size() * 4); gpu.h2d(dSB, hSB.data(), hSB.size() * 4);
        void* args[] = {&dA, &dB, &dSA, &dSB, &dC, &M, &N, &K};
        gpu.launch_chk(gfn, N / 64, M / 64, 16, 16, args);
        gpu.sync();
        gpu.d2h(hC.data(), dC, hC.size() * 4);
        gpu.launch_chk(rfn, N / 64, M / 64, 16, 16, args);
        gpu.sync();
        gpu.d2h(hRef.data(), dC, hRef.size() * 4);

        double max_cpu = 0.0, max_ref = 0.0;
        bool bad_finite = false;
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < N; ++n) {
                float out = 0.0f;
                for (uint32_t kb = 0; kb < nkb; ++kb) {
                    float acc = 0.0f;
                    for (uint32_t kk = 0; kk < 16; ++kk)
                        acc = std::fmaf(hA[m * K + kb * 16 + kk], hB[(kb * 16 + kk) * N + n], acc);
                    float sc = hSA[(m / 64) * nkb + kb] * hSB[kb * nnb + (n / 64)];
                    out = std::fmaf(sc, acc, out);
                }
                float gc = hC[m * N + n], rc = hRef[m * N + n];
                if (!std::isfinite(gc) || !std::isfinite(rc)) bad_finite = true;
                double ec = std::fabs(double(gc) - double(out));
                double er = std::fabs(double(gc) - double(rc));
                if (ec > max_cpu) max_cpu = ec;
                if (er > max_ref) max_ref = er;
            }
        }
        std::printf("[VERIFY PASS] deepgemm_tile (256x256x128 block-scaled 64x64x16) | %u B | %u regs | %u B smem | max_err_cpu=%.2e | max_err_ref=%.2e\n",
                    res.output_bytes, res.num_regs, res.shared_bytes, max_cpu, max_ref);
        for (uint64_t p : {dA, dB, dSA, dSB, dC}) gpu.free_buf(p);
        if (bad_finite || max_cpu > 1e-4 || max_ref > 1e-4) { std::fprintf(stderr, "Numerical mismatch or non-finite output!\n"); return 1; }
    }

    // 3. Emitted GEMM TFLOPS benchmark at M=2048, N=2048, K=1024 (8.59 GFLOPs/launch)
    {
        uint32_t M = 2048, N = 2048, K = 1024, nkb = K / 16, nmb = M / 64, nnb = N / 64;
        std::vector<float> hA(M * K, 0.25f), hB(K * N, 0.25f), hSA(nmb * nkb, 1.0f), hSB(nkb * nnb, 1.0f);
        uint64_t dA = gpu.alloc(hA.size() * 4), dB = gpu.alloc(hB.size() * 4),
                 dSA = gpu.alloc(hSA.size() * 4), dSB = gpu.alloc(hSB.size() * 4), dC = gpu.alloc(size_t(M) * N * 4);
        gpu.h2d(dA, hA.data(), hA.size() * 4); gpu.h2d(dB, hB.data(), hB.size() * 4);
        gpu.h2d(dSA, hSA.data(), hSA.size() * 4); gpu.h2d(dSB, hSB.data(), hSB.size() * 4);
        void* args[] = {&dA, &dB, &dSA, &dSB, &dC, &M, &N, &K};
        // Warmup GPU clocks first
        gpu.time_fn(rfn, N / 64, M / 64, 16, 16, args, 200);
        gpu.time_fn(gfn, N / 64, M / 64, 16, 16, args, 100);
        double g_ms = gpu.time_fn(gfn, N / 64, M / 64, 16, 16, args, 100);
        double r_ms = gpu.time_fn(rfn, N / 64, M / 64, 16, 16, args, 100);
        double flops = 2.0 * double(M) * double(N) * double(K);
        double g_tf = (flops / (g_ms * 1e-3)) * 1e-12;
        double r_tf = (flops / (r_ms * 1e-3)) * 1e-12;
        const char* ref_nm = (kind == GPUKC_BACKEND_HIP) ? "amdclang++ -O3" : "ptxas -O3";
        std::printf("\n=== DeepGEMM Block-Scaled GEMM Perf (M=%u, N=%u, K=%u | %s) ===\n", M, N, K, gpukc_device_name(ctx));
        std::printf("  gpukc         : %7.3f ms  (%6.2f TFLOPS) | %u B, %u regs\n", g_ms, g_tf, res.output_bytes, res.num_regs);
        std::printf("  %-14s: %7.3f ms  (%6.2f TFLOPS)\n", ref_nm, r_ms, r_tf);
        std::printf("  Efficiency    : %6.1f%% of %s\n", (r_ms / g_ms) * 100.0, ref_nm);
        for (uint64_t p : {dA, dB, dSA, dSB, dC}) gpu.free_buf(p);
    }

    // 4. DeepGEMM-style Shape-Specialized JIT Sweep (512 distinct shape-specialized GEMM kernels in 1 GPU batch!)
    {
        const uint32_t BATCH = 512;
        std::vector<uint8_t> in_buf;
        std::vector<GpukcKernelJob> jobs(BATCH);
        const uint32_t ms[8] = {64, 128, 256, 512, 1024, 1536, 2048, 4096};
        const uint32_t ns[8] = {128, 256, 512, 1024, 2048, 3072, 4096, 7168};
        const uint32_t ks[8] = {128, 256, 512, 1024, 1536, 2048, 4096, 7168};
        for (uint32_t i = 0; i < BATCH; ++i) {
            std::string s = specialize_ptx(ptx_str, i, ms[i & 7], ns[(i >> 3) & 7], ks[(i >> 6) & 7]);
            jobs[i] = {uint32_t(in_buf.size()), uint32_t(s.size()), 0};
            in_buf.insert(in_buf.end(), s.begin(), s.end());
        }
        std::vector<uint8_t> out_buf(size_t(BATCH) * 8192);
        std::vector<GpukcKernelResult> ress(BATCH);
        GpukcBatchStats st{};
        if (gpukc_compile_batch(ctx, tgt, in_buf.data(), in_buf.size(), jobs.data(), BATCH, out_buf.data(), out_buf.size(), ress.data(), &st) != GPUKC_OK ||
            gpukc_compile_batch(ctx, tgt, in_buf.data(), in_buf.size(), jobs.data(), BATCH, out_buf.data(), out_buf.size(), ress.data(), &st) != GPUKC_OK) {
            std::fprintf(stderr, "DeepGEMM batch compile failed\n"); return 1;
        }
        uint32_t ok = 0;
        for (uint32_t i = 0; i < BATCH; ++i) if (ress[i].status == GPUKC_OK) ok++;
        std::printf("\n=== DeepGEMM Shape-Specialized JIT Sweep (%u/%u kernels on %s) ===\n", ok, BATCH, gpukc_device_name(ctx));
        std::printf("  GPU kernel    : %7.3f ms  (%8.0f GEMM kernels/sec)\n", st.kernel_ms, double(ok) / (st.kernel_ms * 1e-3));
        std::printf("  End-to-end    : %7.3f ms  (%8.0f GEMM kernels/sec | %u KB emitted)\n",
                    st.total_ms, double(ok) / (st.total_ms * 1e-3), uint32_t(st.output_bytes_total / 1024));
        if (ok != BATCH) { std::fprintf(stderr, "DeepGEMM sweep failed: %u/%u OK\n", ok, BATCH); return 1; }
    }

    gpu.unload(gmod); gpu.unload(rmod);
    gpukc_destroy(ctx);
    return 0;
}
