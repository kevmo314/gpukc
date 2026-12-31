#include <gpukc.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

struct HipApi {
    void* lib = nullptr;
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

    bool init() {
        lib = dlopen("/opt/rocm/lib/libamdhip64.so", RTLD_NOW);
        if (!lib) return false;
        auto s = [&](auto& f, const char* n) { f = reinterpret_cast<std::remove_reference_t<decltype(f)>>(dlsym(lib, n)); return f != nullptr; };
        return s(hipInit,"hipInit") && s(hipMalloc,"hipMalloc") && s(hipFree,"hipFree") &&
               s(hipMemcpy,"hipMemcpy") && s(hipModuleLoadData,"hipModuleLoadData") && s(hipModuleLoad,"hipModuleLoad") &&
               s(hipModuleUnload,"hipModuleUnload") && s(hipModuleGetFunction,"hipModuleGetFunction") &&
               s(hipModuleLaunchKernel,"hipModuleLaunchKernel") && s(hipDeviceSynchronize,"hipDeviceSynchronize") &&
               hipInit(0) == 0;
    }

    double time_fn(void* fn, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args, int iters) {
        for (int w = 0; w < 50; ++w) hipModuleLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr);
        hipDeviceSynchronize();
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) hipModuleLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr);
        hipDeviceSynchronize();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
    }
};

int main() {
    HipApi hip;
    if (!hip.init()) { std::fprintf(stderr, "HIP init failed\n"); return 1; }
    GpukcContext* ctx = gpukc_create(GPUKC_BACKEND_HIP, nullptr);
    if (!ctx) { std::fprintf(stderr, "gpukc HIP init failed\n"); return 1; }
    void* ref_mod = nullptr;
    if (hip.hipModuleLoad(&ref_mod, "build/ref_amdclang.hsaco") != 0) { std::fprintf(stderr, "Missing build/ref_amdclang.hsaco\n"); return 1; }

    const uint32_t N = 4u * 1024u * 1024u;
    void *d0 = nullptr, *d1 = nullptr, *d2 = nullptr, *d3 = nullptr, *d4 = nullptr, *d5 = nullptr;
    for (void** p : {&d0, &d1, &d2, &d3, &d4, &d5}) hip.hipMalloc(p, size_t(N) * 4);
    std::vector<float> h(N);
    for (uint32_t i = 0; i < N; ++i) h[i] = 0.1f + float(i % 251u) * 0.01f;
    hip.hipMemcpy(d0, h.data(), size_t(N) * 4, 1);
    hip.hipMemcpy(d1, h.data(), size_t(N) * 4, 1);
    hip.hipMemcpy(d2, h.data(), size_t(N) * 4, 1);

    auto run = [&](const char* name, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args, int iters) {
        std::string path = std::string("kernels/ptx/") + name + ".ptx";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        std::vector<uint8_t> ptx(size_t(f.tellg())); f.seekg(0);
        f.read(reinterpret_cast<char*>(ptx.data()), ptx.size());
        std::vector<uint8_t> out(16384);
        GpukcKernelJob job = {0, uint32_t(ptx.size()), 0}; GpukcKernelResult res{};
        gpukc_compile_batch(ctx, GPUKC_TARGET_RDNA3, ptx.data(), ptx.size(), &job, 1, out.data(), out.size(), &res, nullptr);
        std::vector<uint8_t> elf(gpukc_hsaco_size(&res));
        gpukc_wrap_hsaco(GPUKC_TARGET_RDNA3, out.data() + res.output_offset, &res, elf.data(), elf.size());
        void *gmod = nullptr, *gfn = nullptr, *rfn = nullptr;
        hip.hipModuleLoadData(&gmod, elf.data());
        hip.hipModuleGetFunction(&gfn, gmod, name);
        hip.hipModuleGetFunction(&rfn, ref_mod, name);
        double g_ms = hip.time_fn(gfn, gx, gy, bx, by, args, iters);
        double r_ms = hip.time_fn(rfn, gx, gy, bx, by, args, iters);
        std::printf("%-16s %7u B %5u VGPRs %9.3f ms %9.3f ms %8.1f%%\n",
                    name, res.output_bytes, res.num_regs, g_ms, r_ms, (r_ms / g_ms) * 100.0);
        hip.hipModuleUnload(gmod);
    };

    // Warmup GPU DPM clocks before timing short kernels
    {
        void* wfn = nullptr;
        if (hip.hipModuleGetFunction(&wfn, ref_mod, "fma_chain") == 0) {
            float c0 = 0.73f, c1 = 0.29f; uint32_t it = 64, n = N;
            void* wa[] = {&d0, &d2, &c0, &c1, &it, &n};
            hip.time_fn(wfn, N / 64, 1, 64, 1, wa, 300);
        }
    }

    std::printf("\n=== Emitted RDNA3 Efficiency vs amdclang++ -O3 on RX 7900 XTX ===\n");
    std::printf("%-16s %9s %11s %12s %12s %9s\n", "Kernel", "Code", "Regs", "gpukc", "LLVM -O3", "Perf");
    { uint32_t n = N; void* a[] = {&d0, &d1, &d2, &n}; run("vec_add", N / 64, 1, 64, 1, a, 200); }
    { float c0 = 0.73f, c1 = 0.29f; uint32_t it = 64, n = N; void* a[] = {&d0, &d2, &c0, &c1, &it, &n}; run("fma_chain", N / 64, 1, 64, 1, a, 50); }
    { uint32_t w = 2048, ht = 2048, mi = 64; void* a[] = {&d2, &w, &ht, &mi}; run("mandelbrot", w / 16, ht / 16, 16, 16, a, 50); }
    { uint32_t M = 1024; void* a[] = {&d0, &d1, &d2, &M}; run("tiled_matmul", M / 16, M / 16, 16, 16, a, 30); }
    { uint32_t n = N; void* a[] = {&d0, &d2, &n}; run("trig_math", N / 64, 1, 64, 1, a, 100); }
    { float eps = 0.05f; uint32_t nb = 8192; void* a[] = {&d0, &d1, &d2, &d3, &d4, &d5, &eps, &nb}; run("nbody_step", nb / 64, 1, 64, 1, a, 20); }

    hip.hipModuleUnload(ref_mod);
    for (void* p : {d0, d1, d2, d3, d4, d5}) hip.hipFree(p);
    gpukc_destroy(ctx);
    return 0;
}
