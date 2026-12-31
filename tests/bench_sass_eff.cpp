#include <gpukc.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

struct CudaApi {
    void* lib = nullptr; void* ctx = nullptr; int dev = 0, sm = 89;
    int (*cuInit)(unsigned) = nullptr;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGet)(int*, int) = nullptr;
    int (*cuDeviceGetAttribute)(int*, int, int) = nullptr;
    int (*cuDevicePrimaryCtxRetain)(void**, int) = nullptr;
    int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuModuleLoadData)(void**, const void*) = nullptr;
    int (*cuModuleLoad)(void**, const char*) = nullptr;
    int (*cuModuleUnload)(void*) = nullptr;
    int (*cuModuleGetFunction)(void**, void*, const char*) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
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
        if (!(s(cuInit,"cuInit") && s(cuDeviceGetCount,"cuDeviceGetCount") && s(cuDeviceGet,"cuDeviceGet") &&
              s(cuDeviceGetAttribute,"cuDeviceGetAttribute") && s(cuDevicePrimaryCtxRetain,"cuDevicePrimaryCtxRetain") &&
              s(cuDevicePrimaryCtxRelease,"cuDevicePrimaryCtxRelease_v2","cuDevicePrimaryCtxRelease") &&
              s(cuCtxSetCurrent,"cuCtxSetCurrent") && s(cuModuleLoadData,"cuModuleLoadData") && s(cuModuleLoad,"cuModuleLoad") &&
              s(cuModuleUnload,"cuModuleUnload") && s(cuModuleGetFunction,"cuModuleGetFunction") &&
              s(cuMemAlloc,"cuMemAlloc_v2","cuMemAlloc") && s(cuMemFree,"cuMemFree_v2","cuMemFree") &&
              s(cuMemcpyHtoD,"cuMemcpyHtoD_v2","cuMemcpyHtoD") && s(cuLaunchKernel,"cuLaunchKernel") &&
              s(cuCtxSynchronize,"cuCtxSynchronize") && cuInit(0) == 0)) return false;
        int cnt = 0, best = 0, best_sms = -1;
        cuDeviceGetCount(&cnt);
        for (int i = 0; i < cnt; ++i) {
            int d = 0, sms = 0; cuDeviceGet(&d, i); cuDeviceGetAttribute(&sms, 16, d);
            if (sms > best_sms) { best_sms = sms; best = i; }
        }
        int mj = 8, mn = 9;
        cuDeviceGetAttribute(&mj, 75, best); cuDeviceGetAttribute(&mn, 76, best);
        sm = mj * 10 + mn;
        return cuDeviceGet(&dev, best) == 0 && cuDevicePrimaryCtxRetain(&ctx, dev) == 0 && cuCtxSetCurrent(ctx) == 0;
    }

    double time_fn(void* fn, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args, int iters) {
        for (int w = 0; w < 5; ++w) cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr);
        cuCtxSynchronize();
        auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) cuLaunchKernel(fn, gx, gy, 1, bx, by, 1, 0, nullptr, args, nullptr);
        cuCtxSynchronize();
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count() / iters;
    }
};

int main() {
    CudaApi cu;
    if (!cu.init()) { std::fprintf(stderr, "CUDA init failed\n"); return 1; }
    GpukcContext* ctx = gpukc_create(GPUKC_BACKEND_CUDA, nullptr);
    if (!ctx) ctx = gpukc_create(GPUKC_BACKEND_CPU, nullptr);

    const uint32_t N = 4u * 1024u * 1024u;
    uint64_t d0 = 0, d1 = 0, d2 = 0, d3 = 0, d4 = 0, d5 = 0;
    for (uint64_t* p : {&d0, &d1, &d2, &d3, &d4, &d5}) cu.cuMemAlloc(p, size_t(N) * 4);
    std::vector<float> h(N);
    for (uint32_t i = 0; i < N; ++i) h[i] = 0.1f + float(i % 251u) * 0.01f;
    cu.cuMemcpyHtoD(d0, h.data(), size_t(N) * 4);
    cu.cuMemcpyHtoD(d1, h.data(), size_t(N) * 4);
    cu.cuMemcpyHtoD(d2, h.data(), size_t(N) * 4);

    GpukcTargetKind tgt = (cu.sm == 90) ? GPUKC_TARGET_SM90 : (cu.sm == 86 ? GPUKC_TARGET_SM86 : (cu.sm == 80 ? GPUKC_TARGET_SM80 : (cu.sm == 75 ? GPUKC_TARGET_SM75 : GPUKC_TARGET_SM89)));
    char sm_str[16]; std::snprintf(sm_str, sizeof(sm_str), "sm_%d", cu.sm);
    auto run = [&](const char* name, unsigned gx, unsigned gy, unsigned bx, unsigned by, void** args, int iters) {
        std::string ptx_p = std::string("kernels/ptx/") + name + ".ptx";
        std::string ref_p = std::string("build/ref_") + name + ".cubin";
        std::string cmd = std::string("/usr/local/cuda/bin/ptxas -O3 -arch=") + sm_str + " " + ptx_p + " -o " + ref_p;
        if (std::system(cmd.c_str()) != 0) { std::fprintf(stderr, "ptxas failed on %s\n", name); return; }

        std::ifstream f(ptx_p, std::ios::binary | std::ios::ate);
        std::vector<uint8_t> ptx(size_t(f.tellg())); f.seekg(0);
        f.read(reinterpret_cast<char*>(ptx.data()), ptx.size());
        std::vector<uint8_t> out(16384);
        GpukcKernelJob job = {0, uint32_t(ptx.size()), 0}; GpukcKernelResult res{};
        gpukc_compile_batch(ctx, tgt, ptx.data(), ptx.size(), &job, 1, out.data(), out.size(), &res, nullptr);
        std::vector<uint8_t> cubin(gpukc_cubin_size(&res));
        gpukc_wrap_cubin(tgt, out.data() + res.output_offset, &res, cubin.data(), cubin.size());

        void *gmod = nullptr, *rmod = nullptr, *gfn = nullptr, *rfn = nullptr;
        cu.cuModuleLoadData(&gmod, cubin.data()); cu.cuModuleGetFunction(&gfn, gmod, name);
        cu.cuModuleLoad(&rmod, ref_p.c_str());    cu.cuModuleGetFunction(&rfn, rmod, name);
        double g_ms = cu.time_fn(gfn, gx, gy, bx, by, args, iters);
        double r_ms = cu.time_fn(rfn, gx, gy, bx, by, args, iters);
        std::printf("%-16s %7u B %5u regs %9.3f ms %9.3f ms %8.1f%%\n",
                    name, res.output_bytes, res.num_regs, g_ms, r_ms, (r_ms / g_ms) * 100.0);
        cu.cuModuleUnload(gmod); cu.cuModuleUnload(rmod);
    };

    std::printf("\n=== Emitted SASS (%s) Efficiency vs ptxas -O3 ===\n", sm_str);
    std::printf("%-16s %9s %10s %12s %12s %9s\n", "Kernel", "Code", "Regs", "gpukc", "ptxas -O3", "Perf");
    { uint32_t n = N; void* a[] = {&d0, &d1, &d2, &n}; run("vec_add", N / 64, 1, 64, 1, a, 200); }
    { float c0 = 0.73f, c1 = 0.29f; uint32_t it = 64, n = N; void* a[] = {&d0, &d2, &c0, &c1, &it, &n}; run("fma_chain", N / 64, 1, 64, 1, a, 50); }
    { uint32_t w = 2048, ht = 2048, mi = 64; void* a[] = {&d2, &w, &ht, &mi}; run("mandelbrot", w / 16, ht / 16, 16, 16, a, 50); }
    { uint32_t M = 1024; void* a[] = {&d0, &d1, &d2, &M}; run("tiled_matmul", M / 16, M / 16, 16, 16, a, 30); }
    { uint32_t n = N; void* a[] = {&d0, &d2, &n}; run("trig_math", N / 64, 1, 64, 1, a, 100); }
    { float eps = 0.05f; uint32_t nb = 8192; void* a[] = {&d0, &d1, &d2, &d3, &d4, &d5, &eps, &nb}; run("nbody_step", nb / 64, 1, 64, 1, a, 20); }

    for (uint64_t p : {d0, d1, d2, d3, d4, d5}) cu.cuMemFree(p);
    cu.cuDevicePrimaryCtxRelease(cu.dev);
    gpukc_destroy(ctx);
    return 0;
}
