#include <gpukc.h>
#include "pipeline.hpp"
#include "elf_wrap.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

template <class F>
static bool sym(void* lib, F& fn, const char* name, const char* fb = nullptr) {
    fn = reinterpret_cast<F>(dlsym(lib, name));
    if (!fn && fb) fn = reinterpret_cast<F>(dlsym(lib, fb));
    return fn != nullptr;
}

struct GpukcContext {
    GpukcBackendKind kind = GPUKC_BACKEND_CPU;
    std::string bname = "CPU Reference", dname;
    void *lib = nullptr, *mod = nullptr, *fn = nullptr, *cu_ctx = nullptr;
    int cu_dev = 0;
    uint32_t block_sz = 64, max_workers = 4096;
    uint64_t dev_p[6] = {}; size_t dev_c[6] = {}; // 0:sc 1:in 2:job 3:out 4:cur 5:res
    void*    hst_p[4] = {}; size_t hst_c[4] = {}; // 0:in 1:job 2:out 3:res
    std::vector<void*> user_pinned;

    int (*mod_unload)(void*) = nullptr;
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**, void**) = nullptr;
    int (*sync)(void) = nullptr;
    int (*hipMalloc)(void**, size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipHostMalloc)(void**, size_t, unsigned) = nullptr;
    int (*hipHostFree)(void*) = nullptr;
    int (*hipMemcpy)(void*, const void*, size_t, int) = nullptr;
    int (*cuCtxSetCurrent)(void*) = nullptr;
    int (*cuDevicePrimaryCtxRelease)(int) = nullptr;
    int (*cuMemAlloc)(uint64_t*, size_t) = nullptr;
    int (*cuMemFree)(uint64_t) = nullptr;
    int (*cuMemAllocHost)(void**, size_t) = nullptr;
    int (*cuMemFreeHost)(void*) = nullptr;
    int (*cuMemcpyHtoD)(uint64_t, const void*, size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, uint64_t, size_t) = nullptr;
};

static bool ensure_dev(GpukcContext* c, int i, size_t need) {
    if (need <= c->dev_c[i] && c->dev_p[i]) return true;
    size_t sz = need < 4096 ? 4096 : need;
    if (c->kind == GPUKC_BACKEND_HIP) {
        if (c->dev_p[i]) c->hipFree(reinterpret_cast<void*>(c->dev_p[i]));
        void* p = nullptr;
        if (c->hipMalloc(&p, sz) != 0) { c->dev_p[i] = 0; c->dev_c[i] = 0; return false; }
        c->dev_p[i] = reinterpret_cast<uint64_t>(p); c->dev_c[i] = sz; return true;
    }
    if (c->dev_p[i]) c->cuMemFree(c->dev_p[i]);
    uint64_t p = 0;
    if (c->cuMemAlloc(&p, sz) != 0) { c->dev_p[i] = 0; c->dev_c[i] = 0; return false; }
    c->dev_p[i] = p; c->dev_c[i] = sz; return true;
}

static bool stage_copy(GpukcContext* c, int hi, uint64_t dev, void* host, size_t n, bool h2d) {
    bool pin = std::find(c->user_pinned.begin(), c->user_pinned.end(), host) != c->user_pinned.end();
    if (!pin && (n > c->hst_c[hi] || !c->hst_p[hi])) {
        size_t sz = n < 4096 ? 4096 : n; void* p = nullptr;
        if (c->kind == GPUKC_BACKEND_HIP && c->hipHostMalloc) { if (c->hst_p[hi]) c->hipHostFree(c->hst_p[hi]); if (c->hipHostMalloc(&p, sz, 0) == 0) { c->hst_p[hi] = p; c->hst_c[hi] = sz; } else { c->hst_p[hi] = nullptr; c->hst_c[hi] = 0; } }
        else if (c->kind == GPUKC_BACKEND_CUDA && c->cuMemAllocHost) { if (c->hst_p[hi]) c->cuMemFreeHost(c->hst_p[hi]); if (c->cuMemAllocHost(&p, sz) == 0) { c->hst_p[hi] = p; c->hst_c[hi] = sz; } else { c->hst_p[hi] = nullptr; c->hst_c[hi] = 0; } }
    }
    void* buf = (!pin && c->hst_p[hi] && n <= c->hst_c[hi]) ? c->hst_p[hi] : host;
    if (h2d) {
        if (buf != host) std::memcpy(buf, host, n);
        return c->kind == GPUKC_BACKEND_HIP ? c->hipMemcpy(reinterpret_cast<void*>(dev), buf, n, 1) == 0 : c->cuMemcpyHtoD(dev, buf, n) == 0;
    }
    if (c->kind == GPUKC_BACKEND_HIP ? c->hipMemcpy(buf, reinterpret_cast<void*>(dev), n, 2) != 0 : c->cuMemcpyDtoH(buf, dev, n) != 0) return false;
    if (buf != host) std::memcpy(host, buf, n);
    return true;
}

static bool init_gpu(GpukcContext* c, bool is_hip, const char* kpath) {
    const char* hip_libs[] = {"/opt/rocm/lib/libamdhip64.so", "libamdhip64.so", "libamdhip64.so.7"};
    const char* cu_libs[]  = {"libcuda.so.1", "libcuda.so", "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "/usr/lib64/libcuda.so.1"};
    for (const char* p : is_hip ? std::vector<const char*>(hip_libs, hip_libs + 3) : std::vector<const char*>(cu_libs, cu_libs + 4))
        if ((c->lib = dlopen(p, RTLD_NOW))) break;
    if (!c->lib) return false;

    int (*mod_load)(void**, const char*) = nullptr;
    int (*mod_fn)(void**, void*, const char*) = nullptr;
    int (*init_fn)(unsigned) = nullptr, (*dev_cnt)(int*) = nullptr, (*dev_name)(char*, int, int) = nullptr;

    if (is_hip) {
        int (*mem_info)(size_t*, size_t*) = nullptr;
        if (!sym(c->lib, init_fn, "hipInit") || !sym(c->lib, dev_cnt, "hipGetDeviceCount") || !sym(c->lib, dev_name, "hipDeviceGetName") ||
            !sym(c->lib, c->hipMalloc, "hipMalloc") || !sym(c->lib, c->hipFree, "hipFree") || !sym(c->lib, c->hipMemcpy, "hipMemcpy") ||
            !sym(c->lib, mod_load, "hipModuleLoad") || !sym(c->lib, c->mod_unload, "hipModuleUnload") || !sym(c->lib, mod_fn, "hipModuleGetFunction") ||
            !sym(c->lib, c->launch, "hipModuleLaunchKernel") || !sym(c->lib, c->sync, "hipDeviceSynchronize")) return false;
        sym(c->lib, mem_info, "hipMemGetInfo");
        if (!sym(c->lib, c->hipHostMalloc, "hipHostMalloc") || !sym(c->lib, c->hipHostFree, "hipHostFree")) c->hipHostMalloc = nullptr, c->hipHostFree = nullptr;
        int cnt = 0; if (init_fn(0) != 0 || dev_cnt(&cnt) != 0 || cnt <= 0) return false;
        char nm[256] = {}; c->dname = (dev_name(nm, sizeof(nm), 0) == 0) ? nm : "AMD ROCm GPU";
        c->bname = "AMD ROCm HIP"; c->kind = GPUKC_BACKEND_HIP; c->block_sz = 64; c->max_workers = 8192;
        size_t fr = 0, tot = 0;
        if (mem_info && mem_info(&fr, &tot) == 0 && tot)
            c->max_workers = std::min<uint32_t>(c->max_workers, uint32_t((std::max<size_t>((tot / 6) / sizeof(gpukc::Scratch), 64) / 64) * 64));
    } else {
        int (*dev_get)(int*, int) = nullptr, (*dev_attr)(int*, int, int) = nullptr, (*ctx_ret)(void**, int) = nullptr;
        int (*tot_mem)(size_t*, int) = nullptr;
        if (!sym(c->lib, init_fn, "cuInit") || !sym(c->lib, dev_cnt, "cuDeviceGetCount") || !sym(c->lib, dev_get, "cuDeviceGet") ||
            !sym(c->lib, dev_name, "cuDeviceGetName") || !sym(c->lib, ctx_ret, "cuDevicePrimaryCtxRetain") ||
            !sym(c->lib, c->cuDevicePrimaryCtxRelease, "cuDevicePrimaryCtxRelease_v2", "cuDevicePrimaryCtxRelease") ||
            !sym(c->lib, c->cuCtxSetCurrent, "cuCtxSetCurrent") || !sym(c->lib, mod_load, "cuModuleLoad") || !sym(c->lib, c->mod_unload, "cuModuleUnload") ||
            !sym(c->lib, mod_fn, "cuModuleGetFunction") || !sym(c->lib, c->cuMemAlloc, "cuMemAlloc_v2", "cuMemAlloc") ||
            !sym(c->lib, c->cuMemFree, "cuMemFree_v2", "cuMemFree") || !sym(c->lib, c->cuMemcpyHtoD, "cuMemcpyHtoD_v2", "cuMemcpyHtoD") ||
            !sym(c->lib, c->cuMemcpyDtoH, "cuMemcpyDtoH_v2", "cuMemcpyDtoH") || !sym(c->lib, c->launch, "cuLaunchKernel") || !sym(c->lib, c->sync, "cuCtxSynchronize")) return false;
        sym(c->lib, dev_attr, "cuDeviceGetAttribute"); sym(c->lib, tot_mem, "cuDeviceTotalMem_v2", "cuDeviceTotalMem");
        if (!sym(c->lib, c->cuMemAllocHost, "cuMemAllocHost_v2", "cuMemAllocHost") || !sym(c->lib, c->cuMemFreeHost, "cuMemFreeHost")) c->cuMemAllocHost = nullptr, c->cuMemFreeHost = nullptr;
        int cnt = 0, best = 0, best_sms = -1;
        if (init_fn(0) != 0 || dev_cnt(&cnt) != 0 || cnt <= 0) return false;
        for (int i = 0; i < cnt; ++i) {
            int d = 0, sms = 0;
            if (dev_get(&d, i) == 0) { if (dev_attr) dev_attr(&sms, 16, d); if (sms > best_sms) { best_sms = sms; best = i; } }
        }
        if (dev_get(&c->cu_dev, best) != 0) return false;
        char nm[256] = {}; c->dname = (dev_name(nm, sizeof(nm), c->cu_dev) == 0) ? nm : "NVIDIA CUDA GPU";
        uint32_t sms = best_sms > 0 ? uint32_t(best_sms) : 48u, warp = 32u;
        if (dev_attr) {
            int w = 0, mj = 0, mn = 0;
            if (dev_attr(&w, 10, c->cu_dev) == 0 && w > 0) warp = uint32_t(w);
            if (dev_attr(&mj, 75, c->cu_dev) == 0 && dev_attr(&mn, 76, c->cu_dev) == 0)
                c->dname += " (sm_" + std::to_string(mj) + std::to_string(mn) + ", " + std::to_string(sms) + " SMs)";
        }
        uint32_t mw = std::min<uint32_t>(std::max<uint32_t>(sms * warp * 2u, 512u), 8192u);
        size_t vm = 0;
        if (tot_mem && tot_mem(&vm, c->cu_dev) == 0 && vm) mw = std::min<uint32_t>(mw, uint32_t(std::max<size_t>((vm / 6) / sizeof(gpukc::Scratch), warp)));
        c->block_sz = warp; c->max_workers = std::max<uint32_t>((mw / warp) * warp, warp);
        c->bname = "NVIDIA CUDA"; c->kind = GPUKC_BACKEND_CUDA;
        if (ctx_ret(&c->cu_ctx, c->cu_dev) != 0 || c->cuCtxSetCurrent(c->cu_ctx) != 0) return false;
    }

    const char* cands[3]; int nc = 0;
    if (kpath && kpath[0]) cands[nc++] = kpath;
    cands[nc++] = is_hip ? "build/gpukc_kernel.hsaco" : "build/gpukc_kernel.cubin";
    cands[nc++] = is_hip ? "./gpukc_kernel.hsaco" : "./gpukc_kernel.cubin";
    for (int i = 0; i < nc; ++i) {
        if (mod_load(&c->mod, cands[i]) == 0 && mod_fn(&c->fn, c->mod, "gpukc_compile_batch_kernel") == 0) return true;
        if (c->mod) { c->mod_unload(c->mod); c->mod = nullptr; }
    }
    return false;
}

static void cleanup_gpu(GpukcContext* c) {
    if (c->kind == GPUKC_BACKEND_HIP && c->lib) {
        for (int i = 0; i < 6; ++i) if (c->dev_p[i]) c->hipFree(reinterpret_cast<void*>(c->dev_p[i]));
        if (c->hipHostFree) for (int i = 0; i < 4; ++i) if (c->hst_p[i]) c->hipHostFree(c->hst_p[i]);
        if (c->mod) c->mod_unload(c->mod);
    } else if (c->kind == GPUKC_BACKEND_CUDA && c->cu_ctx) {
        c->cuCtxSetCurrent(c->cu_ctx);
        for (int i = 0; i < 6; ++i) if (c->dev_p[i]) c->cuMemFree(c->dev_p[i]);
        if (c->cuMemFreeHost) for (int i = 0; i < 4; ++i) if (c->hst_p[i]) c->cuMemFreeHost(c->hst_p[i]);
        if (c->mod) c->mod_unload(c->mod);
        c->cuDevicePrimaryCtxRelease(c->cu_dev);
    }
    if (c->lib) dlclose(c->lib);
    c->lib = c->mod = c->fn = c->cu_ctx = nullptr;
    std::memset(c->dev_p, 0, sizeof(c->dev_p)); std::memset(c->dev_c, 0, sizeof(c->dev_c));
    std::memset(c->hst_p, 0, sizeof(c->hst_p)); std::memset(c->hst_c, 0, sizeof(c->hst_c));
}

extern "C" {

GpukcContext* gpukc_create(GpukcBackendKind backend, const char* kernel_path) {
    auto* c = new GpukcContext();
    auto set_cpu = [&]() {
        unsigned nt = std::max<unsigned>(std::thread::hardware_concurrency(), 1u);
        c->kind = GPUKC_BACKEND_CPU; c->bname = "CPU Reference"; c->dname = "Host CPU (" + std::to_string(nt) + " threads)"; c->max_workers = nt;
    };
    bool ok = (backend == GPUKC_BACKEND_HIP) ? init_gpu(c, true, kernel_path) :
              (backend == GPUKC_BACKEND_CUDA) ? init_gpu(c, false, kernel_path) :
              (backend == GPUKC_BACKEND_CPU) ? (set_cpu(), true) :
              (init_gpu(c, true, kernel_path) || (cleanup_gpu(c), init_gpu(c, false, kernel_path)) || (cleanup_gpu(c), set_cpu(), true));
    if (!ok) { cleanup_gpu(c); delete c; return nullptr; }
    return c;
}
void gpukc_destroy(GpukcContext* c) { if (c) { cleanup_gpu(c); delete c; } }
const char* gpukc_backend_name(const GpukcContext* c) { return c ? c->bname.c_str() : "None"; }
const char* gpukc_device_name(const GpukcContext* c)  { return c ? c->dname.c_str() : "None"; }

void* gpukc_alloc_pinned(GpukcContext* c, size_t bytes) {
    if (!c || !bytes) return nullptr;
    void* p = nullptr;
    if (c->kind == GPUKC_BACKEND_HIP && c->hipHostMalloc) { if (c->hipHostMalloc(&p, bytes, 0) != 0) return nullptr; }
    else if (c->kind == GPUKC_BACKEND_CUDA && c->cuMemAllocHost) { if (c->cuMemAllocHost(&p, bytes) != 0) return nullptr; }
    else if (!(p = std::malloc(bytes))) return nullptr;
    c->user_pinned.push_back(p); return p;
}
void gpukc_free_pinned(GpukcContext* c, void* ptr) {
    if (!c || !ptr) return;
    auto it = std::find(c->user_pinned.begin(), c->user_pinned.end(), ptr);
    if (it != c->user_pinned.end()) { *it = c->user_pinned.back(); c->user_pinned.pop_back(); }
    if (c->kind == GPUKC_BACKEND_HIP && c->hipHostFree) c->hipHostFree(ptr);
    else if (c->kind == GPUKC_BACKEND_CUDA && c->cuMemFreeHost) c->cuMemFreeHost(ptr);
    else std::free(ptr);
}

GpukcStatus gpukc_compile_batch(
    GpukcContext* c, GpukcTargetKind target, const uint8_t* in_buf, size_t in_bytes,
    const GpukcKernelJob* jobs, uint32_t njobs, uint8_t* out_buf, size_t out_cap_bytes,
    GpukcKernelResult* res_out, GpukcBatchStats* stats)
{
    if (!c || !in_buf || !jobs || !out_buf || !res_out || uint32_t(target) > uint32_t(GPUKC_TARGET_SM90) ||
        out_cap_bytes > 0xFFFFFFFFull || (reinterpret_cast<uintptr_t>(out_buf) & 3u))
        return GPUKC_ERR_INVALID_ARG;
    for (uint32_t i = 0; i < njobs; ++i)
        if (jobs[i].input_offset > in_bytes || jobs[i].input_size > in_bytes - jobs[i].input_offset) return GPUKC_ERR_INVALID_ARG;
    if (!njobs) { if (stats) *stats = {}; return GPUKC_OK; }

    auto t0 = Clock::now();
    uint32_t workers = std::min(njobs, c->max_workers), tgt = uint32_t(target), ocap32 = uint32_t(out_cap_bytes), out_written = 0;
    uint32_t align = (target <= GPUKC_TARGET_RDNA4) ? 4u : 16u;
    double up_ms = 0, kern_ms = 0, dn_ms = 0;
    auto calc_written = [&]() -> uint32_t {
        uint32_t hi = 0;
        for (uint32_t i = 0; i < njobs; ++i)
            if (res_out[i].status == GPUKC_OK) hi = std::max(hi, res_out[i].output_offset + ((res_out[i].output_bytes + align - 1u) & ~(align - 1u)));
        return hi;
    };

    if (c->kind == GPUKC_BACKEND_CPU) {
        std::atomic<uint32_t> nxt{0}; uint64_t cursor = 0;
        auto run = [&]() { auto sc = std::make_unique<gpukc::Scratch>(); for (uint32_t i = nxt.fetch_add(1, std::memory_order_relaxed); i < njobs; i = nxt.fetch_add(1, std::memory_order_relaxed)) sc->compile_one(in_buf, jobs[i], tgt, out_buf, ocap32, &cursor, res_out[i]); };
        if (workers <= 1) run();
        else { std::vector<std::thread> ths; ths.reserve(workers); for (uint32_t t = 0; t < workers; ++t) ths.emplace_back(run); for (auto& th : ths) th.join(); }
        out_written = calc_written(); kern_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    } else {
        if (c->kind == GPUKC_BACKEND_CUDA && c->cuCtxSetCurrent(c->cu_ctx) != 0) return GPUKC_ERR_GPU_RUNTIME;
        size_t need[6] = {size_t(workers) * sizeof(gpukc::Scratch), in_bytes, size_t(njobs) * sizeof(GpukcKernelJob), out_cap_bytes, 16, size_t(njobs) * sizeof(GpukcKernelResult)};
        for (int i = 0; i < 6; ++i) if (!ensure_dev(c, i, need[i])) return GPUKC_ERR_GPU_RUNTIME;
        uint64_t zero = 0;
        if (!stage_copy(c, 0, c->dev_p[1], const_cast<uint8_t*>(in_buf), in_bytes, true) ||
            !stage_copy(c, 1, c->dev_p[2], const_cast<GpukcKernelJob*>(jobs), need[2], true) ||
            (c->kind == GPUKC_BACKEND_HIP ? c->hipMemcpy(reinterpret_cast<void*>(c->dev_p[4]), &zero, 8, 1) != 0 : c->cuMemcpyHtoD(c->dev_p[4], &zero, 8) != 0))
            return GPUKC_ERR_GPU_RUNTIME;
        auto t1 = Clock::now();
        void* args[] = {&c->dev_p[1], &c->dev_p[2], &njobs, &tgt, &c->dev_p[3], &ocap32, &c->dev_p[4], &c->dev_p[5], &c->dev_p[0], &workers};
        int err = c->launch(c->fn, (workers + c->block_sz - 1u) / c->block_sz, 1, 1, c->block_sz, 1, 1, 0, nullptr, args, nullptr) || c->sync();
        auto t2 = Clock::now();
        if (err != 0 || !stage_copy(c, 3, c->dev_p[5], res_out, need[5], false)) return GPUKC_ERR_GPU_RUNTIME;
        out_written = calc_written();
        if (out_written && !stage_copy(c, 2, c->dev_p[3], out_buf, out_written, false)) return GPUKC_ERR_GPU_RUNTIME;
        auto t3 = Clock::now();
        up_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        kern_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        dn_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
    if (stats) {
        uint32_t ok = 0, fail = 0; for (uint32_t i = 0; i < njobs; ++i) (res_out[i].status == GPUKC_OK ? ok : fail)++;
        *stats = {up_ms, kern_ms, dn_ms, up_ms + kern_ms + dn_ms, ok, fail, c->block_sz, workers, out_written};
    }
    return GPUKC_OK;
}

size_t gpukc_hsaco_size(const GpukcKernelResult* res) { return res ? gpukc::build_hsaco(GPUKC_TARGET_RDNA3, nullptr, res).size() : 0; }
size_t gpukc_wrap_hsaco(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res, uint8_t* out_elf, size_t out_cap) {
    if (!code || !res || target > GPUKC_TARGET_RDNA4 || (res->output_bytes & 3u)) return 0;
    auto elf = gpukc::build_hsaco(target, code, res);
    if (!out_elf) return elf.size();
    if (elf.size() > out_cap) return 0;
    std::memcpy(out_elf, elf.data(), elf.size()); return elf.size();
}
size_t gpukc_cubin_size(const GpukcKernelResult* res) { return res ? (gpukc::build_cubin(GPUKC_TARGET_SM90, nullptr, res).size() + (res->output_bytes / 16u) * 4u + 128u) : 0; }
size_t gpukc_wrap_cubin(GpukcTargetKind target, const uint8_t* code, const GpukcKernelResult* res, uint8_t* out_elf, size_t out_cap) {
    if (!code || !res || target < GPUKC_TARGET_SM75 || target > GPUKC_TARGET_SM90 || (res->output_bytes & 15u)) return 0;
    auto elf = gpukc::build_cubin(target, code, res);
    if (!out_elf) return elf.size();
    if (elf.size() > out_cap) return 0;
    std::memcpy(out_elf, elf.data(), elf.size()); return elf.size();
}

} // extern "C"
