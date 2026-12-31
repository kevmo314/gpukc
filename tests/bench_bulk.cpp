#include <gpukc.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace fs = std::filesystem;

static const char* tname(GpukcTargetKind t) {
    static const char* N[] = {"RDNA2", "RDNA3", "RDNA4", "SASS sm_75", "SASS sm_80", "SASS sm_86", "SASS sm_89"};
    return N[uint32_t(t)];
}

static void bench(GpukcContext* ctx, GpukcTargetKind target,
                  const std::vector<std::vector<uint8_t>>& corpus, bool coherent) {
    uint32_t avg_cap = (target <= GPUKC_TARGET_RDNA4) ? 2048u : 4096u;
    const uint32_t counts[] = {256, 1024, 4096, 8192, 16384};
    std::printf("\n--- %s (%s) | target=%s [%s, zero-copy pinned] ---\n",
                gpukc_backend_name(ctx), gpukc_device_name(ctx), tname(target),
                coherent ? "wave-coherent" : "interleaved");
    std::printf("%-8s %8s %8s %8s %8s %12s %12s %8s\n",
                "Kernels", "Up ms", "Kern ms", "Down ms", "E2E ms", "E2E k/sec", "Kern k/sec", "Out KB");
    for (uint32_t n : counts) {
        size_t in_bytes = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& s = corpus[coherent ? ((i / 64u) % corpus.size()) : (i % corpus.size())];
            in_bytes = ((in_bytes + 3u) & ~size_t(3u)) + s.size();
        }
        uint8_t* packed = static_cast<uint8_t*>(gpukc_alloc_pinned(ctx, in_bytes));
        GpukcKernelJob* jobs = static_cast<GpukcKernelJob*>(gpukc_alloc_pinned(ctx, size_t(n) * sizeof(GpukcKernelJob)));
        size_t out_cap = size_t(n) * avg_cap;
        uint8_t* out = static_cast<uint8_t*>(gpukc_alloc_pinned(ctx, out_cap));
        GpukcKernelResult* res = static_cast<GpukcKernelResult*>(gpukc_alloc_pinned(ctx, size_t(n) * sizeof(GpukcKernelResult)));

        size_t off = 0;
        for (uint32_t i = 0; i < n; ++i) {
            const auto& s = corpus[coherent ? ((i / 64u) % corpus.size()) : (i % corpus.size())];
            while (off & 3u) packed[off++] = 0;
            jobs[i] = {uint32_t(off), uint32_t(s.size())};
            std::memcpy(packed + off, s.data(), s.size());
            off += s.size();
        }
        GpukcBatchStats st{};
        gpukc_compile_batch(ctx, target, packed, off, jobs, n, out, out_cap, res, &st);
        gpukc_compile_batch(ctx, target, packed, off, jobs, n, out, out_cap, res, &st);
        double e2e_kps  = st.total_ms  > 0 ? n / (st.total_ms  / 1000.0) : 0;
        double kern_kps = st.kernel_ms > 0 ? n / (st.kernel_ms / 1000.0) : 0;
        std::printf("%-8u %8.3f %8.3f %8.3f %8.3f %12.0f %12.0f %8u  (%u/%u)\n",
                    n, st.upload_ms, st.kernel_ms, st.download_ms, st.total_ms, e2e_kps, kern_kps,
                    st.output_bytes_total >> 10, st.succeeded, n);
        gpukc_free_pinned(ctx, packed); gpukc_free_pinned(ctx, jobs);
        gpukc_free_pinned(ctx, out);    gpukc_free_pinned(ctx, res);
    }
}

int main() {
    std::vector<std::vector<uint8_t>> corpus;
    for (const auto& e : fs::directory_iterator("kernels/ptx")) {
        if (e.is_regular_file() && e.path().extension() == ".ptx") {
            std::ifstream f(e.path(), std::ios::binary | std::ios::ate);
            std::vector<uint8_t> b(size_t(f.tellg())); f.seekg(0);
            f.read(reinterpret_cast<char*>(b.data()), b.size());
            corpus.push_back(std::move(b));
        }
    }
    std::printf("=== gpukc End-to-End Bulk PTX-to-Native-ISA Benchmark (corpus=%zu PTX kernels) ===\n", corpus.size());
    if (GpukcContext* gpu = gpukc_create(GPUKC_BACKEND_AUTO, nullptr)) {
        if (std::strcmp(gpukc_backend_name(gpu), "CPU Reference") != 0) {
            bench(gpu, GPUKC_TARGET_RDNA3, corpus, false);
            bench(gpu, GPUKC_TARGET_RDNA3, corpus, true);
            bench(gpu, GPUKC_TARGET_SM89,  corpus, false);
            bench(gpu, GPUKC_TARGET_SM89,  corpus, true);
        }
        gpukc_destroy(gpu);
    }
    if (GpukcContext* cpu = gpukc_create(GPUKC_BACKEND_CPU, nullptr)) {
        bench(cpu, GPUKC_TARGET_RDNA3, corpus, false);
        bench(cpu, GPUKC_TARGET_SM89,  corpus, false);
        gpukc_destroy(cpu);
    }
    return 0;
}
