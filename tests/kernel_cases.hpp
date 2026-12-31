#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

static inline uint32_t f2u(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float    u2f(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

struct KernelArg {
    enum Kind { IN_BUF, OUT_BUF, U32, F32 } kind;
    uint32_t val; // buffer index or bit pattern
};

struct KernelCase {
    std::string name;
    uint32_t gx = 1, gy = 1, gz = 1, bx = 64, by = 1, bz = 1;
    std::vector<std::vector<uint32_t>> in_bufs;
    std::vector<std::vector<uint32_t>> out_init;
    std::vector<std::vector<uint32_t>> out_expect;
    std::vector<bool>                  out_is_float;
    std::vector<float>                 out_tol;
    std::vector<bool>                  out_any_in_set; // for atomicExch race check
    std::vector<KernelArg>             args;
};

static inline std::vector<KernelCase> build_kernel_cases() {
    std::vector<KernelCase> cs;

    // 1. vec_add
    {
        uint32_t n = 1024;
        KernelCase c; c.name = "vec_add"; c.gx = 16; c.bx = 64;
        std::vector<uint32_t> a(n), b(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) {
            float fa = float(i) * 0.25f - 10.0f, fb = float((i * 7u) % 53u) * 0.5f;
            a[i] = f2u(fa); b[i] = f2u(fb); exp[i] = f2u(fa + fb);
        }
        c.in_bufs = {a, b}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-5f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::IN_BUF,1},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 2. saxpy
    {
        uint32_t n = 1024; float alpha = 2.75f;
        KernelCase c; c.name = "saxpy"; c.gx = 16; c.bx = 64;
        std::vector<uint32_t> x(n), y(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) {
            float fx = float(i % 97) * 0.125f - 3.0f, fy = float(i % 31) * 0.5f;
            x[i] = f2u(fx); y[i] = f2u(fy); exp[i] = f2u(std::fmaf(alpha, fx, fy));
        }
        c.in_bufs = {x}; c.out_init = {y}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-4f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::F32,f2u(alpha)},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 3. fma_chain
    {
        uint32_t n = 512, iters = 12; float c0 = 0.73f, c1 = 0.29f;
        KernelCase c; c.name = "fma_chain"; c.gx = 8; c.bx = 64;
        std::vector<uint32_t> in(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) {
            float v = 0.1f + 0.001f * float(i);
            in[i] = f2u(v);
            float a = v, b = a * 0.5f + c0, d = a - c1;
            for (uint32_t k = 0; k < iters; ++k) {
                a = std::fmaf(a, c0, b); b = std::fmaf(b, c1, d);
                d = std::fmaf(d, a, c0); a = std::fmaf(a, d, c1);
            }
            exp[i] = f2u(a + b + d);
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-3f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::F32,f2u(c0)},{KernelArg::F32,f2u(c1)},{KernelArg::U32,iters},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 4. mandelbrot (2D grid & 2D block)
    {
        uint32_t w = 64, h = 64, max_it = 32;
        KernelCase c; c.name = "mandelbrot"; c.gx = 4; c.gy = 4; c.bx = 16; c.by = 16;
        std::vector<uint32_t> exp(w * h);
        for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
            float cr = (float(x) / float(w)) * 3.5f - 2.5f;
            float ci = (float(y) / float(h)) * 2.0f - 1.0f;
            float zr = 0.0f, zi = 0.0f; uint32_t it = 0;
            while (it < max_it) {
                float zr2 = zr * zr, zi2 = zi * zi;
                if (zr2 + zi2 > 4.0f) break;
                zi = 2.0f * zr * zi + ci; zr = zr2 - zi2 + cr; it++;
            }
            exp[y * w + x] = it;
        }
        c.out_init = {std::vector<uint32_t>(w * h, 0)}; c.out_expect = {exp};
        c.out_is_float = {false}; c.out_tol = {0}; c.out_any_in_set = {false};
        c.args = {{KernelArg::OUT_BUF,0},{KernelArg::U32,w},{KernelArg::U32,h},{KernelArg::U32,max_it}};
        cs.push_back(std::move(c));
    }

    // 5. branch_select
    {
        uint32_t n = 512;
        KernelCase c; c.name = "branch_select"; c.gx = 8; c.bx = 64;
        std::vector<uint32_t> a(n), mode(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) {
            float v = float(int(i % 21) - 10) * 0.35f;
            int m = int(i & 3u);
            a[i] = f2u(v); mode[i] = uint32_t(m);
            float r = (m == 0) ? (std::fabs(v) + 1.0f) :
                      (m == 1) ? std::fmax(-v, 0.25f) :
                      (m == 2) ? std::fmin(v * 2.0f, 3.0f) :
                                 ((v > 0.0f) ? (v * v) : (-v * 0.5f));
            exp[i] = f2u(r);
        }
        c.in_bufs = {a, mode}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-5f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::IN_BUF,1},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 6. bitops_hash
    {
        uint32_t n = 512;
        KernelCase c; c.name = "bitops_hash"; c.gx = 8; c.bx = 64;
        std::vector<uint32_t> in(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t v = i * 2654435761u + 17u;
            in[i] = v;
            uint32_t x = v ^ (i * 0x9E3779B9u);
            x ^= x >> 16; x *= 0x85EBCA6Bu; x ^= x >> 13;
            uint32_t hi = uint32_t((uint64_t(x) * 0xC2B2AE35ull) >> 32);
            uint32_t pc = uint32_t(__builtin_popcount(x));
            uint32_t rv = 0; for (int b = 0; b < 32; ++b) if (x & (1u << b)) rv |= (1u << (31 - b));
            uint32_t lz = uint32_t(__builtin_clz(x | 1u));
            uint32_t ext = (x >> 5) & 0x3FFu;
            uint32_t ins = (rv & ~0x3FF00u) | ((ext & 0x3FFu) << 8);
            exp[i] = (hi ^ ins) + (pc << 16) + lz;
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {false}; c.out_tol = {0}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 7. atomic_hist
    {
        uint32_t n = 512;
        KernelCase c; c.name = "atomic_hist"; c.gx = 8; c.bx = 64;
        std::vector<uint32_t> data(n), hist(16, 0), stats = {0xFFFFFFFFu, 0u, 0u, 0xFFFFFFFFu, 0u};
        std::vector<uint32_t> ehist(16, 0), estats = stats;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t v = (i * 37u + 13u) & 0xFFFFu;
            data[i] = v;
            ehist[v & 15u]++;
            estats[0] = std::min(estats[0], v);
            estats[1] = std::max(estats[1], v);
            estats[2] |= v;
            estats[3] &= v;
            estats[4] ^= v;
        }
        c.in_bufs = {data}; c.out_init = {hist, stats}; c.out_expect = {ehist, estats};
        c.out_is_float = {false, false}; c.out_tol = {0, 0}; c.out_any_in_set = {false, false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::OUT_BUF,1},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 8. atomic_cas
    {
        uint32_t n = 256;
        KernelCase c; c.name = "atomic_cas"; c.gx = 4; c.bx = 64;
        std::vector<uint32_t> vals(n); uint32_t sum = 0;
        for (uint32_t i = 0; i < n; ++i) { vals[i] = (i % 19u) + 1u; sum += vals[i]; }
        c.in_bufs = {vals};
        c.out_init = {std::vector<uint32_t>(1, 0), std::vector<uint32_t>(8, 0)};
        c.out_expect = {std::vector<uint32_t>{sum}, vals}; // out[1]: each slot must be one of vals[]
        c.out_is_float = {false, false}; c.out_tol = {0, 0}; c.out_any_in_set = {false, true};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::OUT_BUF,1},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 9. shared_reduce
    {
        uint32_t blocks = 4, bsz = 256, n = blocks * bsz;
        KernelCase c; c.name = "shared_reduce"; c.gx = blocks; c.bx = bsz;
        std::vector<uint32_t> in(n), exp(blocks);
        for (uint32_t b = 0; b < blocks; ++b) {
            float s = 0.0f;
            for (uint32_t t = 0; t < bsz; ++t) {
                float v = float((b * 13 + t) % 29) * 0.25f;
                in[b * bsz + t] = f2u(v); s += v;
            }
            exp[b] = f2u(s);
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(blocks, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-3f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 10. tiled_matmul (2D blocks 16x16, 2D grid, two __shared__ tiles)
    {
        uint32_t N = 48; // 3x3 tiles of 16x16
        KernelCase c; c.name = "tiled_matmul"; c.gx = 3; c.gy = 3; c.bx = 16; c.by = 16;
        std::vector<uint32_t> A(N * N), B(N * N), exp(N * N);
        for (uint32_t i = 0; i < N * N; ++i) {
            A[i] = f2u(float(int((i * 7) % 13) - 6) * 0.25f);
            B[i] = f2u(float(int((i * 11) % 17) - 8) * 0.25f);
        }
        for (uint32_t r = 0; r < N; ++r) for (uint32_t col = 0; col < N; ++col) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < N; ++k) acc = std::fmaf(u2f(A[r * N + k]), u2f(B[k * N + col]), acc);
            exp[r * N + col] = f2u(acc);
        }
        c.in_bufs = {A, B}; c.out_init = {std::vector<uint32_t>(N * N, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-3f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::IN_BUF,1},{KernelArg::OUT_BUF,0},{KernelArg::U32,N}};
        cs.push_back(std::move(c));
    }

    // 11. trig_math
    {
        uint32_t n = 512;
        KernelCase c; c.name = "trig_math"; c.gx = 8; c.bx = 64;
        std::vector<uint32_t> in(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) {
            float x = -3.0f + 6.0f * (float(i) / float(n));
            in[i] = f2u(x);
            float s = std::sin(x), co = std::cos(x), a = std::fabs(x) + 1.0f;
            float res = s + co + std::sqrt(a) + 1.0f / std::sqrt(a) + std::exp(s * 0.5f) + std::log2(a) + 1.0f / a;
            exp[i] = f2u(res);
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-3f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 12. warp_shfl
    {
        uint32_t n = 256;
        KernelCase c; c.name = "warp_shfl"; c.gx = 4; c.bx = 64;
        std::vector<uint32_t> in(n), exp(n);
        for (uint32_t i = 0; i < n; ++i) in[i] = f2u(float((i % 32) + 1) * 0.5f + float(i / 32));
        for (uint32_t w = 0; w < n; w += 32) {
            float sum = 0.0f; for (uint32_t l = 0; l < 32; ++l) sum += u2f(in[w + l]);
            float b0 = u2f(in[w]);
            for (uint32_t l = 0; l < 32; ++l) {
                float d1 = u2f(in[w + (l < 31 ? l + 1 : l)]);
                exp[w + l] = f2u(sum + d1 + b0 + float(l) * 0.01f);
            }
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-3f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 13. conv1d_2d_grid
    {
        uint32_t width = 128, rows = 8;
        KernelCase c; c.name = "conv1d_2d_grid"; c.gx = 2; c.gy = rows; c.bx = 64; c.by = 1;
        std::vector<uint32_t> in(width * rows), filt = {f2u(0.1f), f2u(0.2f), f2u(0.4f), f2u(0.2f), f2u(0.1f)}, exp(width * rows);
        for (uint32_t i = 0; i < width * rows; ++i) in[i] = f2u(float(i % 41) * 0.25f - 2.0f);
        for (uint32_t y = 0; y < rows; ++y) for (uint32_t x = 0; x < width; ++x) {
            float acc = 0.0f;
            for (int k = -2; k <= 2; ++k) {
                int xc = std::max(0, std::min(int(width) - 1, int(x) + k));
                acc = std::fmaf(u2f(in[y * width + uint32_t(xc)]), u2f(filt[k + 2]), acc);
            }
            uint32_t q = (x + y * c.gx) / 7u, r = (x + y * c.gx) % 7u;
            exp[y * width + x] = f2u(acc + float(q & 3u) * 0.01f + float(r) * 0.001f);
        }
        c.in_bufs = {in, filt}; c.out_init = {std::vector<uint32_t>(width * rows, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-4f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::IN_BUF,1},{KernelArg::OUT_BUF,0},{KernelArg::U32,width},{KernelArg::U32,rows}};
        cs.push_back(std::move(c));
    }

    // 14. prefix_scan
    {
        uint32_t blocks = 2, bsz = 256, n = blocks * bsz;
        KernelCase c; c.name = "prefix_scan"; c.gx = blocks; c.bx = bsz;
        std::vector<uint32_t> in(n), exp(n);
        for (uint32_t b = 0; b < blocks; ++b) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < bsz; ++t) {
                float v = float((t % 7) + 1) * 0.25f;
                in[b * bsz + t] = f2u(v); acc += v; exp[b * bsz + t] = f2u(acc);
            }
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(n, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-3f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 15. nbody_step
    {
        uint32_t n = 128; float eps2 = 0.05f;
        KernelCase c; c.name = "nbody_step"; c.gx = 2; c.bx = 64;
        std::vector<uint32_t> px(n), py(n), pz(n), ex(n), ey(n), ez(n);
        for (uint32_t i = 0; i < n; ++i) {
            px[i] = f2u(std::sin(float(i) * 0.3f));
            py[i] = f2u(std::cos(float(i) * 0.5f));
            pz[i] = f2u(float(i % 17) * 0.1f - 0.8f);
        }
        for (uint32_t i = 0; i < n; ++i) {
            float xi = u2f(px[i]), yi = u2f(py[i]), zi = u2f(pz[i]), fx = 0, fy = 0, fz = 0;
            for (uint32_t j = 0; j < n; ++j) {
                float dx = u2f(px[j]) - xi, dy = u2f(py[j]) - yi, dz = u2f(pz[j]) - zi;
                float d2 = dx * dx + dy * dy + dz * dz + eps2;
                float inv = 1.0f / std::sqrt(d2), inv3 = inv * inv * inv;
                fx += dx * inv3; fy += dy * inv3; fz += dz * inv3;
            }
            ex[i] = f2u(fx); ey[i] = f2u(fy); ez[i] = f2u(fz);
        }
        c.in_bufs = {px, py, pz};
        c.out_init = {std::vector<uint32_t>(n, 0), std::vector<uint32_t>(n, 0), std::vector<uint32_t>(n, 0)};
        c.out_expect = {ex, ey, ez};
        c.out_is_float = {true, true, true}; c.out_tol = {2e-2f, 2e-2f, 2e-2f}; c.out_any_in_set = {false, false, false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::IN_BUF,1},{KernelArg::IN_BUF,2},
                  {KernelArg::OUT_BUF,0},{KernelArg::OUT_BUF,1},{KernelArg::OUT_BUF,2},
                  {KernelArg::F32,f2u(eps2)},{KernelArg::U32,n}};
        cs.push_back(std::move(c));
    }

    // 16. softmax_row
    {
        uint32_t rows = 4, cols = 200; // cols < blockDim.x (256) tests bounds + shared reduce + exp + div
        KernelCase c; c.name = "softmax_row"; c.gx = rows; c.bx = 256;
        std::vector<uint32_t> in(rows * cols), exp(rows * cols);
        for (uint32_t r = 0; r < rows; ++r) {
            float mx = -1e30f;
            for (uint32_t j = 0; j < cols; ++j) {
                float v = std::sin(float(r * 31 + j) * 0.17f) * 2.5f;
                in[r * cols + j] = f2u(v); mx = std::max(mx, v);
            }
            float s = 0.0f;
            for (uint32_t j = 0; j < cols; ++j) s += std::exp(u2f(in[r * cols + j]) - mx);
            for (uint32_t j = 0; j < cols; ++j) exp[r * cols + j] = f2u(std::exp(u2f(in[r * cols + j]) - mx) / s);
        }
        c.in_bufs = {in}; c.out_init = {std::vector<uint32_t>(rows * cols, 0)}; c.out_expect = {exp};
        c.out_is_float = {true}; c.out_tol = {1e-4f}; c.out_any_in_set = {false};
        c.args = {{KernelArg::IN_BUF,0},{KernelArg::OUT_BUF,0},{KernelArg::U32,cols}};
        cs.push_back(std::move(c));
    }

    return cs;
}

static inline bool verify_case(const KernelCase& sc, const std::vector<std::vector<uint32_t>>& got, float& max_err, int& bad_buf, int& bad_idx) {
    max_err = 0.0f; bad_buf = -1; bad_idx = -1;
    for (size_t b = 0; b < sc.out_expect.size(); ++b) {
        if (sc.out_any_in_set[b]) {
            for (size_t k = 0; k < got[b].size(); ++k) {
                if (std::find(sc.out_expect[b].begin(), sc.out_expect[b].end(), got[b][k]) == sc.out_expect[b].end()) {
                    bad_buf = int(b); bad_idx = int(k); return false;
                }
            }
            continue;
        }
        for (size_t k = 0; k < sc.out_expect[b].size(); ++k) {
            if (sc.out_is_float[b]) {
                float a = u2f(got[b][k]), e = u2f(sc.out_expect[b][k]), d = std::fabs(a - e);
                if (d > max_err) max_err = d;
                if (std::isnan(a) || d > sc.out_tol[b]) { bad_buf = int(b); bad_idx = int(k); return false; }
            } else if (got[b][k] != sc.out_expect[b][k]) {
                bad_buf = int(b); bad_idx = int(k); return false;
            }
        }
    }
    return true;
}
