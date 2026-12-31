#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))

#define __device__ __attribute__((device))
static __device__ inline unsigned int tid_x() { return __builtin_amdgcn_workitem_id_x(); }
static __device__ inline unsigned int tid_y() { return __builtin_amdgcn_workitem_id_y(); }
static __device__ inline unsigned int bdx()   { return __builtin_amdgcn_workgroup_size_x(); }
static __device__ inline unsigned int bdy()   { return __builtin_amdgcn_workgroup_size_y(); }
static __device__ inline unsigned int bix()   { return __builtin_amdgcn_workgroup_id_x(); }
static __device__ inline unsigned int biy()   { return __builtin_amdgcn_workgroup_id_y(); }
static __device__ inline void sync_wg() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}

extern "C" __global__ void vec_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ c, unsigned int n) {
    unsigned int i = bix() * bdx() + tid_x();
    if (i < n) c[i] = a[i] + b[i];
}

extern "C" __global__ void fma_chain(const float* __restrict__ in, float* __restrict__ out, float c0, float c1, unsigned int iters, unsigned int n) {
    unsigned int i = bix() * bdx() + tid_x();
    if (i >= n) return;
    float a = in[i], b = a * 0.5f + c0, d = a - c1;
    for (unsigned int k = 0; k < iters; ++k) {
        a = __builtin_fmaf(a, c0, b);
        b = __builtin_fmaf(b, c1, d);
        d = __builtin_fmaf(d, a, c0);
        a = __builtin_fmaf(a, d, c1);
    }
    out[i] = a + b + d;
}

extern "C" __global__ void mandelbrot(unsigned int* __restrict__ out, unsigned int w, unsigned int h, unsigned int max_iter) {
    unsigned int x = bix() * bdx() + tid_x();
    unsigned int y = biy() * bdy() + tid_y();
    if (x >= w || y >= h) return;
    float cr = ((float)x / (float)w) * 3.5f - 2.5f;
    float ci = ((float)y / (float)h) * 2.0f - 1.0f;
    float zr = 0.0f, zi = 0.0f;
    unsigned int it = 0;
    while (it < max_iter) {
        float zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        it++;
    }
    out[y * w + x] = it;
}

extern "C" __global__ void tiled_matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, unsigned int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    unsigned int tx = tid_x(), ty = tid_y();
    unsigned int row = biy() * 16 + ty;
    unsigned int col = bix() * 16 + tx;
    float acc = 0.0f;
    unsigned int tiles = (N + 15u) >> 4;
    for (unsigned int t = 0; t < tiles; ++t) {
        unsigned int ac = t * 16 + tx, br = t * 16 + ty;
        As[ty][tx] = (row < N && ac < N) ? A[row * N + ac] : 0.0f;
        Bs[ty][tx] = (br < N && col < N) ? B[br * N + col] : 0.0f;
        sync_wg();
        for (unsigned int k = 0; k < 16; ++k)
            acc = __builtin_fmaf(As[ty][k], Bs[k][tx], acc);
        sync_wg();
    }
    if (row < N && col < N) C[row * N + col] = acc;
}

extern "C" __global__ void trig_math(const float* __restrict__ in, float* __restrict__ out, unsigned int n) {
    unsigned int i = bix() * bdx() + tid_x();
    if (i >= n) return;
    float x = in[i];
    float t = x * 0.15915494309189535f;
    float s = __builtin_amdgcn_sinf(t);
    float c = __builtin_amdgcn_cosf(t);
    float a = __builtin_fabsf(x) + 1.0f;
    float sq = __builtin_sqrtf(a);
    float rsq = __builtin_amdgcn_rsqf(a);
    float e2 = __builtin_exp2f(s * 0.5f * 1.44269504f);
    float l2 = __builtin_log2f(a);
    float rc = __builtin_amdgcn_rcpf(a);
    out[i] = s + c + sq + rsq + e2 + l2 + rc;
}

extern "C" __global__ void nbody_step(const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
                                      float* __restrict__ ax, float* __restrict__ ay, float* __restrict__ az,
                                      float eps2, unsigned int n) {
    unsigned int i = bix() * bdx() + tid_x();
    if (i >= n) return;
    float xi = px[i], yi = py[i], zi = pz[i];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (unsigned int j = 0; j < n; ++j) {
        float dx = px[j] - xi, dy = py[j] - yi, dz = pz[j] - zi;
        float d2 = __builtin_fmaf(dx, dx, __builtin_fmaf(dy, dy, __builtin_fmaf(dz, dz, eps2)));
        float inv = __builtin_amdgcn_rsqf(d2);
        float inv3 = inv * inv * inv;
        fx = __builtin_fmaf(dx, inv3, fx);
        fy = __builtin_fmaf(dy, inv3, fy);
        fz = __builtin_fmaf(dz, inv3, fz);
    }
    ax[i] = fx; ay[i] = fy; az[i] = fz;
}

extern "C" __global__ void deepgemm_tile(
    const float* __restrict__ A, const float* __restrict__ B,
    const float* __restrict__ scaleA, const float* __restrict__ scaleB,
    float* __restrict__ C, unsigned int M, unsigned int N, unsigned int K)
{
    __shared__ float As[16][64];
    __shared__ float Bs[16][64];
    unsigned int tx = tid_x(), ty = tid_y(), bx = bix(), by = biy();
    unsigned int row0 = by * 64u, col0 = bx * 64u, nkb = K >> 4, nnb = N >> 6;
    float out[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c) out[r][c] = 0.0f;
    #pragma unroll 1
    for (unsigned int kb = 0; kb < nkb; ++kb) {
        unsigned int k0 = kb * 16u;
        #pragma unroll
        for (unsigned int r = 0; r < 4; ++r) { unsigned int ar = ty + r * 16u; As[tx][ar] = A[(row0 + ar) * K + (k0 + tx)]; }
        #pragma unroll
        for (unsigned int c = 0; c < 4; ++c) { unsigned int bc = tx + c * 16u; Bs[ty][bc] = B[(k0 + ty) * N + (col0 + bc)]; }
        sync_wg();
        float acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
        #pragma unroll 1
        for (unsigned int k = 0; k < 16u; ++k) {
            typedef float f4 __attribute__((ext_vector_type(4)));
            f4 av = *reinterpret_cast<const f4*>(&As[k][ty * 4u]);
            f4 bv = *reinterpret_cast<const f4*>(&Bs[k][tx * 4u]);
            float a0 = av[0], a1 = av[1], a2 = av[2], a3 = av[3];
            float b0 = bv[0], b1 = bv[1], b2 = bv[2], b3 = bv[3];
            acc[0][0] = __builtin_fmaf(a0, b0, acc[0][0]); acc[0][1] = __builtin_fmaf(a0, b1, acc[0][1]);
            acc[0][2] = __builtin_fmaf(a0, b2, acc[0][2]); acc[0][3] = __builtin_fmaf(a0, b3, acc[0][3]);
            acc[1][0] = __builtin_fmaf(a1, b0, acc[1][0]); acc[1][1] = __builtin_fmaf(a1, b1, acc[1][1]);
            acc[1][2] = __builtin_fmaf(a1, b2, acc[1][2]); acc[1][3] = __builtin_fmaf(a1, b3, acc[1][3]);
            acc[2][0] = __builtin_fmaf(a2, b0, acc[2][0]); acc[2][1] = __builtin_fmaf(a2, b1, acc[2][1]);
            acc[2][2] = __builtin_fmaf(a2, b2, acc[2][2]); acc[2][3] = __builtin_fmaf(a2, b3, acc[2][3]);
            acc[3][0] = __builtin_fmaf(a3, b0, acc[3][0]); acc[3][1] = __builtin_fmaf(a3, b1, acc[3][1]);
            acc[3][2] = __builtin_fmaf(a3, b2, acc[3][2]); acc[3][3] = __builtin_fmaf(a3, b3, acc[3][3]);
        }
        float sc = scaleA[by * nkb + kb] * scaleB[kb * nnb + bx];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c) out[r][c] = __builtin_fmaf(sc, acc[r][c], out[r][c]);
        sync_wg();
    }
    #pragma unroll
    for (unsigned int r = 0; r < 4; ++r)
        #pragma unroll
        for (unsigned int c = 0; c < 4; ++c) C[(row0 + ty * 4u + r) * N + (col0 + tx * 4u + c)] = out[r][c];
}
