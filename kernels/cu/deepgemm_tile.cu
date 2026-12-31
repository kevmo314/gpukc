#include <stdint.h>

// DeepGEMM-style block-scaled register-tiled GEMM (BM=64, BN=64, BK=16, 4x4 thread tile)
// C[M, N] = sum_{kb} (scaleA[m_blk, kb] * scaleB[kb, n_blk]) * (A_tile * B_tile)
// Grid: (N/64, M/64), Block: (16, 16)
extern "C" __global__ void deepgemm_tile(
    const float* __restrict__ A,
    const float* __restrict__ B,
    const float* __restrict__ scaleA,
    const float* __restrict__ scaleB,
    float* __restrict__ C,
    uint32_t M, uint32_t N, uint32_t K)
{
    __shared__ float As[16][64];
    __shared__ float Bs[16][64];

    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;
    const uint32_t bx = blockIdx.x;
    const uint32_t by = blockIdx.y;
    const uint32_t row0 = by * 64u;
    const uint32_t col0 = bx * 64u;
    const uint32_t nkb  = K >> 4;
    const uint32_t nnb  = N >> 6;

    float out[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r)
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            out[r][c] = 0.0f;

    #pragma unroll 1
    for (uint32_t kb = 0; kb < nkb; ++kb) {
        const uint32_t k0 = kb * 16u;
        // Load A tile (64x16) transposed into As[16][64] for contiguous 4-wide LDS.128
        #pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            uint32_t ar = ty + r * 16u;
            As[tx][ar] = A[(row0 + ar) * K + (k0 + tx)];
        }
        // Load B tile (16x64) into Bs[16][64] for contiguous 4-wide LDS.128
        #pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
            uint32_t bc = tx + c * 16u;
            Bs[ty][bc] = B[(k0 + ty) * N + (col0 + bc)];
        }
        __syncthreads();

        float acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                acc[r][c] = 0.0f;

        #pragma unroll 1
        for (uint32_t k = 0; k < 16u; ++k) {
            float4 av = *reinterpret_cast<const float4*>(&As[k][ty * 4u]);
            float4 bv = *reinterpret_cast<const float4*>(&Bs[k][tx * 4u]);
            float a0 = av.x, a1 = av.y, a2 = av.z, a3 = av.w;
            float b0 = bv.x, b1 = bv.y, b2 = bv.z, b3 = bv.w;
            acc[0][0] = fmaf(a0, b0, acc[0][0]); acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]); acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]); acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]); acc[1][3] = fmaf(a1, b3, acc[1][3]);
            acc[2][0] = fmaf(a2, b0, acc[2][0]); acc[2][1] = fmaf(a2, b1, acc[2][1]);
            acc[2][2] = fmaf(a2, b2, acc[2][2]); acc[2][3] = fmaf(a2, b3, acc[2][3]);
            acc[3][0] = fmaf(a3, b0, acc[3][0]); acc[3][1] = fmaf(a3, b1, acc[3][1]);
            acc[3][2] = fmaf(a3, b2, acc[3][2]); acc[3][3] = fmaf(a3, b3, acc[3][3]);
        }

        // DeepGEMM-style per-block scale promotion
        float sc = scaleA[by * nkb + kb] * scaleB[kb * nnb + bx];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                out[r][c] = fmaf(sc, acc[r][c], out[r][c]);

        __syncthreads();
    }

    #pragma unroll
    for (uint32_t r = 0; r < 4; ++r) {
        uint32_t gr = row0 + ty * 4u + r;
        #pragma unroll
        for (uint32_t c = 0; c < 4; ++c) {
            uint32_t gc = col0 + tx * 4u + c;
            C[gr * N + gc] = out[r][c];
        }
    }
}
