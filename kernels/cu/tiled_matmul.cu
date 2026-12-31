extern "C" __global__ void tiled_matmul(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, unsigned int N) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];
    unsigned int row = blockIdx.y * 16 + threadIdx.y;
    unsigned int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0.0f;
    unsigned int tiles = (N + 15u) >> 4;
    for (unsigned int t = 0; t < tiles; ++t) {
        unsigned int ac = t * 16 + threadIdx.x;
        unsigned int br = t * 16 + threadIdx.y;
        As[threadIdx.y][threadIdx.x] = (row < N && ac < N) ? A[row * N + ac] : 0.0f;
        Bs[threadIdx.y][threadIdx.x] = (br < N && col < N) ? B[br * N + col] : 0.0f;
        __syncthreads();
        for (unsigned int k = 0; k < 16; ++k)
            acc = fmaf(As[threadIdx.y][k], Bs[k][threadIdx.x], acc);
        __syncthreads();
    }
    if (row < N && col < N) C[row * N + col] = acc;
}
