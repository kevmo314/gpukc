extern "C" __global__ void prefix_scan(const float* __restrict__ in, float* __restrict__ out, unsigned int n) {
    __shared__ float sm[256];
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + tid;
    sm[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();
    for (unsigned int off = 1; off < blockDim.x; off <<= 1) {
        float v = (tid >= off) ? sm[tid - off] : 0.0f;
        __syncthreads();
        sm[tid] += v;
        __syncthreads();
    }
    if (gid < n) out[gid] = sm[tid];
}
