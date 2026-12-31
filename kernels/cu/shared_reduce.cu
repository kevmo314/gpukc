extern "C" __global__ void shared_reduce(const float* __restrict__ in, float* __restrict__ out, unsigned int n) {
    __shared__ float sm[256];
    unsigned int tid = threadIdx.x;
    unsigned int gid = blockIdx.x * blockDim.x + tid;
    sm[tid] = (gid < n) ? in[gid] : 0.0f;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = sm[0];
}
