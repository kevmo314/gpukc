extern "C" __global__ void softmax_row(const float* __restrict__ in, float* __restrict__ out, unsigned int cols) {
    __shared__ float sm[256];
    unsigned int row = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int idx = row * cols + tid;
    float v = (tid < cols) ? in[idx] : -1e30f;
    sm[tid] = v;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] = fmaxf(sm[tid], sm[tid + s]);
        __syncthreads();
    }
    float mx = sm[0];
    __syncthreads();
    float e = (tid < cols) ? __expf(v - mx) : 0.0f;
    sm[tid] = e;
    __syncthreads();
    for (unsigned int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) sm[tid] += sm[tid + s];
        __syncthreads();
    }
    float inv_sum = __fdividef(1.0f, sm[0]);
    if (tid < cols) out[idx] = e * inv_sum;
}
