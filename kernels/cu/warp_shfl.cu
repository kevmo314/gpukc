extern "C" __global__ void warp_shfl(const float* __restrict__ in, float* __restrict__ out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = in[i];
    float s = v;
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 16);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 8);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
    s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
    float d1 = __shfl_down_sync(0xFFFFFFFFu, v, 1);
    float b0 = __shfl_sync(0xFFFFFFFFu, v, 0);
    unsigned int lane;
    asm("mov.u32 %0, %%laneid;" : "=r"(lane));
    out[i] = s + d1 + b0 + (float)lane * 0.01f;
}
