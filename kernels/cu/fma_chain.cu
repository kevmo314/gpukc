extern "C" __global__ void fma_chain(const float* __restrict__ in, float* __restrict__ out, float c0, float c1, unsigned int iters, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = in[i], b = a * 0.5f + c0, d = a - c1;
    for (unsigned int k = 0; k < iters; ++k) {
        a = fmaf(a, c0, b);
        b = fmaf(b, c1, d);
        d = fmaf(d, a, c0);
        a = fmaf(a, d, c1);
    }
    out[i] = a + b + d;
}
