extern "C" __global__ void branch_select(const float* __restrict__ a, const int* __restrict__ mode, float* __restrict__ out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    int m = mode[i];
    float r;
    if (m == 0) {
        r = fabsf(v) + 1.0f;
    } else if (m == 1) {
        r = fmaxf(-v, 0.25f);
    } else if (m == 2) {
        r = fminf(v * 2.0f, 3.0f);
    } else {
        r = (v > 0.0f) ? (v * v) : (-v * 0.5f);
    }
    out[i] = r;
}
