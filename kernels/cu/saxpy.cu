extern "C" __global__ void saxpy(const float* __restrict__ x, float* __restrict__ y, float alpha, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = fmaf(alpha, x[i], y[i]);
}
