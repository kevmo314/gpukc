extern "C" __global__ void conv1d_2d_grid(const float* __restrict__ in, const float* __restrict__ filt, float* __restrict__ out, unsigned int width, unsigned int rows) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y;
    if (x >= width || y >= rows) return;
    unsigned int base = y * width;
    float acc = 0.0f;
    for (int k = -2; k <= 2; ++k) {
        int xi = (int)x + k;
        int xc = xi < 0 ? 0 : (xi >= (int)width ? (int)width - 1 : xi);
        acc = fmaf(in[base + (unsigned int)xc], filt[k + 2], acc);
    }
    unsigned int q = (x + y * gridDim.x) / 7u;
    unsigned int r = (x + y * gridDim.x) % 7u;
    out[base + x] = acc + (float)(q & 3u) * 0.01f + (float)r * 0.001f;
}
