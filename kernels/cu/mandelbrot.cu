extern "C" __global__ void mandelbrot(unsigned int* __restrict__ out, unsigned int w, unsigned int h, unsigned int max_iter) {
    unsigned int x = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    float cr = ((float)x / (float)w) * 3.5f - 2.5f;
    float ci = ((float)y / (float)h) * 2.0f - 1.0f;
    float zr = 0.0f, zi = 0.0f;
    unsigned int it = 0;
    while (it < max_iter) {
        float zr2 = zr * zr, zi2 = zi * zi;
        if (zr2 + zi2 > 4.0f) break;
        zi = 2.0f * zr * zi + ci;
        zr = zr2 - zi2 + cr;
        it++;
    }
    out[y * w + x] = it;
}
