extern "C" __global__ void nbody_step(const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
                                      float* __restrict__ ax, float* __restrict__ ay, float* __restrict__ az,
                                      float eps2, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float xi = px[i], yi = py[i], zi = pz[i];
    float fx = 0.0f, fy = 0.0f, fz = 0.0f;
    for (unsigned int j = 0; j < n; ++j) {
        float dx = px[j] - xi;
        float dy = py[j] - yi;
        float dz = pz[j] - zi;
        float d2 = fmaf(dx, dx, fmaf(dy, dy, fmaf(dz, dz, eps2)));
        float inv = rsqrtf(d2);
        float inv3 = inv * inv * inv;
        fx = fmaf(dx, inv3, fx);
        fy = fmaf(dy, inv3, fy);
        fz = fmaf(dz, inv3, fz);
    }
    ax[i] = fx; ay[i] = fy; az[i] = fz;
}
