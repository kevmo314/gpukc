extern "C" __global__ void trig_math(const float* __restrict__ in, float* __restrict__ out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float x = in[i];
    float s = __sinf(x);
    float c = __cosf(x);
    float a = fabsf(x) + 1.0f;
    float sq = __fsqrt_rn(a);
    float rsq = rsqrtf(a);
    float e2 = __expf(s * 0.5f);
    float l2 = __log2f(a);
    float rc = __fdividef(1.0f, a);
    out[i] = s + c + sq + rsq + e2 + l2 + rc;
}
