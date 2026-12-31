extern "C" __global__ void atomic_hist(const unsigned int* __restrict__ data, unsigned int* __restrict__ hist, unsigned int* __restrict__ stats, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int v = data[i];
    unsigned int bin = v & 15u;
    atomicAdd(&hist[bin], 1u);
    atomicMin(&stats[0], v);
    atomicMax(&stats[1], v);
    atomicOr(&stats[2], v);
    atomicAnd(&stats[3], v);
    atomicXor(&stats[4], v);
}
