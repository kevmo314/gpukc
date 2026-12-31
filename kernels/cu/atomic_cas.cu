extern "C" __global__ void atomic_cas(const unsigned int* __restrict__ vals, unsigned int* __restrict__ acc, unsigned int* __restrict__ last, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int v = vals[i];
    unsigned int old = acc[0];
    while (true) {
        unsigned int assumed = old;
        unsigned int next = assumed + v;
        old = atomicCAS(&acc[0], assumed, next);
        if (old == assumed) break;
    }
    atomicExch(&last[i & 7u], v);
}
