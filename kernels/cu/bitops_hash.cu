extern "C" __global__ void bitops_hash(const unsigned int* __restrict__ in, unsigned int* __restrict__ out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int x = in[i] ^ (i * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    unsigned int hi = __umulhi(x, 0xC2B2AE35u);
    unsigned int pc = __popc(x);
    unsigned int rv = __brev(x);
    unsigned int lz = __clz(x | 1u);
    unsigned int ext = (x >> 5) & 0x3FFu;
    unsigned int ins = (rv & ~0x3FF00u) | ((ext & 0x3FFu) << 8);
    out[i] = (hi ^ ins) + (pc << 16) + lz;
}
