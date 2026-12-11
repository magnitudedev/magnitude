// Scalar GGUF import and FP32 row projections shared by the HIP operators.
using byte = unsigned char;

__device__ float element(const byte *w, unsigned long long i, unsigned type) {
    if (type == 0) return ((const float *)w)[i];
    if (type == 1) return ((const _Float16 *)w)[i];
    if (type == 30) return __uint_as_float((unsigned)((const unsigned short *)w)[i] << 16); // BF16
#ifdef QWEN_QUANTS
    if (type==16 || type==17 || type==18 || type==20 || type==21 || type==22 || type==23 || type==42)
        return iq_element(w, i, type);
#endif
    unsigned k = i % 256;
    if (type == 12 || type == 13) { // GGML Q4_K
        const byte *b = w + (i / 256) * (type==13?176:144);
        const byte *s = b + 4;
        unsigned g = k / 32;
        unsigned scale = g < 4 ? (s[g] & 63) : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
        unsigned bias = g < 4 ? (s[g+4] & 63) : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
        unsigned q = (b[(type==13?48:16) + (k / 64) * 32 + k % 32] >> (4 * (g % 2))) & 15;
        if (type==13) q |= ((b[16+k%32]>>g)&1)<<4;
        return (float)((const _Float16 *)b)[0] * (int)(scale * q)
             - (float)((const _Float16 *)b)[1] * (int)bias;
    }
    // GGML Q6_K. The weight importer checks the encoding before dispatch.
    const byte *b = w + (i / 256) * 210;
    unsigned lo = (b[(k / 128) * 64 + k % 64] >> (4 * ((k / 64) % 2))) & 15;
    unsigned hi = (b[128 + (k / 128) * 32 + k % 32] >> (2 * ((k / 32) % 4))) & 3;
    int scale = ((const signed char *)(b + 192))[k / 16];
    return (float)*(const _Float16 *)(b + 208) * scale * ((int)(lo | (hi << 4)) - 32);
}

__device__ float reduce_sum(float value, float *tile) {
    unsigned lane = threadIdx.x;
    tile[lane] = value;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2; stride; stride /= 2) {
        if (lane < stride) tile[lane] += tile[lane + stride];
        __syncthreads();
    }
    return tile[0];
}

extern "C" __global__ void projection(const byte *w, unsigned type, const float *x,
                                      unsigned columns, float *out, unsigned add) {
    unsigned row = blockIdx.x;
    unsigned long long start = (unsigned long long)row * columns;
    float sum = 0;
    for (unsigned i = threadIdx.x; i < columns; i += blockDim.x)
        sum = fmaf(element(w, start + i, type), x[i], sum);
    __shared__ float partial[128];
    float result = reduce_sum(sum, partial);
    if (threadIdx.x == 0) out[row] = add ? out[row] + result : result;
}
