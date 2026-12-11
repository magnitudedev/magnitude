// One contiguous packed row per selected head, in n-gram hash order.
extern "C" __global__ void ple_unpack(const byte *rows, unsigned kind, unsigned count,
                                     const signed char *codebook, float *embedding) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    if (kind == 20) {  // GGML IQ4_NL: 32 values per 18-byte block.
        const byte *block = rows + (i / 32) * 18;
        unsigned code = (block[2 + i % 16] >> (4 * ((i % 32) / 16))) & 15;
        embedding[i] = (float)*(const _Float16 *)block * codebook[code];
    } else {
        embedding[i] = element(rows, i, kind);
    }
}

// All lanes consume the result before the next reduction reuses the shared array.
__device__ float ple_sum(float value, float *partial) {
    float sum = reduce_sum(value, partial);
    __syncthreads();
    return sum;
}

// One block per residual stream. The convolution only reads older initialized
// ring slots; a new request starts at position zero without clearing device memory.
extern "C" __global__ void ple_inject(
    float *residual, const float *keys, const float *value, const float *key_norm,
    const float *query_norm, const float *conv_norm, const byte *conv, unsigned conv_kind,
    unsigned hidden, unsigned taps, unsigned dilation, unsigned window,
    unsigned long long position, float eps, float *history) {
    unsigned stream = blockIdx.x, first = stream * hidden;
    unsigned long long wide = (unsigned long long)gridDim.x * hidden;
    float xx = 0.f, kk = 0.f, dot = 0.f;
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        unsigned i = first + c;
        float x = residual[i], k = keys[i];
        xx = fmaf(x, x, xx);
        kk = fmaf(k, k, kk);
        dot = fmaf(x * query_norm[i], k * key_norm[i], dot);
    }
    __shared__ float partial[128];
    float x_scale = rsqrtf(ple_sum(xx, partial) / hidden + eps);
    float k_scale = rsqrtf(ple_sum(kk, partial) / hidden + eps);
    float g = ple_sum(dot, partial) * x_scale * k_scale * rsqrtf((float)hidden);
    float signed_root = g == 0.f ? 0.f : copysignf(sqrtf(fmaxf(fabsf(g), 1.e-6f)), g);
    float gate = 1.f / (1.f + expf(-signed_root));

    float vv = 0.f;
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        float v = gate * value[c];
        vv = fmaf(v, v, vv);
    }
    float scale = rsqrtf(ple_sum(vv, partial) / hidden + eps);
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        unsigned i = first + c;
        float v = gate * value[c], current = scale * v * conv_norm[i], sum = 0.f;
        for (unsigned t = 0; t < taps; ++t) {
            unsigned back = (taps - 1 - t) * dilation;
            if (back <= position) {
                float h = back ? history[((position - back) % window) * wide + i] : current;
                sum = fmaf(element(conv, (unsigned long long)i * taps + t, conv_kind), h, sum);
            }
        }
        history[(position % window) * wide + i] = current;
        residual[i] += v + sum / (1.f + expf(-sum));
    }
}
