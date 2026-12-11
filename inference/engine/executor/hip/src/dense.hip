// LFM2 activation boundaries round to bfloat16.
__device__ float activation(float x) {
    unsigned bits = __float_as_uint(x);
    return __uint_as_float((bits + 0x7fffu + ((bits >> 16) & 1u)) & 0xffff0000u);
}

extern "C" __global__ void embedding(const byte *w, unsigned type, unsigned row,
                                     unsigned width, float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) out[i] = activation(element(w, (unsigned long long)row * width + i, type));
}

extern "C" __global__ void rms(const float *x, const float *weight, unsigned width,
                               float epsilon, float *out) {
    float sum = 0;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x) sum = fmaf(x[i], x[i], sum);
    __shared__ float partial[128];
    float scale = rsqrtf(reduce_sum(sum, partial) / width + epsilon);
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        out[i] = activation(x[i] * scale * weight[i]);
}

extern "C" __global__ void silu_gate(float *gate, const float *up, unsigned width) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        float g = gate[i];
        gate[i] = activation((g / (1.f + expf(-g))) * up[i]);
    }
}

extern "C" __global__ void short_conv(const float *b, const float *c, const float *x,
                                      const float *weight, unsigned width, unsigned taps,
                                      unsigned pos, float *history, float *out) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width) return;
    float value = b[i] * x[i];
    float sum = 0;
    for (unsigned t = 0; t < taps; ++t) {
        unsigned back = taps - 1 - t;
        float v = !back ? value : back > pos ? 0.f : history[((pos-back) % taps) * width + i];
        sum = fmaf(weight[i * taps + t], v, sum);
    }
    history[(pos % taps) * width + i] = value;
    out[i] = activation(sum * c[i]);
}

// Q and K are normalized separately per head, then rotated in half-split pairs.
extern "C" __global__ void head_rope(const float *x, const float *weight,
                                     const float *frequencies, unsigned width, float epsilon,
                                     unsigned pos, float *out) {
    unsigned h = blockIdx.x * width;
    float sum = 0;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        sum = fmaf(x[h+i], x[h+i], sum);
    __shared__ float partial[128];
    float scale = rsqrtf(reduce_sum(sum, partial) / width + epsilon);
    for (unsigned i = threadIdx.x; i < width / 2; i += blockDim.x) {
        unsigned j = i + width / 2;
        float a = x[h+i] * scale * weight[i], b = x[h+j] * scale * weight[j];
        float sine, cosine;
        sincosf(pos * frequencies[i], &sine, &cosine);
        out[h+i] = activation(a * cosine - b * sine);
        out[h+j] = activation(a * sine + b * cosine);
    }
}

extern "C" __global__ void save_values(const float *value, unsigned width, float *cache) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) cache[i] = activation(value[i]);
}

extern "C" __global__ void attention_scores(const float *q, const float *keys, unsigned width,
                                       unsigned groups, unsigned kv_width, unsigned length,
                                       float scale, float *scores) {
    unsigned head = blockIdx.y, pos = blockIdx.x;
    unsigned long long k = (unsigned long long)pos * kv_width + (head / groups) * width;
    float sum = 0;
    for (unsigned i = threadIdx.x; i < width; i += blockDim.x)
        sum = fmaf(q[head * width + i], keys[k+i], sum);
    __shared__ float partial[128];
    float score = reduce_sum(sum, partial) * scale;
    if (threadIdx.x == 0) scores[(unsigned long long)head * length + pos] = score;
}

extern "C" __global__ void attention_values(float *scores, const float *values, unsigned width,
                                       unsigned groups, unsigned kv_width, unsigned length,
                                       float *out) {
    unsigned head = blockIdx.x, lane = threadIdx.x;
    float *row = scores + (unsigned long long)head * length;
    __shared__ float partial[128];
    float peak = -__builtin_inff();
    for (unsigned p = lane; p < length; p += blockDim.x) peak = fmaxf(peak, row[p]);
    partial[lane] = peak;
    __syncthreads();
    for (unsigned step = blockDim.x / 2; step; step /= 2) {
        if (lane < step) partial[lane] = fmaxf(partial[lane], partial[lane + step]);
        __syncthreads();
    }
    peak = partial[0];
    __syncthreads();
    float sum = 0;
    for (unsigned p = lane; p < length; p += blockDim.x) {
        row[p] = expf(row[p] - peak);
        sum += row[p];
    }
    float inv = 1.f / reduce_sum(sum, partial);
    for (unsigned i = lane; i < width; i += blockDim.x) {
        unsigned channel = (head / groups) * width + i;
        float total = 0;
        for (unsigned p = 0; p < length; ++p)
            total = fmaf(row[p] * inv, values[(unsigned long long)p * kv_width + channel], total);
        out[head * width + i] = activation(total);
    }
}
