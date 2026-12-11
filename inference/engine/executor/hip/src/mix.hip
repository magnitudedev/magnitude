// Qwen4's low-rank mix is defined in FP32 over the residual streams.
extern "C" __global__ void stream_norm(const float *res, const float *norm, unsigned hidden,
                                       float epsilon, float *normalized) {
    unsigned first = blockIdx.x * hidden;
    float sum = 0.f;
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        float v = res[first + c];
        sum = fmaf(v, v, sum);
    }
    __shared__ float partial[128];
    float scale = rsqrtf(reduce_sum(sum, partial) / hidden + epsilon);
    for (unsigned c = threadIdx.x; c < hidden; c += blockDim.x) {
        unsigned i = first + c;
        normalized[i] = res[i] * scale * norm[i];
    }
}

extern "C" __global__ void stream_silu(float *rank, unsigned count, unsigned streams) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        float h = rank[i] / streams;
        rank[i] = h / (1.f + expf(-h));
    }
}

extern "C" __global__ void stream_mix(const float *normalized, const float *up,
                                      unsigned hidden, unsigned streams, float *mixed) {
    unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    float sum = 0.f;
    for (unsigned s = 0; s < streams; ++s) {
        unsigned i = s * hidden + c;
        sum += normalized[i] / (1.f + expf(-up[i]));
    }
    mixed[c] = sum / streams;
}

extern "C" __global__ void stream_scatter(float *residual, const float *out,
                                          const float *inject, unsigned hidden, unsigned streams) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden * streams) {
        float coeff = 2.f / (1.f + expf(-inject[i / hidden] / streams));
        residual[i] = fmaf(coeff, out[i % hidden], residual[i]);
    }
}
