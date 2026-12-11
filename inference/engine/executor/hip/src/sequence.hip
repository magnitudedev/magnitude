__device__ float sigmoid32(float x) { return 1.f/(1.f+expf(-x)); }

extern "C" __global__ void token_streams(const byte *w, unsigned kind, unsigned token,
                                         unsigned hidden, unsigned wide, float *streams) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<wide) streams[i]=element(w,(unsigned long long)token*hidden+i%hidden,kind);
}

extern "C" __global__ void gdn_conv(float *qkv, const float *taps, float *ring,
                                    unsigned channels, unsigned width, unsigned pos) {
    unsigned c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=channels) return;
    float current=qkv[c], s=0.f;
    for(unsigned t=0;t<width;t++) {
        unsigned back=width-1-t;
        if(back<=pos) s=fmaf(taps[c*width+t],back?ring[((pos-back)%width)*channels+c]:current,s);
    }
    ring[(pos%width)*channels+c]=current;
    qkv[c]=s*sigmoid32(s);
}

extern "C" __global__ void gdn_normalize(float *qkv,unsigned width,unsigned key_heads,float epsilon) {
    unsigned h=blockIdx.x; float *x=qkv+h*width, sum=0.f;
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) sum=fmaf(x[i],x[i],sum);
    __shared__ float partial[128];
    float scale=rsqrtf(reduce_sum(sum,partial)+epsilon);
    if(h<key_heads) scale*=rsqrtf((float)width);
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) x[i]*=scale;
}

// One block owns one value channel's row of the recurrent matrix. Qwen GGUF
// tiles value heads across key heads; all projections remain in GGUF order.
extern "C" __global__ void gdn_update(const float *qkv,const float *alpha,const float *beta,
        const float *a,const float *bias,float *state,float *out,unsigned key_heads,
        unsigned width,unsigned pos) {
    unsigned v=blockIdx.x, h=v/width;
    const float *q=qkv+(h%key_heads)*width, *k=q+key_heads*width;
    float *row=state+(unsigned long long)v*width;
    float z=alpha[h]+bias[h];
    float decay=expf(a[h]*(fmaxf(z,0.f)+log1pf(expf(-fabsf(z)))));
    float dot=0.f;
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) dot=fmaf(pos?row[i]*decay:0.f,k[i],dot);
    __shared__ float partial[128];
    float delta=(qkv[2*key_heads*width+v]-reduce_sum(dot,partial))*sigmoid32(beta[h]);
    __syncthreads();
    dot=0.f;
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) {
        float updated=fmaf(delta,k[i],pos?row[i]*decay:0.f);
        row[i]=updated; dot=fmaf(updated,q[i],dot);
    }
    float result=reduce_sum(dot,partial);
    if(threadIdx.x==0) out[v]=result;
}
extern "C" __global__ void gdn_gate(float *x,const float *z,const float *norm,unsigned width,float eps) {
    unsigned base=blockIdx.x*width; float sum=0.f;
    for(unsigned c=threadIdx.x;c<width;c+=blockDim.x) sum=fmaf(x[base+c],x[base+c],sum);
    __shared__ float partial[128];
    float scale=rsqrtf(reduce_sum(sum,partial)/width+eps);
    for(unsigned c=threadIdx.x;c<width;c+=blockDim.x) x[base+c]*=scale*norm[c]*sigmoid32(z[base+c]);
}
extern "C" __global__ void expert_swiglu(float *gate,const float *up,unsigned width) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) gate[i]*=sigmoid32(gate[i])*up[i];
}
extern "C" __global__ void expert_combine(float *out,const float *val,unsigned width,float coefficient) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) out[i]=fmaf(coefficient,val[i],out[i]);
}
extern "C" __global__ void shared_gate(float *out,const float *logit,unsigned width) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<width) out[i]*=sigmoid32(logit[0]);
}

extern "C" __global__ void qsa_norm_rope(const float *in, const float *norm, const float *freq,
        unsigned pairs,unsigned width,unsigned stride,unsigned pos,float eps,float *out) {
    unsigned h=blockIdx.x; in+=h*stride; out+=h*width;
    float sum=0.f;
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) sum=fmaf(in[i],in[i],sum);
    __shared__ float partial[128]; float s=rsqrtf(reduce_sum(sum,partial)/width+eps);
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) {
        float v=in[i]*s*norm[i];
        if(i<2*pairs) {
            unsigned p=i%pairs,j=i<pairs?i+pairs:i-pairs;
            float sn,cs; sincosf(pos*freq[p],&sn,&cs);
            v=fmaf(i<pairs?-sn:sn,in[j]*s*norm[j],cs*v);
        }
        out[i]=v;
    }
}
extern "C" __global__ void qsa_pool(const float *raw,float *sum,unsigned width,unsigned phase) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<width) sum[i]=(phase?sum[i]:0.f)+raw[i];
}
extern "C" __global__ void qsa_mean(float *sum,unsigned width,unsigned rate) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<width) sum[i]/=rate;
}
extern "C" __global__ void qsa_index_score(const float *q,const float *keys,unsigned heads,
        unsigned width,float scale,float *scores) {
    unsigned b=blockIdx.x; float total=0;
    __shared__ float partial[128];
    for(unsigned h=0;h<heads;h++) {
        float dot=0;
        for(unsigned i=threadIdx.x;i<width;i+=blockDim.x) dot=fmaf(q[h*width+i],keys[b*width+i],dot);
        total+=fmaxf(0.f,reduce_sum(dot,partial));
        __syncthreads();
    }
    if(!threadIdx.x) scores[b]=total*scale;
}
extern "C" __global__ void qsa_select(const float *score,unsigned complete,unsigned top,unsigned *keep) {
    unsigned b=blockDim.x*blockIdx.x+threadIdx.x;
    if(b>=complete) return;
    unsigned rank=0; float mine=score[b];
    for(unsigned j=0;j<complete;j++) rank+=(score[j]>mine || (score[j]==mine && j<b));
    keep[b]=rank<top;
}
extern "C" __global__ void qsa_scores(const float *q,const float *keys,const unsigned *keep,
        unsigned sparse,unsigned rate,unsigned complete,unsigned width,unsigned kv_heads,
        unsigned groups,unsigned length,float scale,float *scores) {
    unsigned h=blockIdx.y, pos=blockIdx.x, b=pos/rate;
    if(sparse && b<complete && !keep[b]) {
        if(!threadIdx.x) scores[h*length+pos]=-__builtin_inff();
        return;
    }
    float sum=0;
    for(unsigned i=threadIdx.x;i<width;i+=blockDim.x)
        sum=fmaf(q[h*width+i],keys[(pos*kv_heads+h/groups)*width+i],sum);
    __shared__ float partial[128];
    float score=reduce_sum(sum,partial)*scale;
    if(!threadIdx.x) scores[h*length+pos]=score;
}
extern "C" __global__ void qsa_values(float *scores,const float *values,const float *query_gate,unsigned width,
        unsigned groups,unsigned kv_width,unsigned length,float *out) {
    unsigned head=blockIdx.x, lane=threadIdx.x;
    float *row=scores+head*length;
    __shared__ float partial[128];
    float peak=-__builtin_inff();
    for(unsigned j=lane;j<length;j+=blockDim.x) peak=fmaxf(peak,row[j]);
    partial[lane]=peak; __syncthreads();
    for(unsigned stride=blockDim.x/2;stride;stride/=2) {
        if(lane<stride) partial[lane]=fmaxf(partial[lane],partial[lane+stride]);
        __syncthreads();
    }
    peak=partial[0]; __syncthreads();
    float sum=0.f;
    for(unsigned j=lane;j<length;j+=blockDim.x) { row[j]=expf(row[j]-peak); sum+=row[j]; }
    float inv=1.f/reduce_sum(sum,partial);
    for(unsigned i=lane;i<width;i+=blockDim.x) {
        float s=0.f;
        for(unsigned j=0;j<length;j++) s=fmaf(row[j],values[j*kv_width+(head/groups)*width+i],s);
        out[head*width+i]=s*inv*sigmoid32(query_gate[(2*head+1)*width+i]);
    }
}

// The host needs the selected IDs for file-backed experts. Publish only the
// choices and their normalized weights in one small transfer.
extern "C" __global__ void expert_top(const float *router,unsigned experts,unsigned count,unsigned *selection) {
    if(threadIdx.x) return;
    float *weights=(float *)(selection+count);
    for(unsigned j=0;j<count;j++) {
        float best=-__builtin_inff(); unsigned pick=0;
        for(unsigned e=0;e<experts;e++) {
            if(router[e]<=best) continue;
            bool used=false;
            for(unsigned k=0;k<j;k++) used|=selection[k]==e;
            if(!used) { best=router[e]; pick=e; }
        }
        selection[j]=pick; weights[j]=best;
    }
    float peak=weights[0],sum=0.f;
    for(unsigned j=0;j<count;j++) { weights[j]=expf(weights[j]-peak); sum+=weights[j]; }
    for(unsigned j=0;j<count;j++) weights[j]/=sum;
}
