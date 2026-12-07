// Decode and verify. Reuse the prefill projections, RMSNorm, DeltaNet,
// attention, PLE coefficient and router softmax kernels where possible.
inline float decode_sigmoid(float x) {
    float y=bfround(1.f/bfround(1.f+bfround(precise::exp(abs(x)))));
    return x<0.f ? y : bfround(1.f-y);
}

kernel void decode_mix_low(const device float* down [[buffer(0)]], device float* low [[buffer(1)]],
                           device float* inject [[buffer(2)]], constant uint& streams [[buffer(3)]],
                           uint i [[thread_position_in_grid]]) {
    uint width=256+4*streams, t=i/width, j=i%width;
    float x=bfround(down[i]*.25f), s=decode_sigmoid(x);
    if(j<256) low[t*256+j]=bfround(x*s);
    else inject[t*4+j-256]=2.f*s;
}

kernel void decode_mix_out(const device float* norm [[buffer(0)]], const device float* gate [[buffer(1)]],
                           device float* out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    float sum=0;
    for(uint a=0;a<4;++a) {
        uint j=(i/2048)*8192+a*2048+(i%2048);
        sum=bfround(sum+bfround(decode_sigmoid(gate[j])*norm[j]));
    }
    out[i]=bfround(sum*.25f);
}

kernel void decode_conv(const device float* in [[buffer(0)]], const device float* w [[buffer(1)]],
                        device float* hist [[buffer(2)]], device float* out [[buffer(3)]],
                        constant uint2& dims [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint width=dims.x, dilation=dims.y;
    w+=i*4; hist+=i;
    float sum=hist[0]*w[0];
    sum=fma(hist[dilation*width],w[1],sum);
    sum=fma(hist[2*dilation*width],w[2],sum);
    sum=fma(in[i],w[3],sum);
    float x=bfround(sum);
    out[i]=bfround(x*decode_sigmoid(x));
    for(uint j=1;j<3*dilation;++j) hist[(j-1)*width]=hist[j*width];
    hist[(3*dilation-1)*width]=in[i];
}

// Feature-parallel causal convolution. Read the original history until all
// prompt rows are computed, then retain only the last 3*dilation rows.
kernel void prefill_conv(const device float* in [[buffer(0)]], const device float* w [[buffer(1)]],
                         device float* hist [[buffer(2)]], device float* out [[buffer(3)]],
                         constant uint3& p [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    uint width=p.x, dilation=p.y, rows=p.z, keep=3*dilation;
    in+=c; hist+=c; out+=c; w+=c*4;
    float4 coeff=float4(w[0],w[1],w[2],w[3]);
    for(uint t=0;t<rows;++t) {
        uint j=t;
        float x=(j<keep?hist[j*width]:in[(j-keep)*width])*coeff.x;
        j+=dilation;
        x=fma(j<keep?hist[j*width]:in[(j-keep)*width],coeff.y,x);
        j+=dilation;
        x=fma(j<keep?hist[j*width]:in[(j-keep)*width],coeff.z,x);
        x=bfround(fma(in[t*width],coeff.w,x));
        out[t*width]=bfround(x*decode_sigmoid(x));
    }
    for(uint j=0;j<keep;++j) {
        uint t=rows+j;
        hist[j*width]=t<keep?hist[t*width]:in[(t-keep)*width];
    }
}

kernel void decode_gates(const device float* a [[buffer(0)]], const device float* b [[buffer(1)]],
                          const device float* dt [[buffer(2)]], device float* gates [[buffer(3)]],
                          uint i [[thread_position_in_grid]]) {
    float x=bfround(a[i]+dt[i%32]), e=bfround(precise::exp(-abs(x)));
    // MSL has no log1p. An atanh series at z=e/(2+e) (0 <= z <= 1/3)
    // avoids cancellation for small e and keeps the original BF16 boundary.
    float z=e/(2.f+e), zz=z*z, p=1.f/15.f;
    p=fma(p,zz,1.f/13.f); p=fma(p,zz,1.f/11.f); p=fma(p,zz,1.f/9.f);
    p=fma(p,zz,1.f/7.f); p=fma(p,zz,1.f/5.f); p=fma(p,zz,1.f/3.f);
    float soft=bfround(2.f*z*fma(p,zz,1.f));
    uint j=(i/32)*64+i%32;
    gates[j]=bfround(max(0.f,x)+soft);
    gates[j+32]=decode_sigmoid(b[i]);
}

kernel void decode_ple_value(const device float* value [[buffer(0)]], const device float* coeff [[buffer(1)]],
                             device float* gated [[buffer(2)]], device float* norm [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    float c=coeff[i/2048];
    float x=c==0.f ? 0.f : copysign(bfround(precise::sqrt(max(abs(c),1e-6f))),c);
    gated[i]=norm[i]=bfround(decode_sigmoid(x)*value[(i/8192)*2048+i%2048]);
}


kernel void decode_ple_add(device float* hidden [[buffer(0)]], const device float* gated [[buffer(1)]],
                           const device float* conv [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    hidden[i]=bfround(hidden[i]+bfround(gated[i]+conv[i]));
}

kernel void decode_top8(const device float* logits [[buffer(0)]], device int* ids [[buffer(1)]],
                        device float* scores [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
                        uint t [[threadgroup_position_in_grid]]) {
    logits+=t*256; ids+=t*8; scores+=t*8;
    float x[8];
    for(uint j=0;j<8;++j) x[j]=logits[j*32+lane];
    for(uint k=0;k<8;++k) {
        float best=-INFINITY;
        for(uint j=0;j<8;++j) best=max(best,x[j]);
        best=simd_max(best);
        uint ix=256;
        for(uint j=0;j<8;++j) if(x[j]==best) { ix=j*32+lane; break; }
        ix=simd_min(ix); // stable: lower expert ID wins an equal logit
        if(ix<256 && ix%32==lane) x[ix/32]=-INFINITY;
        if(!lane) { ids[k]=int(ix); scores[k]=best; }
    }
}

constant uint kv_page_rows = 4096;
constant uint index_ring_rows = 16;

kernel void decode_cache(const device float* k [[buffer(0)]], const device float* v [[buffer(1)]],
                          const device float* ix [[buffer(2)]], device float* keys [[buffer(3)]],
                          device float* values [[buffer(4)]], device float* raw [[buffer(5)]],
                          constant uint2& p [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    uint row=i/512, j=i%512;
    if(row<p.y) { keys[i]=k[i]; values[i]=v[i]; }
    if(j<128) raw[((p.x+row)%index_ring_rows)*128+j]=ix[row*640+512+j];
}

// K then V, 32 groups of 16 channels each. A row is 64 * 12 bytes.
struct KVQ4Group { uint code[2]; half2 affine; };
struct KVPage { const device KVQ4Group* rows; };
static_assert(sizeof(KVQ4Group)==12,"packed KV group stride");

kernel void kv_pack(const device float* k [[buffer(0)]], const device float* v [[buffer(1)]],
                    device KVQ4Group* dst [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint g=i%64;
    const device float* x=(g<32?k:v)+(i/64)*512+(g%32)*16;
    float lo=x[0], hi=x[0];
    for(uint j=1;j<16;++j) { lo=min(lo,x[j]); hi=max(hi,x[j]); }
    half2 affine=half2((hi-lo)/15.f,lo);
    float scale=float(affine.x), bias=float(affine.y);
    float inv=scale>0.f?1.f/scale:0.f;
    for(uint w=0;w<2;++w) {
        uint bits=0;
        for(uint j=0;j<8;++j) bits|=uint(clamp(rint((x[8*w+j]-bias)*inv),0.f,15.f))<<(4*j);
        dst[i].code[w]=bits;
    }
    dst[i].affine=affine;
}

kernel void qsa_write_raw(const device float* ix [[buffer(0)]], device float* raw [[buffer(1)]],
                          constant uint& first [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    raw[((first+i/128)%index_ring_rows)*128+i%128]=ix[(i/128)*640+512+i%128];
}

// Pool complete 4-token blocks only. RoPE is applied after RMSNorm.
kernel void qsa_pool(const device float* raw [[buffer(0)]], device float* block [[buffer(1)]],
                     constant uint& firstBlock [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint j=((firstBlock+i/128)%(index_ring_rows/4))*512+i%128;
    block[i]=bfround(((raw[j]+raw[j+128])+raw[j+256])+raw[j+384]);
    block[i]*=.25f;
}

kernel void qsa_index_rope(device float* x [[buffer(0)]], constant uint2& p [[buffer(1)]],
                          uint2 row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    x+=row.x*128;
    float angle=float(p.x+row.x/p.y*(p.y==1?4:1))*exp2(-(float(lane)/32.f)*23.253496664211536f);
    float c=fast::cos(angle), s=fast::sin(angle), a=x[lane], b=x[lane+32];
    x[lane]=bfround(a*c-b*s); x[lane+32]=bfround(a*s+b*c);
}

kernel void qsa_scores(const device float* query [[buffer(0)]], const device float* block [[buffer(1)]],
                       device uint* score [[buffer(2)]], constant uint& count [[buffer(3)]],
                       uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint simd [[simdgroup_index_in_threadgroup]]) {
    uint k=tile*4+simd;
    if(k>=count) return;
    const device float* b=block+k*128+lane*4;
    float sum=0.f;
    for(uint h=0;h<4;++h) {
        const device float* q=query+h*128+lane*4;
        float s=0.f;
        for(uint j=0;j<4;++j) s=fma(q[j],b[j],s);
        sum+=max(0.f,simd_sum(s));
    }
    if(!lane) score[k]=as_type<uint>(sum);
}

// Radix-select the 512th score, then emit the winning blocks in causal order.
// Ties retain the earlier block, and incomplete tail tokens bypass selection.
kernel void qsa_select(const device uint* score [[buffer(0)]], device uint* keys [[buffer(1)]],
                       constant uint& length [[buffer(2)]], uint tid [[thread_position_in_threadgroup]]) {
    uint count=length/4;
    threadgroup atomic_uint bins[16];
    threadgroup uint prefix,rank,quota;
    if(!tid) { prefix=0; rank=512; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(int shift=28;shift>=0;shift-=4) {
        if(tid<16) atomic_store_explicit(bins+tid,0,memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint p=prefix;
        for(uint i=tid;i<count;i+=256) {
            uint v=score[i]>>shift;
            if(shift==28 || (v>>4)==(p>>(shift+4))) atomic_fetch_add_explicit(bins+(v&15),1,memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!tid) {
            for(int j=15;j>=0;--j) {
                uint n=atomic_load_explicit(bins+j,memory_order_relaxed);
                if(rank<=n) { prefix|=uint(j)<<shift; if(!shift) quota=rank; break; }
                rank-=n;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(!tid) {
        uint at=0,ties=quota;
        for(uint i=0;i<count;++i) {
            if(score[i]<prefix) continue;
            if(score[i]==prefix) { if(!ties) continue; --ties; }
            for(uint j=0;j<4;++j) keys[at++]=i*4+j;
        }
        for(uint i=count*4;i<length;++i) keys[at++]=i;
    }
}

kernel void decode_copy(const device float* x [[buffer(0)]], device float* y [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) { y[i]=x[i]; }

// Same two-stage reduction as normalize(2048). Retain the rounded residual
// in h for the next scatter, but skip the copy and optional inject kernels.
kernel void decode_hc_norm(device float* h [[buffer(0)]], const device float* w [[buffer(1)]],
                           device float* norm [[buffer(2)]], const device float* residual [[buffer(3)]],
                           const device float* scale [[buffer(4)]], constant uint& add [[buffer(5)]],
                           uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint col=4*tid;
    h+=row*2048+col; w+=(row%4)*2048+col; norm+=row*2048+col;
    float4 x=*reinterpret_cast<device float4*>(h);
    if(add) {
        float s=scale[row];
        float4 r=*reinterpret_cast<const device float4*>(residual+(row/4)*2048+col);
        for(uint j=0;j<4;++j) x[j]=bfround(x[j]+bfround(r[j]*s));
        *reinterpret_cast<device float4*>(h)=x;
    }
    float a=0;
    for(uint j=0;j<4;++j) a=fma(x[j],x[j],a);
    a=simd_sum(a);
    threadgroup float partial[16],factor[1];
    if(!lane) partial[sg]=a;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg) {
        a=simd_sum(lane<16?partial[lane]:0.f);
        if(!lane) factor[0]=precise::rsqrt(a/2048.f+1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<4;++j) norm[j]=bfround(w[j]*bfround(x[j]*factor[0]));
}

kernel void decode_reduce_inject(const device float* routed [[buffer(0)]], const device float* weights [[buffer(1)]],
                                  const device float* shared [[buffer(2)]], const device float* logit [[buffer(3)]],
                                  device float* h [[buffer(4)]], const device uint* rows [[buffer(5)]],
                                  const device float* scale [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint t=i/2048,j=i%2048;
    float sum=0.f;
    for(uint k=0;k<8;++k) sum+=weights[t*8+k]*routed[rows[t*8+k]*2048+j];
    float y=bfround(bfround(sum)+bfround(decode_sigmoid(logit[t])*shared[i]));
    for(uint a=0;a<4;++a) {
        uint k=t*4+a;
        h[k*2048+j]=bfround(h[k*2048+j]+bfround(y*scale[k]));
    }
}
