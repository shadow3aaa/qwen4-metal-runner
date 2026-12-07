#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct Linear { uint in, out, tokens, bits, round; };
inline thread float2& frag(thread simdgroup_matrix<float,8,8>& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}
inline float bf(ushort x) { return as_type<float>(uint(x) << 16); }
inline float bfround(float f) {
    uint u = as_type<uint>(f);
    return as_type<float>((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000);
}

#include "qwen4_decode.metal.inc"

template<uint B>
inline uint code(const device uint* w, uint i) {
    const uint b = i * B, word = b >> 5, shift = b & 31;
    uint x = w[word] >> shift;
    if ((B == 3 || B == 5) && shift > 32-B) x |= w[word + 1] << (32 - shift);
    return x & ((1u << B) - 1);
}

template<uint B,typename T,typename X>
inline T symmetric_dot(const device uint* w,const device ushort* s,X x,uint n,uint lane) {
    constexpr float center=float((1u<<B)-1)*0.5f;
    T total=0;
    for(uint i=lane*16;i<n;i+=512) {
        T part=0;
        #pragma clang loop unroll(full)
        for(uint j=0;j<16;++j) part=fma(T(float(code<B>(w,i+j))-center),x[i+j],part);
        total=fma(T(bf(s[i/64])),part,total);
    }
    return total;
}

template<uint B,typename T,typename X>
inline T affine_dot(const device uint* w, const device ushort* s, const device ushort* b,
                    X x,uint n,uint lane) {
    // The four/eight-bit formats carry 32 payload bits per pack. Five-bit
    // packs have eight weights across five bytes; never round decoded weights.
    constexpr uint points = B == 8 ? 8 : 16;
    T total = 0;
    for (uint i = lane * points; i < n; i += 32 * points) {
        T sum = 0, acc = 0;
        if (B == 8) {
            for (uint j = 0; j < points; ++j) {
                sum += x[i+j]; acc = fma(T(code<B>(w, i+j)), x[i+j], acc);
            }
        } else if (B == 4) {
            for (uint j = 0; j < points; j += 4) {
                T a=x[i+j], c=x[i+j+1], d=x[i+j+2], e=x[i+j+3];
                sum += ((a+c)+d)+e;
                T q = T(code<B>(w,i+j))*a;
                q = fma(T(code<B>(w,i+j+1)),c,q);
                q = fma(T(code<B>(w,i+j+2)),d,q);
                q = fma(T(code<B>(w,i+j+3)),e,q);
                acc += q;
            }
        } else {
            const device uchar* bytes = reinterpret_cast<const device uchar*>(w) + (i/8)*5;
            for (uint j = 0; j < 2; ++j) {
                uint o=i+j*8;
                T v0=x[o],v1=x[o+1],v2=x[o+2],v3=x[o+3],v4=x[o+4],v5=x[o+5],v6=x[o+6],v7=x[o+7];
                sum += ((((((v0+v1)+v2)+v3)+v4)+v5)+v6)+v7;
                const device uchar* p=bytes+j*5;
                acc=fma(T(p[0]&31),v0,acc);
                acc=fma(T(p[0]>>5),v1,acc); acc=fma(T((p[1]&3)<<3),v1,acc);
                acc=fma(T((p[1]>>2)&31),v2,acc);
                acc=fma(T(p[1]>>7),v3,acc); acc=fma(T((p[2]&15)<<1),v3,acc);
                acc=fma(T(p[2]>>4),v4,acc); acc=fma(T((p[3]&1)<<4),v4,acc);
                acc=fma(T((p[3]>>1)&31),v5,acc);
                acc=fma(T(p[3]>>6),v6,acc); acc=fma(T((p[4]&7)<<2),v6,acc);
                acc=fma(T(p[4]>>3),v7,acc);
            }
        }
        total += fma(T(bf(s[i/64])), acc, sum * T(bf(b[i/64])));
    }
    return total;
}

template<uint B>
inline float dot(const device uint* w,const device ushort* s,const device ushort* b,
                 const device float* x,uint n,uint lane) {
    return affine_dot<B,float>(w,s,b,x,n,lane);
}

inline float wide8(const device uint* w, const device ushort* s, const device ushort* b,
                   const device float* x, uint n, uint lane) {
    float total=0;
    for (uint g=lane%8;g<n/64;g+=8) {
        for (uint i=g*64;i<(g+1)*64;i+=8) {
            float part=0;
            for(uint j=0;j<8;++j) part=fma(x[i+j],fma(float(code<8>(w,i+j)),bf(s[g]),bf(b[g])),part);
            total+=part;
        }
    }
    total+=simd_shuffle_down(total,4); total+=simd_shuffle_down(total,2); total+=simd_shuffle_down(total,1);
    return total;
}

// Four SIMD groups split K into interleaved 128-wide stripes. In a fragment
// the rows are output features and the columns are up to eight input tokens.
kernel void linear_mma8(const device uint* w [[buffer(0)]], const device ushort* s [[buffer(1)]],
                         const device ushort* b [[buffer(2)]], const device float* x [[buffer(3)]],
                         device float* y [[buffer(4)]], constant Linear& p [[buffer(5)]],
                         uint tile [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint quadrant=lane/4, col=(quadrant&2)*2+(lane%2)*2, row=(quadrant&4)+(lane/2)%4;
    uint dest=tile*8+row, groups=p.in/64;
    w+=dest*(p.in/4); s+=dest*groups; b+=dest*groups;
    simdgroup_matrix<float,8,8> accum, a, v;
    frag(accum)=float2(0);
    for (uint start=sg*128;start<p.in;start+=512) {
        uint k0=start+16*col;
        float sc=bf(s[k0/64]), bias=bf(b[k0/64]);
        uint j0=start+16*row;
        for (uint j=0;j<16;++j) {
            frag(a)=float2(fma(float(code<8>(w,k0+j)),sc,bias),fma(float(code<8>(w,k0+j+16)),sc,bias));
            frag(v)=float2(col<p.tokens?x[col*p.in+j0+j]:0,col+1<p.tokens?x[(col+1)*p.in+j0+j]:0);
            simdgroup_multiply_accumulate(accum,a,v,accum);
        }
    }
    threadgroup float2 partial[96];
    if(sg) partial[(sg-1)*32+lane]=frag(accum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg) {
        float2 v0=frag(accum);
        for(uint i=0;i<3;++i) v0+=partial[i*32+lane];
        if(col<p.tokens) y[col*p.out+dest]=bfround(v0[0]);
        if(col+1<p.tokens) y[(col+1)*p.out+dest]=bfround(v0[1]);
    }
}

// Each threadgroup computes 32 output features x 32 prompt rows. Keep the
// affine weights packed in device memory and share each dequantized K tile.
template<uint Bits>
inline void prompt_gemm_tile(const device uint* w,const device ushort* s,const device ushort* b,
                            const device float* x,device float* y,constant Linear& p,
                            uint2 tile,uint tid,uint lane,uint sg,
                            threadgroup half* a,threadgroup half* v,threadgroup half* rem) {
    uint row0=tile.x*32, tok0=tile.y*32;
    uint ar=(sg/2)*16, vc=(sg%2)*16;
    simdgroup_float8x8 c00,c01,c10,c11;
    frag(c00)=0.f; frag(c01)=0.f; frag(c10)=0.f; frag(c11)=0.f;
    for(uint k=0;k<p.in;k+=32) {
        for(uint i=tid;i<32*32;i+=128) {
            uint row=row0+i/32, d=k+i%32;
            uint group=row*(p.in/64)+d/64;
            float weight=0.f;
            if(row<p.out) {
                float q=float(code<Bits>(w+row*(p.in*Bits/32),d));
                if(Bits==2 || Bits==3) weight=(q-float((1u<<Bits)-1)*0.5f)*bf(s[group]);
                else weight=fma(q,bf(s[group]),bf(b[group]));
            }
            a[i]=half(weight);
            rem[i]=half(weight-float(a[i]));
            uint t=tok0+i%32;
            v[i]=t<p.tokens?half(x[t*p.in+k+i/32]):half(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint j=0;j<32;j+=8) {
            simdgroup_half8x8 a0,a1,b0,b1;
            simdgroup_load(a0,a+ar*32+j,32);
            simdgroup_load(a1,a+(ar+8)*32+j,32);
            simdgroup_load(b0,v+j*32+vc,32);
            simdgroup_load(b1,v+j*32+vc+8,32);
            simdgroup_multiply_accumulate(c00,a0,b0,c00);
            simdgroup_multiply_accumulate(c01,a0,b1,c01);
            simdgroup_multiply_accumulate(c10,a1,b0,c10);
            simdgroup_multiply_accumulate(c11,a1,b1,c11);
            simdgroup_load(a0,rem+ar*32+j,32);
            simdgroup_load(a1,rem+(ar+8)*32+j,32);
            simdgroup_multiply_accumulate(c00,a0,b0,c00);
            simdgroup_multiply_accumulate(c01,a0,b1,c01);
            simdgroup_multiply_accumulate(c10,a1,b0,c10);
            simdgroup_multiply_accumulate(c11,a1,b1,c11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint quad=lane/4, col=(quad&2)*2+(lane%2)*2, row=(quad&4)+(lane/2)%4;
    uint r=row0+ar+row, t=tok0+vc+col;
    for(uint d=0;d<2;++d) {
        if(t+d<p.tokens) {
            if(r<p.out) y[(t+d)*p.out+r]=bfround(frag(c00)[d]);
            if(r+8<p.out) y[(t+d)*p.out+r+8]=bfround(frag(c10)[d]);
        }
        if(t+8+d<p.tokens) {
            if(r<p.out) y[(t+8+d)*p.out+r]=bfround(frag(c01)[d]);
            if(r+8<p.out) y[(t+8+d)*p.out+r+8]=bfround(frag(c11)[d]);
        }
    }
}

kernel void prompt_gemm_half(const device uint* w [[buffer(0)]], const device ushort* s [[buffer(1)]],
                             const device ushort* b [[buffer(2)]], const device float* x [[buffer(3)]],
                             device float* y [[buffer(4)]], constant Linear& p [[buffer(5)]],
                             uint2 tile [[threadgroup_position_in_grid]], uint2 threadPos [[thread_position_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half a[1024],v[1024];
    threadgroup half rem[1024];
    uint tid=threadPos.x;
    if(p.bits==8) prompt_gemm_tile<8>(w,s,b,x,y,p,tile,tid,lane,sg,a,v,rem);
    else if(p.bits==4) prompt_gemm_tile<4>(w,s,b,x,y,p,tile,tid,lane,sg,a,v,rem);
    else if(p.bits==3) prompt_gemm_tile<3>(w,s,b,x,y,p,tile,tid,lane,sg,a,v,rem);
    else if(p.bits==2) prompt_gemm_tile<2>(w,s,b,x,y,p,tile,tid,lane,sg,a,v,rem);
    else prompt_gemm_tile<5>(w,s,b,x,y,p,tile,tid,lane,sg,a,v,rem);
}

kernel void linear(const device uint* w [[buffer(0)]], const device ushort* s [[buffer(1)]],
                   const device ushort* b [[buffer(2)]], const device float* x [[buffer(3)]],
                   device float* y [[buffer(4)]], constant Linear& p [[buffer(5)]],
                   uint2 tile [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]], uint simd [[simdgroup_index_in_threadgroup]]) {
    uint row = tile.x * 4 + simd, tok = tile.y;
    if (row >= p.out) return;
    x += tok * p.in;
    float v = 0;
    if (p.bits == 0) {
        const device ushort* d = reinterpret_cast<const device ushort*>(w) + row * p.in;
        for (uint i = 4*lane; i < p.in; i += 128) {
            for(uint j=0;j<4;++j) v=fma(bf(d[i+j]),x[i+j],v);
        }
    } else {
        w += row * (p.in * p.bits / 32); s += row * (p.in / 64); b += row * (p.in / 64);
        if (p.bits == 4) v = dot<4>(w, s, b, x, p.in, lane);
        else if (p.bits == 5) v = dot<5>(w, s, b, x, p.in, lane);
        else if (p.bits == 3) v = symmetric_dot<3,float>(w,s,x,p.in,lane);
        else if (p.bits == 2) v = symmetric_dot<2,float>(w,s,x,p.in,lane);
        else if (p.tokens > 1) v = wide8(w, s, b, x, p.in, lane);
        else v = dot<8>(w, s, b, x, p.in, lane);
    }
    if (p.bits==0) {
        for(uint stride=16;stride;stride>>=1) v+=simd_shuffle_down(v,stride);
    } else if (!(p.bits==8 && p.tokens>1)) v = simd_sum(v);
    if (lane == 0) y[tok * p.out + row] = p.round ? bfround(v) : v;
}

// Four decode columns per weight row; keep the single-token reduction tree.
inline float4 columns4(const device float* x,uint i,uint stride,uint tokens) {
    return float4(x[i],tokens>=2?x[i+stride]:0.f,tokens>=3?x[i+2*stride]:0.f,tokens==4?x[i+3*stride]:0.f);
}

struct ExpertColumns {
    const device float* x;
    uint stride,tokens;
    float4 operator[](uint i) const thread { return columns4(x,i,stride,tokens); }
};

// Multiply a routed expert by four gathered token columns at a time.
// Share the weight decode, while keeping each column's GEMV reduction tree.
kernel void linear_expert4(const device uint* w [[buffer(0)]], const device ushort* s [[buffer(1)]],
                            const device ushort* b [[buffer(2)]], const device float* x [[buffer(3)]],
                            device float* y [[buffer(4)]], constant Linear& p [[buffer(5)]],
                            uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tile.x*4+sg, tok=tile.y*4;
    if(row>=p.out) return;
    uint count=min(4u,p.tokens-tok);
    w+=row*(p.in*p.bits/32); s+=row*(p.in/64); b+=row*(p.in/64);
    ExpertColumns input{x+tok*p.in,p.in,count};
    float4 z;
    if(p.bits==3) z=symmetric_dot<3,float4>(w,s,input,p.in,lane);
    else if(p.bits==2) z=symmetric_dot<2,float4>(w,s,input,p.in,lane);
    else if(p.bits==4) z=affine_dot<4,float4>(w,s,b,input,p.in,lane);
    else z=affine_dot<5,float4>(w,s,b,input,p.in,lane);
    z=float4(simd_sum(z.x),simd_sum(z.y),simd_sum(z.z),simd_sum(z.w));
    if(!lane) for(uint t=0;t<count;++t) y[(tok+t)*p.out+row]=bfround(z[t]);
}
kernel void linear_verify4(const device uint* w [[buffer(0)]], const device ushort* s [[buffer(1)]],
                           const device ushort* b [[buffer(2)]], const device float* x [[buffer(3)]],
                           device float* y [[buffer(4)]], constant Linear& p [[buffer(5)]],
                           uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tile*4+sg;
    if(row>=p.out) return;
    float4 total=0;
    if(!p.bits) {
        const device ushort* d=reinterpret_cast<const device ushort*>(w)+row*p.in;
        for(uint i=4*lane;i<p.in;i+=128) {
            #pragma clang loop unroll(full)
            for(uint j=0;j<4;++j) total=fma(float4(bf(d[i+j])),columns4(x,i+j,p.in,p.tokens),total);
        }
        for(uint stride=16;stride;stride>>=1) total+=simd_shuffle_down(total,stride);
    } else {
        w+=row*(p.in/4); s+=row*(p.in/64); b+=row*(p.in/64);
        for(uint i=lane*8;i<p.in;i+=256) {
            float4 sum=0,acc=0;
            #pragma clang loop unroll(full)
            for(uint j=0;j<8;++j) {
                float4 a=columns4(x,i+j,p.in,p.tokens);
                sum+=a; acc=fma(float4(code<8>(w,i+j)),a,acc);
            }
            total+=fma(float4(bf(s[i/64])),acc,sum*bf(b[i/64]));
        }
        total=float4(simd_sum(total.x),simd_sum(total.y),simd_sum(total.z),simd_sum(total.w));
    }
    if(!lane) {
        #pragma clang loop unroll(full)
        for(uint t=0;t<4;++t) if(t<p.tokens) y[t*p.out+row]=p.round?bfround(total[t]):total[t];
    }
}

// Qwen4 router prefill uses FP32 GEMM with sixteen contiguous K partitions.
// Each subgroup produces the same 8x8 tile for a different K partition.
kernel void router_prompt(const device ushort* w [[buffer(0)]],
                          const device float* x [[buffer(1)]], device float* y [[buffer(2)]],
                          constant uint& tokens [[buffer(3)]], uint tile [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint quad=lane/4, c=(quad&2)*2+(lane%2)*2, r=(quad&4)+(lane/2)%4;
    uint e=tile*8+c;
    simdgroup_matrix<float,8,8> acc,a,b;
    frag(acc)=float2(0);
    for(uint i=sg*128;i<(sg+1)*128;i+=8) {
        frag(a)=r<tokens ? float2(x[r*2048+i+c],x[r*2048+i+c+1]) : float2(0);
        frag(b)=float2(bf(w[e*2048+i+r]),bf(w[(e+1)*2048+i+r]));
        simdgroup_multiply_accumulate(acc,a,b,acc);
    }
    threadgroup float2 partial[16][32];
    partial[sg][lane]=frag(acc);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg && r<tokens) {
        float2 v=partial[0][lane];
        for(uint j=1;j<16;++j) v+=partial[j][lane];
        y[r*256+e]=v[0]; y[r*256+e+1]=v[1];
    }
}

kernel void swiglu(device float* gate [[buffer(0)]], const device float* up [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    float g = gate[i];
    float y0 = bfround(1.0f / bfround(1.0f + bfround(precise::exp(abs(g)))));
    float a = bfround(g * (g < 0 ? y0 : bfround(1.0f - y0)));
    gate[i] = bfround(a * up[i]);
}

// Qwen routed gate and up matrices are both 512 x 2048, affine 4-bit.
// Preserve the affine dot's four-value grouping and every BF16 boundary.
kernel void expert_gate_up_compact(const device uint* gate [[buffer(0)]], const device ushort* gs [[buffer(1)]],
                                   const device uint* up [[buffer(2)]], const device ushort* us [[buffer(3)]],
                                   const device float* x [[buffer(4)]], device float* out [[buffer(5)]],
                                   constant uint& bits [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tile.x*4+sg;
    const uint words=2048*bits/32;
    gate+=row*words; up+=row*words; gs+=row*32; us+=row*32;
    x+=tile.y*2048;
    float g=bits==3?symmetric_dot<3,float>(gate,gs,x,2048,lane):symmetric_dot<2,float>(gate,gs,x,2048,lane);
    float u=bits==3?symmetric_dot<3,float>(up,us,x,2048,lane):symmetric_dot<2,float>(up,us,x,2048,lane);
    g=bfround(simd_sum(g)); u=bfround(simd_sum(u));
    if(!lane) {
        float y0=bfround(1.0f / bfround(1.0f + bfround(precise::exp(abs(g)))));
        float a=bfround(g * (g < 0 ? y0 : bfround(1.0f - y0)));
        out[tile.y*512+row]=bfround(a*u);
    }
}

kernel void expert_gate_up_compact4(const device uint* gate [[buffer(0)]], const device ushort* gs [[buffer(1)]],
                                    const device uint* up [[buffer(2)]], const device ushort* us [[buffer(3)]],
                                    const device float* x [[buffer(4)]], device float* out [[buffer(5)]],
                                    constant uint2& dims [[buffer(6)]], uint tile [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tile*4+sg, bits=dims.x, n=dims.y, words=2048*bits/32;
    gate+=row*words; up+=row*words; gs+=row*32; us+=row*32;
    ExpertColumns input{x,2048,n};
    float4 g=bits==3?symmetric_dot<3,float4>(gate,gs,input,2048,lane):symmetric_dot<2,float4>(gate,gs,input,2048,lane);
    float4 u=bits==3?symmetric_dot<3,float4>(up,us,input,2048,lane):symmetric_dot<2,float4>(up,us,input,2048,lane);
    for(uint t=0;t<n;++t) {
        float gt=bfround(simd_sum(g[t])), ut=bfround(simd_sum(u[t]));
        if(!lane) {
            float y0=bfround(1.0f / bfround(1.0f + bfround(precise::exp(abs(gt)))));
            float a=bfround(gt * (gt < 0 ? y0 : bfround(1.0f - y0)));
            out[t*512+row]=bfround(a*ut);
        }
    }
}

kernel void expert_gate_up(const device ushort* gate [[buffer(0)]], const device ushort* gs [[buffer(1)]],
                           const device ushort* gb [[buffer(2)]], const device ushort* up [[buffer(3)]],
                           const device ushort* us [[buffer(4)]], const device ushort* ub [[buffer(5)]],
                           const device float* x [[buffer(6)]], device float* out [[buffer(7)]],
                           uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tile.x*4+sg;
    x+=tile.y*2048; gate+=row*512; up+=row*512;
    gs+=row*32; gb+=row*32; us+=row*32; ub+=row*32;
    float2 total=0;
    for(uint i=lane*16;i<2048;i+=512) {
        float sum=0;
        float2 dot=0;
        #pragma clang loop unroll(full)
        for(uint j=0;j<16;j+=4) {
            float4 v=*reinterpret_cast<const device float4*>(x+i+j);
            sum+=((v.x+v.y)+v.z)+v.w;
            uint2 w=uint2(gate[(i+j)/4],up[(i+j)/4]);
            float2 d=float2(w&15u)*v.x;
            d=fma(float2((w>>4)&15u),float2(v.y),d);
            d=fma(float2((w>>8)&15u),float2(v.z),d);
            d=fma(float2(w>>12),float2(v.w),d);
            dot+=d;
        }
        uint g=i/64;
        total+=fma(float2(bf(gs[g]),bf(us[g])),dot,sum*float2(bf(gb[g]),bf(ub[g])));
    }
    float g=simd_sum(total.x), u=simd_sum(total.y);
    if(!lane) {
        g=bfround(g); u=bfround(u);
        out[tile.y*512+row]=bfround(bfround(g*decode_sigmoid(g))*u);
    }
}

kernel void delta_gates(device float* p [[buffer(0)]], const device float* param [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    uint h=gid%32, i=(gid/32)*64+h;
    p[i]=precise::exp(-precise::exp(param[h])*p[i]);
}

kernel void route_softmax(device float* score [[buffer(0)]], uint tok [[thread_position_in_grid]]) {
    device float* z=score+tok*8;
    float prev=z[0], a=0, b=0;
    for(uint k=0;k<4;++k) { float e=fast::exp(z[k]-prev); a+=e; z[k]=e; }
    for(uint k=4;k<8;++k) { float e=fast::exp(z[k]-prev); b+=e; z[k]=e; }
    float norm=1.f/(a+b);
    for(uint k=0;k<8;++k) z[k]*=norm;
}

struct SDPATile { float partial[32][32], mx[32], norm[32]; };

inline float unpack_kv(uint bits, float2 affine, uint j) {
    return fma(float((bits>>(4*j))&15u),affine.x,affine.y);
}

template<bool Packed>
inline void sdpa(const device float* q,const device float* k,const device float* v,const device KVPage* pages,
                 device float* y,constant uint2& params,const device uint* keys,uint2 row,
                 uint lane,uint group,threadgroup SDPATile& tile) {
    uint head=row.x, tok=row.y, length=params.x+tok+1, kv=head/8*256;
    q+=tok*8192+head*512; y+=tok*4096+head*256;
    float m=-FLT_MAX,s=0, acc[8]={0};
    uint count=params.y?params.y:length;
    for(uint j0=group;j0<count;j0+=32) {
        uint t=params.y?keys[j0]:j0;
        uint kb=0,vb=0;
        float2 ka=0,va=0;
        if(Packed) {
            const device KVQ4Group* r=pages[t/kv_page_rows].rows+(t%kv_page_rows)*64+kv/16+lane/2;
            kb=r[0].code[lane%2]; vb=r[32].code[lane%2];
            ka=float2(r[0].affine); va=float2(r[32].affine);
        }
        float score=0;
        for(uint j=0;j<8;++j) score=fma(q[lane*8+j]*0.0625f,Packed?unpack_kv(kb,ka,j):k[t*512+kv+lane*8+j],score);
        score=simd_sum(score);
        float next=max(m,score), a=fast::exp(m-next), b=fast::exp(score-next);
        s=fma(s,a,b); m=next;
        for(uint j=0;j<8;++j) acc[j]=fma(acc[j],a,b*(Packed?unpack_kv(vb,va,j):v[t*512+kv+lane*8+j]));
    }
    if(!lane) { tile.mx[group]=m; tile.norm[group]=s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float factor=fast::exp(tile.mx[lane]-simd_max(tile.mx[lane]));
    float sum=simd_sum(tile.norm[lane]*factor);
    for(uint j=0;j<8;++j) {
        tile.partial[lane][group]=acc[j]; threadgroup_barrier(mem_flags::mem_threadgroup);
        float z=simd_sum(tile.partial[group][lane]*factor);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!lane) { float gate=q[256+group*8+j]; float u=bfround(1.f/bfround(1.f+bfround(precise::exp(abs(gate)))));
            y[group*8+j]=bfround(bfround(z/sum)*(gate<0.f?u:bfround(1.f-u))); }
    }
}

kernel void sdpa_small(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
                       const device float* v [[buffer(2)]], device float* y [[buffer(3)]],
                       constant uint2& params [[buffer(4)]], const device uint* keys [[buffer(5)]],
                       uint2 row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup SDPATile tile;
    sdpa<false>(q,k,v,nullptr,y,params,keys,row,lane,group,tile);
}

kernel void sdpa_q4(const device float* q [[buffer(0)]], const device KVPage* pages [[buffer(1)]],
                    device float* y [[buffer(3)]], constant uint2& params [[buffer(4)]],
                    const device uint* keys [[buffer(5)]], uint2 row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]], uint group [[simdgroup_index_in_threadgroup]]) {
    threadgroup SDPATile tile;
    sdpa<true>(q,nullptr,nullptr,pages,y,params,keys,row,lane,group,tile);
}

// Short causal prefill, one 8-query by 32-key tile per head. Match the
// reference's BF16 score and probability boundaries with FP32 reductions.
kernel void sdpa_prompt(const device float* q [[buffer(0)]], const device float* k [[buffer(1)]],
                        const device float* v [[buffer(2)]], device float* y [[buffer(3)]],
                        constant uint2& dim [[buffer(4)]], uint head [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    uint quad=lane/4, c=(quad&2)*2+(lane%2)*2, r=(quad&4)+(lane/2)%4;
    uint kv=head/8*256; q+=head*512; y+=head*256;
    uint t0=sg*8, n=dim.y, pos=dim.x, len=pos+n;
    simdgroup_matrix<float,8,8> a,b,p0,p1;
    frag(p0)=0.f; frag(p1)=0.f;
    for(uint i=0;i<256;i+=8) {
        uint col=i+c, src=i+r;
        frag(a)=r<n?float2(q[r*8192+col],q[r*8192+col+1]):float2(0);
        frag(b)=float2(t0+c<len?k[(t0+c)*512+kv+src]:0, t0+c+1<len?k[(t0+c+1)*512+kv+src]:0);
        if(i<128) simdgroup_multiply_accumulate(p0,a,b,p0);
        else simdgroup_multiply_accumulate(p1,a,b,p1);
    }
    threadgroup float score[8][32];
    float2 zz=(frag(p0)+frag(p1))*0.0625f;
    zz=float2(bfround(zz[0]),bfround(zz[1]));
    score[r][t0+c]=t0+c<=pos+r?zz[0]:-FLT_MAX;
    score[r][t0+c+1]=t0+c+1<=pos+r?zz[1]:-FLT_MAX;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sg<2) {
        for(uint i=0;i<4;++i) {
            uint row=sg*4+i;
            float s=score[row][lane], p=fast::exp(s-simd_max(s));
            float sum=simd_sum(p);
            score[row][lane]=bfround(p*(1.f/sum));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=sg*8;j<256;j+=32) {
        simdgroup_matrix<float,8,8> out;
        frag(out)=0.f;
        for(uint i=0;i<32;i+=8) {
            frag(a)=float2(score[r][i+c],score[r][i+c+1]);
            frag(b)=i+r<len?float2(v[(i+r)*512+kv+j+c],v[(i+r)*512+kv+j+c+1]):float2(0);
            simdgroup_multiply_accumulate(out,a,b,out);
        }
        if(r<n) for(uint d=0;d<2;++d) {
            float gate=q[r*8192+256+j+c+d];
            float u=bfround(1.f/bfround(1.f+bfround(precise::exp(abs(gate)))));
            y[r*4096+j+c+d]=bfround(bfround(frag(out)[d])*(gate<0.f?u:bfround(1.f-u)));
        }
    }
}

kernel void ple_coeff(const device float* key [[buffer(0)]], const device float* query [[buffer(1)]],
                      device float* out [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                      uint thread_id [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[32];
    uint off=row*2048+thread_id*4;
    float acc=0;
    for(uint j=0;j<4;++j) acc=bfround(acc+bfround(key[off+j]*query[off+j]));
    acc=bfround(simd_sum(acc));
    if(!lane) sums[sg]=acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!sg) {
        float sum=bfround(simd_sum(lane<16?sums[lane]:0.f));
        if(!lane) out[row]=bfround(sum/45.25f);
    }
}

kernel void normalize(device float* x [[buffer(0)]], const device float* w [[buffer(1)]],
                      constant uint4& shape [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
    uint n=shape.x, groups=n/128;
    device float* p=x+row*shape.z+tid*4;
    w+=(row%shape.y)*n+tid*4;
    float a=0;
    for(uint j=0;j<4;++j) a=fma(p[j],p[j],a);
    a=simd_sum(a);
    if(groups>1) {
        threadgroup float partial[32]; threadgroup float factor[1];
        if(!lane) partial[sg]=a;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(!sg) {
            a=simd_sum(lane<groups?partial[lane]:0.f);
            if(!lane) factor[0]=precise::rsqrt(a/n+1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        a=factor[0];
    } else a=precise::rsqrt(a/n+1e-6f);
    for(uint j=0;j<4;++j) p[j]=bfround(w[j]*bfround(p[j]*a));
}

kernel void rotate_qk(device float* q [[buffer(0)]], device float* k [[buffer(1)]],
                      constant uint& pos [[buffer(2)]], uint3 i [[thread_position_in_grid]]) {
    uint lane=i.x, h=i.y, t=i.z;
    device float* p = h<16 ? q+t*8192+h*512 : k+t*512+(h-16)*256;
    float angle=float(pos+t)*exp2(-(float(lane)/32.f)*23.253496664211536f);
    float c=fast::cos(angle), s=fast::sin(angle);
    float a=p[lane], b=p[lane+32];
    p[lane]=bfround(a*c-b*s); p[lane+32]=bfround(a*s+b*c);
}

kernel void delta_norm(device float* x [[buffer(0)]], const device float* weight [[buffer(1)]],
                       const device float* gate [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    uint col=lane*4, base=row*128+col;
    float acc=0;
    for(uint i=0;i<4;++i) acc=fma(x[base+i],x[base+i],acc);
    float scale=precise::rsqrt(simd_sum(acc)/128.f+1e-6f);
    for(uint i=0;i<4;++i) {
        uint j=base+i; float z=gate[j], u=1.f/(1.f+precise::exp(abs(z)));
        x[j]=bfround(bfround(weight[col+i]*bfround(x[j]*scale))*(z<0.f?u:1.f-u));
    }
}

kernel void delta_qk_norm(device float* qkv [[buffer(0)]], uint2 row [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    device float* p=qkv+row.y*8192+row.x*128+lane*4;
    float sum=0.f;
    for(uint j=0;j<4;++j) sum=fma(p[j],p[j],sum);
    float z=precise::rsqrt(simd_sum(sum)/128.f+1e-6f/128.f);
    float scale=row.x<16 ? (1.f/128.f) : bfround(0.08838834764831845f);
    for(uint j=0;j<4;++j) p[j]=bfround(bfround(p[j]*z)*scale);
}

// One SIMD group per value lane. Carry each FP32 state tile across the whole chunk.
template<bool Verify>
inline void delta_step(device float* state, const device float* qkv, const device float* gates, device float* y,
                       uint tokens, device float* checkpoints, uint2 tile, uint lane, uint simd) {
    uint h = tile.y, v = tile.x * 4 + simd, col = lane * 4;
    device float4* dst = reinterpret_cast<device float4*>(state + (h*128+v)*128+col);
    float4 st = *dst;
    for (uint t=0; t<tokens; ++t) {
        const device float* x = qkv + t*8192;
        float4 q = *reinterpret_cast<const device float4*>(x + (h/2)*128+col);
        float4 k = *reinterpret_cast<const device float4*>(x + 2048+(h/2)*128+col);
        st *= gates[t*64+h];
        float pred = simd_sum(fma(st.w,k.w,fma(st.z,k.z,fma(st.y,k.y,st.x*k.x))));
        float d = (x[4096+h*128+v] - pred) * gates[t*64+32+h];
        st = fma(k, float4(d), st);
        float o = simd_sum(fma(st.w,q.w,fma(st.z,q.z,fma(st.y,q.y,st.x*q.x))));
        if (!lane) y[t*4096+h*128+v] = bfround(o);
        if(Verify && t+1<tokens) reinterpret_cast<device float4*>(checkpoints)[t*(32*128*32)+(h*128+v)*32+lane]=st;
    }
    *dst = st;
}

kernel void delta(device float* state [[buffer(0)]], const device float* qkv [[buffer(1)]],
                  const device float* gates [[buffer(2)]], device float* y [[buffer(3)]],
                  constant uint& tokens [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],
                  uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    delta_step<false>(state,qkv,gates,y,tokens,nullptr,tile,lane,sg);
}

kernel void delta_verify(device float* state [[buffer(0)]], const device float* qkv [[buffer(1)]],
                         const device float* gates [[buffer(2)]], device float* y [[buffer(3)]],
                         constant uint& tokens [[buffer(4)]], device float* checkpoints [[buffer(5)]],
                         uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    delta_step<true>(state,qkv,gates,y,tokens,checkpoints,tile,lane,sg);
}
