// Compare Metal's compact decode and prefill kernels against a scalar unpack.
#define main qwen_cli_main
#include "qwen4_runner.mm"
#undef main

static V scalar(const char* raw,U in,U out,U bits,const V& x,U tokens) {
    auto w=reinterpret_cast<const uint32_t*>(raw);
    auto scale=reinterpret_cast<const uint16_t*>(raw+size_t(in)*out*bits/8);
    V result(tokens*out);
    U mask=(1u<<bits)-1;
    for(U t=0;t<tokens;++t) for(U row=0;row<out;++row) {
        double sum=0;
        for(U i=0;i<in;++i) {
            size_t bit=(size_t(row)*in+i)*bits;
            U shift=bit%32, word=w[bit/32]>>shift;
            if(shift+bits>32) word|=w[bit/32+1]<<(32-shift);
            float value=(float(word&mask)-float(mask)*0.5f)*b16(scale[row*(in/64)+i/64]);
            sum+=double(value)*x[t*in+i];
        }
        result[t*out+row]=bf(float(sum));
    }
    return result;
}

static void checkNear(const V& ref,const V& gpu,const char* path) {
    double error=0,energy=0;
    for(size_t i=0;i<ref.size();++i) {
        error+=std::pow(double(gpu[i])-ref[i],2); energy+=double(ref[i])*ref[i];
    }
    double relative=std::sqrt(error/energy);
    check(relative<0.004,"compact kernel disagreement");
    std::cout<<path<<" relative_rmse="<<relative<<'\n';
}

int main(int argc,char** argv) { @autoreleasepool { try {
    check(argc==4,"usage: test-symmetric METALLIB SAMPLE_EXPERT_BIN BITS");
    U bits=U(std::stoul(argv[3])); check(bits==2 || bits==3,"expected 2 or 3 bits");
    size_t matrix=H*512*(4*bits+1)/32;
    Metal metal(argv[1]);
    auto weights=metal.buffer(3*matrix);
    File f(argv[2],3*matrix); f.read(0,weights.contents,weights.length);
    auto raw=static_cast<const char*>(weights.contents);
    for(U proj=0;proj<3;++proj) {
        U in=proj==2?512:H,out=proj==2?H:512;
        Mat m{matrix*proj,matrix*proj+size_t(in)*out*bits/8,matrix*proj+size_t(in)*out*bits/8,in,out,bits};
        for(U tokens:{1,4,16}) {
            V x(tokens*in);
            for(U i=0;i<x.size();++i) x[i]=(int((i*7001u+37)%127)-63)/128.f;
            V ref=scalar(raw+matrix*proj,in,out,bits,x,tokens);
            metal.begin(); auto input=metal.put(x), output=metal.reserve(tokens*out);
            if(tokens==16) metal.promptGemm(weights,m,input,output,tokens);
            else if(tokens==4) metal.expertLinear(weights,m,input,output,tokens);
            else metal.linear(weights,m,input,output,tokens);
            metal.finish(); checkNear(ref,metal.get(output,tokens*out),tokens==16?"prefill GEMM":tokens==4?"4-column expert":"decode GEMV");
        }
    }
    V x(H);
    for(U i=0;i<x.size();++i) x[i]=(int((i*7001u+37)%127)-63)/128.f;
    auto gate=scalar(raw,H,512,bits,x,1), up=scalar(raw+matrix,H,512,bits,x,1);
    for(U i=0;i<512;++i) gate[i]=bf(silu(gate[i])*up[i]);
    size_t w=H*512*bits/8;
    metal.begin(); auto input=metal.put(x), output=metal.reserve(512);
    metal.expertGateUp(weights,{0,w,w,H,512,bits},{matrix,matrix+w,matrix+w,H,512,bits},input,output,1);
    metal.finish(); checkNear(gate,metal.get(output,512),"fused gate/up");
    std::cout<<"PASS symmetric "<<bits<<"-bit\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } } }
