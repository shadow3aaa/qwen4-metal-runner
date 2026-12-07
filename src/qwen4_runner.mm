#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <Accelerate/Accelerate.h>
#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <mach/mach_time.h>
#include <dispatch/dispatch.h>
#include <atomic>
#include <memory>

namespace fs = std::filesystem;
using V = std::vector<float>;
using U = uint32_t;
using Clock = std::chrono::steady_clock;
constexpr U H=2048, R=8192, K=8, E=256, L=40, VOCAB=248320, BS=8, EOS=248044;
constexpr U ExactContext=32768, MaxContext=131072, VerifyWidth=4, QsaBudget=2048, KvPageRows=4096, KvRowBytes=768, IndexRingRows=16;
constexpr U PrefillWidth=512, MaxPrefillWidth=1024;
enum class PrefillReadPolicy { Auto, Sparse, ReadAhead };
constexpr bool usePrefillReadAhead(PrefillReadPolicy policy,U rows) {
    return policy==PrefillReadPolicy::Auto ? rows==PrefillWidth || rows==MaxPrefillWidth :
           policy==PrefillReadPolicy::ReadAhead && rows>=256;
}
static_assert(usePrefillReadAhead(PrefillReadPolicy::Auto,512) &&
              usePrefillReadAhead(PrefillReadPolicy::Auto,1024) &&
              !usePrefillReadAhead(PrefillReadPolicy::Auto,511) &&
              !usePrefillReadAhead(PrefillReadPolicy::Sparse,512) &&
              usePrefillReadAhead(PrefillReadPolicy::ReadAhead,256) &&
              !usePrefillReadAhead(PrefillReadPolicy::ReadAhead,255));
constexpr size_t PAGE=16384, STRIDE=116*PAGE;

static void check(bool ok, const std::string& message) { if (!ok) throw std::runtime_error(message); }
static NSString* ns(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()]; }
static NSDictionary* json(const fs::path& path) {
    NSData* d=[NSData dataWithContentsOfFile:ns(path.string())]; NSError* err=nil;
    check(d!=nil, "cannot read " + path.string());
    id obj=[NSJSONSerialization JSONObjectWithData:d options:0 error:&err];
    check([obj isKindOfClass:[NSDictionary class]], "cannot parse " + path.string());
    return obj;
}
static std::string sstr(NSString* s) { return s ? std::string([s UTF8String]) : std::string(); }
static double elapsed(Clock::time_point p) { return std::chrono::duration<double>(Clock::now()-p).count(); }
struct GpuTiming {
    double device=0, wait=0, lifecycle=0;
    U buffers=0, waits=0;
    GpuTiming operator-(const GpuTiming& before) const {
        return {device-before.device, wait-before.wait, lifecycle-before.lifecycle, buffers-before.buffers, waits-before.waits};
    }
};
static double metalClock() {
    static const double scale=[] { mach_timebase_info_data_t info; mach_timebase_info(&info);
        return 1e-9*info.numer/info.denom; }();
    return double(mach_absolute_time())*scale;
}
struct Interval { double start,end; };
struct DecodeTimeline {
    std::vector<Interval> device, sync, io;
    void reset() { device.clear(); sync.clear(); io.clear(); }
    static double overlap(const std::vector<Interval>& a,const std::vector<Interval>& b) {
        size_t i=0,j=0; double seconds=0;
        while(i<a.size() && j<b.size()) {
            seconds+=std::max(0.,std::min(a[i].end,b[j].end)-std::max(a[i].start,b[j].start));
            if(a[i].end<b[j].end) ++i; else ++j;
        }
        return seconds;
    }
    double exclusiveSync() const {
        // Union the IO and GPU intervals before discounting host waits.
        std::vector<Interval> busy;
        busy.reserve(device.size()+io.size());
        auto d=device.begin(), r=io.begin();
        while(d!=device.end() || r!=io.end()) {
            auto x=(r==io.end() || (d!=device.end() && d->start<=r->start))?*d++:*r++;
            if(!busy.empty() && x.start<=busy.back().end) busy.back().end=std::max(x.end,busy.back().end);
            else busy.push_back(x);
        }
        double sum=0; for(auto x:sync) sum+=x.end-x.start;
        return sum-overlap(sync,busy);
    }
};
static float bf(float f) {
    U b=std::bit_cast<U>(f); return std::bit_cast<float>((b+0x7fffu+((b>>16)&1u))&0xffff0000u);
}
static float b16(uint16_t x) { return std::bit_cast<float>(U(x)<<16); }
static float sigb(float x) {
    float y=bf(1.f/bf(1.f+bf(std::exp(std::abs(x)))));
    return x<0.f?y:bf(1.f-y);
}
static float silu(float x) { return bf(x*sigb(x)); }
static float dp(const float* a,const float* b,U count) {
    float v; vDSP_dotpr(a,1,b,1,&v,count); return v;
}
static void rms(float* x, const float* w, U n, float eps=1e-6f) {
    float z=1.f/std::sqrt(dp(x,x,n)/float(n)+eps);
    for (U i=0;i<n;++i) x[i]=w ? bf(bf(x[i]*z)*w[i]) : bf(x[i]*z);
}

struct File {
    int fd=-1;
    struct ReadStats {
        uint64_t calls=0, total=0;
        size_t maxRequest=0,maxReturned=0;
        void add(ReadStats b) {
            calls+=b.calls; total+=b.total;
            maxRequest=std::max(maxRequest,b.maxRequest); maxReturned=std::max(maxReturned,b.maxReturned);
        }
    };
    File(const fs::path& p, size_t bytes) {
        fd=::open(p.c_str(),O_RDONLY | O_CLOEXEC); check(fd>=0,"open failed: "+p.string());
        struct stat s{};
        if (fstat(fd,&s) || size_t(s.st_size)!=bytes) { close(fd); throw std::runtime_error("wrong size: "+p.string()); }
    }
    ~File() { if(fd>=0) close(fd); }
    File(const File&)=delete;
    void uncached() const {
        if(fcntl(fd,F_NOCACHE,1)<0) throw std::runtime_error("F_NOCACHE: "+std::string(strerror(errno)));
    }
    void read(size_t offset, void* dest, size_t bytes,ReadStats* stats=nullptr) const {
        auto p=static_cast<char*>(dest);
        while (bytes) {
            ssize_t n=pread(fd,p,bytes,off_t(offset));
            if (n<0 && errno==EINTR) continue;
            check(n>0,"pread failed at " + std::to_string(offset));
            if(stats) { ++stats->calls; stats->total+=size_t(n);
                        stats->maxRequest=std::max(stats->maxRequest,bytes); stats->maxReturned=std::max(stats->maxReturned,size_t(n)); }
            p+=n; offset+=n; bytes-=n;
        }
    }
};
struct Mapping {
    char* data; size_t size;
    Mapping(const File& f,size_t bytes):data(static_cast<char*>(mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,f.fd,0))),size(bytes) {
        check(data!=MAP_FAILED,"resident mmap failed");
    }
    ~Mapping(){ munmap(data,size); }
};

struct LinearArgs { U in, out, tokens, bits, round; };
struct Mat { size_t w,s,b; U in,out,bits; };

class Metal {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> linearP, mmaP, swigluP, deltaP, pleP, deltaGateP, softmaxP, sdpaP, sdpaPromptP, normP, deltaNormP, routerP, rotaryP, deltaQKNormP;
    id<MTLBuffer> scratch;
    id<MTLComputePipelineState> verifyLinearP, verifyDeltaP, expertLinearP, promptGemmP, sdpaQ4P;
    size_t top=0;
public:
    bool verifyBatch=false, promptHalfDense=false, promptHalfExperts=false;
    uint64_t halfDenseCalls=0, halfExpertCalls=0;
    enum Fast { MixLow, MixOut, Conv, Gates, PleValue, PleAdd, Top8, Cache, Copy, HcNorm, ReduceInject, ExpertGateUp,
                QsaPool, QsaRope, QsaScores, QsaSelect, PromptConv, KvPack, QsaRaw, FastCount };
    std::array<id<MTLComputePipelineState>,FastCount> fastP;
    struct Slice { id<MTLBuffer> buffer; size_t offset; };
    id<MTLCommandBuffer> command;
    id<MTLComputeCommandEncoder> enc;
    double seconds=0;
    bool profile=false;
    GpuTiming timing;
    DecodeTimeline timeline;
    bool capturePrefillGpu=false;
    std::vector<Interval> prefillGpu;
    bool fastTiming=false;
    size_t scratchSize=64u<<20;
    id<MTLComputePipelineState> compactGateUpP,compactGateUp4P;
    bool multiExpertVerify=true;
    Metal(const fs::path& path) {
        dev=MTLCreateSystemDefaultDevice(); check(dev!=nil,"no Metal GPU");
        queue=[dev newCommandQueue]; NSError* err=nil;
        id<MTLLibrary> lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:ns(path.string())] error:&err];
        check(lib!=nil,"Metal library: "+sstr(err.localizedDescription));
        auto pipe=[&](NSString* name) {
            NSError* e=nil; auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&e];
            check(p!=nil && p.threadExecutionWidth==32,"Metal pipeline: "+sstr(name)+" "+sstr(e.localizedDescription)); return p;
        };
        linearP=pipe(@"linear"); mmaP=pipe(@"linear_mma8"); swigluP=pipe(@"swiglu"); deltaP=pipe(@"delta");
        pleP=pipe(@"ple_coeff"); deltaGateP=pipe(@"delta_gates"); softmaxP=pipe(@"route_softmax"); scratch=buffer(scratchSize);
        sdpaP=pipe(@"sdpa_small");
        sdpaQ4P=pipe(@"sdpa_q4");
        sdpaPromptP=pipe(@"sdpa_prompt");
        normP=pipe(@"normalize");
        deltaNormP=pipe(@"delta_norm");
        routerP=pipe(@"router_prompt");
        rotaryP=pipe(@"rotate_qk");
        deltaQKNormP=pipe(@"delta_qk_norm");
        verifyLinearP=pipe(@"linear_verify4"); verifyDeltaP=pipe(@"delta_verify");
        expertLinearP=pipe(@"linear_expert4");
        // Old metallibs may still run the original affine pack.
        if([lib newFunctionWithName:@"expert_gate_up_compact"]) compactGateUpP=pipe(@"expert_gate_up_compact");
        if([lib newFunctionWithName:@"expert_gate_up_compact4"]) compactGateUp4P=pipe(@"expert_gate_up_compact4");
        promptGemmP=pipe(@"prompt_gemm_half");
        const std::array<NSString*,FastCount> names={@"decode_mix_low",@"decode_mix_out",
             @"decode_conv",@"decode_gates",@"decode_ple_value",@"decode_ple_add",@"decode_top8",@"decode_cache",@"decode_copy",
              @"decode_hc_norm",@"decode_reduce_inject",@"expert_gate_up",@"qsa_pool",@"qsa_index_rope",@"qsa_scores",@"qsa_select",@"prefill_conv",@"kv_pack",@"qsa_write_raw"};
        for(U i=0;i<FastCount;++i) fastP[i]=pipe(names[i]);
    }
    ~Metal() { discardEncoding(); }
    size_t maxBuffer() const { return dev.maxBufferLength; }
    id<MTLBuffer> buffer(size_t bytes) {
        auto ret=[dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        check(ret!=nil,"Metal shared allocation failed: "+std::to_string(bytes)); return ret;
    }
    id<MTLBuffer> mapped(void* ptr,size_t bytes) {
        auto ret=[dev newBufferWithBytesNoCopy:ptr length:bytes options:MTLResourceStorageModeShared deallocator:nil];
        check(ret!=nil,"Metal no-copy resident mapping failed"); return ret;
    }
    id<MTLSharedEvent> sharedEvent() { return [dev newSharedEvent]; }
    void ensureScratch(size_t bytes) {
        if(bytes>scratchSize) { scratch=buffer(bytes); scratchSize=bytes; }
    }
    void begin(bool reset=true,id<MTLSharedEvent> event=nil,uint64_t ready=0) {
        auto start=profile?Clock::now():Clock::time_point{};
        double t=fastTiming?metalClock():0;
        if(reset) top=0;
        command=[queue commandBuffer];
        if(event) [command encodeWaitForEvent:event value:ready];
        enc=[command computeCommandEncoder];
        if(fastTiming) timeline.sync.push_back({t,metalClock()});
        if(profile) timing.lifecycle+=elapsed(start);
    }
    id<MTLCommandBuffer> submit() {
        double t=profile?metalClock():0;
        [enc endEncoding]; [command commit];
        auto cb=command; enc=nil; command=nil;
        if(profile) { double end=metalClock(); timeline.sync.push_back({t,end}); timing.lifecycle+=end-t; ++timing.buffers; }
        return cb;
    }
    void discardEncoding() {
        if(enc) [enc endEncoding];
        enc=nil; command=nil;
    }
    double collect(id<MTLCommandBuffer> cb,double notBefore=0) {
        check(cb.status==MTLCommandBufferStatusCompleted,"Metal execution: "+sstr(cb.error.localizedDescription));
        if(!profile) return 0;
        double start=cb.GPUStartTime,end=cb.GPUEndTime;
        check(start>0 && end>=start,"Metal GPU timestamps unavailable");
        start=std::max(start,notBefore);
        // A single ordered queue: clip any driver timestamp overlap to the union.
        if(!timeline.device.empty()) start=std::max(start,timeline.device.back().end);
        double duration=std::max(0.,end-start);
        if(duration>0) timeline.device.push_back({start,end});
        if(capturePrefillGpu && duration>0) prefillGpu.push_back({start,end});
        timing.device+=duration;
        return duration;
    }
    void waitFast(id<MTLCommandBuffer> cb) {
        double t=metalClock(); [cb waitUntilCompleted]; double end=metalClock();
        seconds+=end-t;
        if(profile) { timeline.sync.push_back({t,end}); timing.wait+=end-t; ++timing.waits; }
    }
    void finish() {
        auto now=Clock::now(); [enc endEncoding]; [command commit];
        const auto submitted=profile?Clock::now():Clock::time_point{};
        [command waitUntilCompleted];
        const auto done=profile?Clock::now():Clock::time_point{};
        check(command.status==MTLCommandBufferStatusCompleted,"Metal execution: "+sstr(command.error.localizedDescription));
        seconds+=elapsed(now);
        if(profile) {
            // Metal's device timestamps are available only after completion.
            double start=command.GPUStartTime, end=command.GPUEndTime;
            check(start>0 && end>=start,"Metal GPU timestamps unavailable");
            if(capturePrefillGpu) prefillGpu.push_back({start,end});
            timing.device+=end-start;
            timing.wait+=std::chrono::duration<double>(done-submitted).count();
            timing.lifecycle+=std::chrono::duration<double>(submitted-now).count();
            ++timing.buffers;
            ++timing.waits;
            auto release=Clock::now(); enc=nil; command=nil;
            timing.lifecycle+=elapsed(release);
        } else { enc=nil; command=nil; }
    }
    size_t reserve(size_t n) {
        auto off=top; top=(top+n*sizeof(float)+63)&~size_t(63); check(top<=scratchSize,"scratch overflow"); return off;
    }
    size_t scratchMark() const { return top; }
    void rewindScratch(size_t mark) { check(!enc && mark<=top,"unsafe scratch rewind"); top=mark; }
    size_t put(std::span<const float> v) { size_t o=reserve(v.size()); memcpy(at(o),v.data(),v.size_bytes()); return o; }
    float* at(size_t o) { return reinterpret_cast<float*>(static_cast<char*>(scratch.contents)+o); }
    V get(size_t o,size_t n) { return V(at(o),at(o)+n); }
    Slice buf(size_t o) { return {scratch,o}; }
    void dispatch(id<MTLComputePipelineState> p,std::initializer_list<Slice> args,MTLSize grid,MTLSize group,
                  std::span<const U> constants={},bool threads=false) {
        [enc setComputePipelineState:p]; U i=0;
        for(auto a:args) [enc setBuffer:a.buffer offset:a.offset atIndex:i++];
        if(!constants.empty()) [enc setBytes:constants.data() length:constants.size_bytes() atIndex:i];
        if(threads) [enc dispatchThreads:grid threadsPerThreadgroup:group];
        else [enc dispatchThreadgroups:grid threadsPerThreadgroup:group];
    }
    void point(Fast p,U n,std::initializer_list<Slice> args,std::span<const U> constants={}) {
        dispatch(fastP[p],args,MTLSizeMake(n,1,1),MTLSizeMake(128,1,1),constants,true);
    }
    void promptGemm(id<MTLBuffer> weights,const Mat& m,size_t x,size_t y,U n) {
        LinearArgs args{m.in,m.out,n,m.bits,1};
        [enc setComputePipelineState:promptGemmP];
        [enc setBuffer:weights offset:m.w atIndex:0]; [enc setBuffer:weights offset:m.s atIndex:1];
        [enc setBuffer:weights offset:m.b atIndex:2]; [enc setBuffer:scratch offset:x atIndex:3];
        [enc setBuffer:scratch offset:y atIndex:4]; [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m.out+31)/32,(n+31)/32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    void promptLinear(id<MTLBuffer> weights,const Mat& m,size_t x,size_t y,U n,bool round=true) {
        if(promptHalfDense && round && n>=16 && m.out>=32 && m.in%64==0 && m.bits==8) {
            ++halfDenseCalls;
            promptGemm(weights,m,x,y,n);
            return;
        }
        for(U t=0;t<n;t+=BS)
            linear(weights,m,x+size_t(t)*m.in*sizeof(float),y+size_t(t)*m.out*sizeof(float),std::min(BS,n-t),round);
    }
    void expertLinear(id<MTLBuffer> weights,const Mat& m,size_t x,size_t y,U n) {
        if(promptHalfExperts && n>=16) { ++halfExpertCalls; promptGemm(weights,m,x,y,n); return; }
        if(n==1) { linear(weights,m,x,y,n); return; }
        LinearArgs args{m.in,m.out,n,m.bits,1};
        [enc setComputePipelineState:expertLinearP];
        [enc setBuffer:weights offset:m.w atIndex:0]; [enc setBuffer:weights offset:m.s atIndex:1];
        [enc setBuffer:weights offset:m.b atIndex:2]; [enc setBuffer:scratch offset:x atIndex:3];
        [enc setBuffer:scratch offset:y atIndex:4]; [enc setBytes:&args length:sizeof(args) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m.out+3)/4,(n+3)/4,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    void linear(id<MTLBuffer> weights, const Mat& m,size_t x,size_t y,U tokens,bool round=true) {
        check(m.bits==0 || ((m.bits==8 || m.bits==4) && m.in%256==0) || (((m.bits>=2 && m.bits<=3) || m.bits==5) && m.in%512==0),
              "unsupported affine geometry");
        if(verifyBatch && tokens>1 && round && m.bits==4 && m.out==VOCAB) {
            expertLinear(weights,m,x,y,tokens); return;
        }
        bool verify=verifyBatch && tokens>1 && (m.bits==0 || m.bits==8);
        if(!m.bits && tokens>1 && !verify) {
            check(m.in==2048 && m.out==256,"unexpected router geometry");
            [enc setComputePipelineState:routerP];
            [enc setBuffer:weights offset:m.w atIndex:0]; [enc setBuffer:scratch offset:x atIndex:1];
            [enc setBuffer:scratch offset:y atIndex:2]; [enc setBytes:&tokens length:4 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
            return;
        }
        LinearArgs p{m.in,m.out,tokens,m.bits,U(round)};
        bool mma=!verify && m.bits==8 && tokens>=4 && m.out>=512 && m.in>=512 && m.out%16==0 && m.in%128==0 && m.in*m.out>=1048576;
        [enc setComputePipelineState:(verify?verifyLinearP:(mma?mmaP:linearP))];
        [enc setBuffer:weights offset:m.w atIndex:0]; [enc setBuffer:weights offset:m.s atIndex:1];
        [enc setBuffer:weights offset:m.b atIndex:2]; [enc setBuffer:scratch offset:x atIndex:3];
        [enc setBuffer:scratch offset:y atIndex:4]; [enc setBytes:&p length:sizeof(p) atIndex:5];
        [enc dispatchThreadgroups:(mma?MTLSizeMake(m.out/8,1,1):MTLSizeMake((m.out+3)/4,verify?1:tokens,1)) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    void barrier() { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    void expertGateUp(id<MTLBuffer> weights,const Mat& g,const Mat& u,size_t x,size_t y,U n) {
        if(g.bits==2 || g.bits==3) {
            check(compactGateUpP!=nil,"compact experts require a rebuilt Metal library");
            if(n>1 && n<=VerifyWidth && multiExpertVerify && compactGateUp4P) {
                U dims[]={g.bits,n};
                dispatch(compactGateUp4P,{{weights,g.w},{weights,g.s},{weights,u.w},{weights,u.s},buf(x),buf(y)},
                         MTLSizeMake(512/4,1,1),MTLSizeMake(128,1,1),dims);
                return;
            }
            dispatch(compactGateUpP,{{weights,g.w},{weights,g.s},{weights,u.w},{weights,u.s},buf(x),buf(y)},
                     MTLSizeMake(512/4,n,1),MTLSizeMake(128,1,1),{&g.bits,1});
            return;
        }
        dispatch(fastP[ExpertGateUp],{{weights,g.w},{weights,g.s},{weights,g.b},{weights,u.w},{weights,u.s},{weights,u.b},buf(x),buf(y)},
                 MTLSizeMake(512/4,n,1),MTLSizeMake(128,1,1));
    }
    void swiglu(size_t gate,size_t up,U n) {
        [enc setComputePipelineState:swigluP]; [enc setBuffer:scratch offset:gate atIndex:0];
        [enc setBuffer:scratch offset:up atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    void routeSoftmax(size_t v,U n) {
        [enc setComputePipelineState:softmaxP]; [enc setBuffer:scratch offset:v atIndex:0];
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    void normalize(size_t x,size_t w,U width,U streams,U rows,U stride=0) {
        U dims[4]={width,streams,stride?stride:width,0};
        [enc setComputePipelineState:normP]; [enc setBuffer:scratch offset:x atIndex:0]; [enc setBuffer:scratch offset:w atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rows,1,1) threadsPerThreadgroup:MTLSizeMake(width/4,1,1)];
    }
    void deltaNorm(size_t x,size_t w,size_t gate,U n) {
        [enc setComputePipelineState:deltaNormP]; [enc setBuffer:scratch offset:x atIndex:0];
        [enc setBuffer:scratch offset:w atIndex:1]; [enc setBuffer:scratch offset:gate atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n*32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
    V delta(id<MTLBuffer> state,V& qkv,V& gates,const V& param,U n,bool capture) {
        begin(); auto x=put(qkv),g=put(gates),y=reserve(n*4096),p=put(param);
        encodeDelta(state,x,g,y,p,n);
        finish(); if(capture) { gates=get(g,n*64); qkv=get(x,n*8192); } return get(y,n*4096);
    }
    void encodeDelta(id<MTLBuffer> state,size_t x,size_t g,size_t y,size_t p,U n,id<MTLBuffer> checkpoints=nil) {
        [enc setComputePipelineState:deltaQKNormP]; [enc setBuffer:scratch offset:x atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(32,n,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [enc setComputePipelineState:deltaGateP]; [enc setBuffer:scratch offset:g atIndex:0]; [enc setBuffer:scratch offset:p atIndex:1];
        [enc dispatchThreads:MTLSizeMake(n*32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        barrier();
        [enc setComputePipelineState:(checkpoints?verifyDeltaP:deltaP)]; [enc setBuffer:state offset:0 atIndex:0];
        [enc setBuffer:scratch offset:x atIndex:1]; [enc setBuffer:scratch offset:g atIndex:2];
        [enc setBuffer:scratch offset:y atIndex:3]; [enc setBytes:&n length:4 atIndex:4];
        if(checkpoints) [enc setBuffer:checkpoints offset:0 atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(32,32,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    V pleCoeff(const V& key,const V& query,U n,bool keepScratch=false) {
        begin(!keepScratch); auto k=put(key),q=put(query),y=reserve(n*4);
        encodePleCoeff(k,q,y,n);
        finish(); return get(y,n*4);
    }
    void encodePleCoeff(size_t k,size_t q,size_t y,U n) {
        [enc setComputePipelineState:pleP]; [enc setBuffer:scratch offset:k atIndex:0];
        [enc setBuffer:scratch offset:q atIndex:1]; [enc setBuffer:scratch offset:y atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(n*4,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
    }
    void useKvPages(const std::vector<id<MTLBuffer>>& pages) {
        for(auto p:pages) [enc useResource:p usage:MTLResourceUsageRead];
    }
    void encodeSDPA(size_t q,Slice k,Slice v,size_t y,U pos,U n,U selected=0,size_t keys=0,id<MTLBuffer> pages=nil) {
        bool tiled=n>=5 && pos+n<=32;
        [enc setComputePipelineState:(pages?sdpaQ4P:tiled?sdpaPromptP:sdpaP)];
        [enc setBuffer:scratch offset:q atIndex:0];
        if(pages) [enc setBuffer:pages offset:0 atIndex:1];
        else { [enc setBuffer:k.buffer offset:k.offset atIndex:1]; [enc setBuffer:v.buffer offset:v.offset atIndex:2]; }
        [enc setBuffer:scratch offset:y atIndex:3];
        U dims[2]={pos,tiled?n:selected};
        [enc setBytes:dims length:sizeof(dims) atIndex:4];
        if(!tiled) [enc setBuffer:scratch offset:keys atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(16,tiled?1:n,1) threadsPerThreadgroup:MTLSizeMake(tiled?128:1024,1,1)];
    }
    void encodeRotary(size_t qa,size_t ka,size_t qn,size_t kn,U pos,U n) {
        normalize(qa,qn,256,1,n*16,512); normalize(ka,kn,256,1,n*2); barrier();
        [enc setComputePipelineState:rotaryP];
        [enc setBuffer:scratch offset:qa atIndex:0]; [enc setBuffer:scratch offset:ka atIndex:1];
        [enc setBytes:&pos length:4 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1,18,n) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    }
};

class Weights {
    NSDictionary* layout;
    File resident;
    Mapping image;
    std::vector<id<MTLBuffer>> buffers;
    size_t window;
    NSDictionary* tensors;
    NSDictionary* expertFields;
    std::unique_ptr<File> detachedEmbedding;
public:
    File experts, engram;
    size_t expertStride=STRIDE;
    U compactBits=0;
    std::array<size_t,16> tableBase{}, tableRows{};
    struct Projection { id<MTLBuffer> buf; Mat mat; };
    Weights(const fs::path& path,Metal& gpu):layout(json(path/"layout.json")),
        resident(path/"resident.bin",[layout[@"resident"][@"size"] unsignedLongLongValue]),
        image(resident,[layout[@"resident"][@"size"] unsignedLongLongValue]),
        experts(path/"experts.bin",[layout[@"experts"][@"size"] unsignedLongLongValue]),
        engram(path/"engram.bin",[layout[@"engram"][@"size"] unsignedLongLongValue]) {
        check([layout[@"format"] isEqualToString:@"qwen4-runner-pack-v1"] && [layout[@"text_only"] boolValue],"wrong pack format");
        NSDictionary* em=layout[@"experts"];
        expertStride=[em[@"stride"] unsignedLongLongValue];
        if(em[@"format"]) {
            compactBits=[em[@"bits"] unsignedIntValue];
            check([em[@"format"] isEqualToString:@"symmetric-midrise-g64-v1"] && (compactBits==2 || compactBits==3),"unknown expert format");
        }
        size_t expected=compactBits?size_t(3)*H*512*(4*compactBits+1)/32:STRIDE;
        check(expertStride==expected && expertStride%PAGE==0 && [em[@"size"] unsignedLongLongValue]==L*E*expertStride,"wrong expert stride or size");
        check([layout[@"engram"][@"row_stride"] intValue]==72,"wrong PLE stride");
        tensors=layout[@"resident"][@"tensors"]; expertFields=layout[@"experts"][@"fields"];
        if(NSDictionary* embed=layout[@"embedding"]) {
            check([embed[@"file"] isEqualToString:@"embedding.bin"] && [embed[@"format"] isEqualToString:@"affine8-g64-row-v1"] &&
                  [embed[@"stride"] unsignedLongLongValue]==H+H/16 && [embed[@"size"] unsignedLongLongValue]==VOCAB*(H+H/16),
                  "wrong detached embedding layout");
            detachedEmbedding=std::make_unique<File>(path/"embedding.bin",VOCAB*(H+H/16));
        }
        // The 0.51 GB LM head and embedding are the largest tensors. Overlapping
        // virtual views alias the same pages, so even a matrix crossing a window is not copied.
        window=std::min(size_t(1)<<30,(gpu.maxBuffer()/2/PAGE)*PAGE);
        check(window>=(size_t(512)<<20),"unexpected Metal maxBufferLength");
        for (size_t i=0;i<image.size;i+=window) buffers.push_back(gpu.mapped(image.data+i,std::min(2*window,image.size-i)));
        NSArray* tables=layout[@"engram"][@"tables"]; check(tables.count==16,"wrong PLE table count");
        for (U i=0;i<16;++i) { tableBase[i]=[tables[i][@"offset"] unsignedLongLongValue]; tableRows[i]=[tables[i][@"rows"] unsignedLongLongValue]; }
    }
    NSDictionary* tensor(const std::string& name) const {
        NSDictionary* d=tensors[ns(name)]; check(d!=nil,"missing " + name); return d;
    }
    static size_t offset(NSDictionary* d) { return [d[@"offset"] unsignedLongLongValue]; }
    size_t offs(const std::string& name) const { return offset(tensor(name)); }
    Projection proj(const std::string& name) const {
        auto d=tensor(name+".weight"); NSArray* shape=d[@"shape"];
        U bits=[d[@"quantization"][@"bits"] unsignedIntValue]; size_t w=offset(d);
        size_t s=bits?offs(name+".scales"):w,b=bits?offs(name+".biases"):w;
        size_t lo=std::min({w,s,b}), base=lo/window*window, end=base+buffers[lo/window].length;
        check(std::max({w+[d[@"nbytes"] unsignedLongLongValue],s+(bits?[tensor(name+".scales")[@"nbytes"] unsignedLongLongValue]:0),b+(bits?[tensor(name+".biases")[@"nbytes"] unsignedLongLongValue]:0)})<=end,"matrix crosses Metal window: "+name);
        U in=[shape[1] unsignedIntValue],out=[shape[0] unsignedIntValue];
        return {buffers[lo/window],{w-base,s-base,b-base,bits?in*32/bits:in,out,bits}};
    }
    Mat expert(const std::string& name,size_t base,U in,U out,U bits) const {
        if(compactBits) {
            size_t n=size_t(in)*out, weight=n*compactBits/8, scales=n/32;
            U index=name=="gate_proj"?0:name=="up_proj"?1:2;
            size_t offset=(weight+scales)*index;
            check(offset+weight+scales<=expertStride && base==0,"bad compact expert offset");
            return {offset,offset+weight,offset+weight,in,out,compactBits};
        }
        auto get=[&](const char* f){ return base+offset(expertFields[ns(name+f)]); };
        return {get(".weight"),get(".scales"),get(".biases"),in,out,bits};
    }
    V bfWeights(const std::string& name) const {
        auto t=tensor(name); check([t[@"dtype"] isEqualToString:@"BF16"],"expected BF16: "+name);
        size_t count=[t[@"nbytes"] unsignedLongLongValue]/2;
        auto p=reinterpret_cast<const uint16_t*>(image.data+offset(t));
        V result(count); std::transform(p,p+count,result.begin(),b16); return result;
    }
    V embedding(std::span<const int32_t> ids) const {
        const auto w=detachedEmbedding?nullptr:reinterpret_cast<const uint8_t*>(image.data+offs("model.embed_tokens.weight"));
        const auto s=detachedEmbedding?nullptr:reinterpret_cast<const uint16_t*>(image.data+offs("model.embed_tokens.scales"));
        const auto b=detachedEmbedding?nullptr:reinterpret_cast<const uint16_t*>(image.data+offs("model.embed_tokens.biases"));
        alignas(uint16_t) std::array<uint8_t,H+H/16> buf;
        V vec(ids.size()*R);
        for (size_t j=0;j<ids.size();++j) {
            size_t t=ids[j]; check(t<VOCAB,"invalid token ID");
            const uint8_t* row;
            const uint16_t *scale,*bias;
            if(detachedEmbedding) {
                detachedEmbedding->read(t*buf.size(),buf.data(),buf.size());
                row=buf.data(); scale=reinterpret_cast<const uint16_t*>(row+H); bias=scale+H/64;
            } else {
                row=w+t*H; scale=s+t*(H/64); bias=b+t*(H/64);
            }
            for (U i=0;i<H;++i) {
                float v=bf(std::fma(float(row[i]),b16(scale[i/64]),b16(bias[i/64])));
                for (U a=0;a<4;++a) vec[j*R+a*H+i]=v;
            }
        }
        return vec;
    }
};

struct Trace {
    fs::path root; std::string phase; U layer=0;
    bool detail() const {
        const char* n=std::getenv("QWEN_TRACE_LAYER");
        if(root.empty() || !n) return false;
        while(*n) {
            char* end=nullptr;
            U id=U(std::strtoul(n,&end,10));
            if(end==n) break;
            if(id==layer) return true;
            if(*end!=',') break;
            n=end+1;
        }
        return false;
    }
    template<class T> void write(const std::string& name, std::span<const T> data) const {
        if (root.empty()) return;
        char pref[16]; snprintf(pref,sizeof(pref),"layer_%02u",layer);
        auto dir=layer==L?"output":(layer>L?"inputs":pref);
        auto path=root/(std::string(dir)+"."+phase+"."+name+".bin");
        std::ofstream f(path,std::ios::binary); f.write(reinterpret_cast<const char*>(data.data()),data.size_bytes());
        check(bool(f),"trace write failed: "+path.string());
    }
    template<class T> void write(const std::string& name,const std::vector<T>& v) const { write(name,std::span<const T>(v)); }
};

static void conv_step(float* out,const float* x,float* hist,const float* w,U width,U dilation) {
    U keep=3*dilation;
    for (U c=0;c<width;++c) {
        const float* a=w+c*4;
        float sum=hist[c]*a[0]+hist[dilation*width+c]*a[1]+hist[2*dilation*width+c]*a[2]+x[c]*a[3];
        out[c]=silu(bf(sum));
    }
    memmove(hist,hist+width,(keep-1)*width*sizeof(float)); memcpy(hist+(keep-1)*width,x,width*sizeof(float));
}
static uint64_t mix64(uint64_t v) {
    v+=0x9e3779b97f4a7c15ULL; v=(v^(v>>30))*0xbf58476d1ce4e5b9ULL;
    v=(v^(v>>27))*0x94d049bb133111ebULL; return v^(v>>31);
}

#include "qwen4_expert_cache.inc"
#include "qwen4_mtp.inc"
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include "qwen4_prefix.inc"
#pragma clang diagnostic pop

class Runner {
#ifdef QWEN_CACHE_ISOLATION_TEST
    friend struct CacheIsolationTest;
#endif
    Metal gpu;
    Weights w;
    id<MTLBuffer> staging;
    std::unique_ptr<ExpertCache> cache;
    std::unique_ptr<MtpPack> mtp;
    std::array<id<MTLBuffer>,L> deltaState{};
    std::array<id<MTLBuffer>,L> convHist{};
    struct AttentionState {
        id<MTLBuffer> k,v,raw,blocks,table;
        std::vector<id<MTLBuffer>> pages;
        bool packed=false;
    };
    std::array<AttentionState,L> attentionState;
    AttentionState draftAttention;
    bool q4KV=false;
    U draftRows=0;
    V trunkHidden;
    id<MTLBuffer> pleHistory;
    U prev=EOS, older=EOS;
    size_t pos=0, context;
    std::array<Mat,3> expertMat;
    using P = Weights::Projection;
    U verifyWidth=0, verifyPrevious=0, checkpointRows=0;

    Mat cachedExpertMat(U slot,U projection) const {
        Mat m=expertMat[projection]; size_t off=slot*w.expertStride;
        m.w+=off; m.s+=off; m.b+=off; return m;
    }

    P projection(const std::string& name) const {
        if(!name.starts_with("draft.")) return w.proj(name);
        static const std::unordered_map<std::string,std::string> aliases={
            {"attn.input_mix_weight_down","hc_attn_down_inject"},{"attn.input_mix_weight_up","hc_attn_up"},
            {"ffn.input_mix_weight_down","hc_ffn_down_inject"},{"ffn.input_mix_weight_up","hc_ffn_up"},
            {"head.input_mix_weight_down","nextn.hc_head_down"},
            {"head.input_mix_weight_up","nextn.hc_head_up"},{"qsa.q_proj","attn_q"},
            {"qsa.k_proj","attn_k"},{"qsa.v_proj","attn_v"},{"qsa.o_proj","attn_output"},
            {"mlp.gate","ffn_gate_inp"},{"mlp.shared_expert_gate","ffn_gate_inp_shexp"},
            {"mlp.shared_expert.gate_proj","ffn_gate_shexp"},{"mlp.shared_expert.up_proj","ffn_up_shexp"},
            {"mlp.shared_expert.down_proj","ffn_down_shexp"},{"eh_proj","nextn.eh_proj"}};
        return mtp->project(aliases.at(name.substr(6))+".weight");
    }

    V lin(const std::string& name,const V& x,U n) { return projections(x,n,{name})[0]; }
    std::vector<V> projections(const V& x,U n,std::initializer_list<std::string> names,bool round=true) {
        std::vector<P> matrices; for (auto& name:names) matrices.push_back(projection(name));
        std::vector<size_t> dest;
        gpu.begin(); size_t in=gpu.put(x);
        for (auto& p:matrices) { check(x.size()==n*p.mat.in,"projection input shape mismatch");
            auto y=gpu.reserve(n*p.mat.out); gpu.linear(p.buf,p.mat,in,y,n,round); dest.push_back(y); }
        gpu.finish(); std::vector<V> ret;
        for (size_t i=0;i<dest.size();++i) ret.push_back(gpu.get(dest[i],n*matrices[i].mat.out));
        return ret;
    }
    std::pair<V,V> mixer(const std::string& name,const V& h,U n,bool inject,const Trace* tr=nullptr) {
        U stride=inject?260:256;
        V gain;
        if(name=="draft.attn") gain=mtp->gain("hc_attn_norm.weight",R);
        else if(name=="draft.ffn") gain=mtp->gain("hc_ffn_norm.weight",R);
        else if(name=="draft.head") gain=mtp->gain("nextn.hc_head_norm.weight",R);
        else gain=w.bfWeights(name+".hc_norm.weight");
        auto mat=projection(name+".input_mix_weight_down");
        gpu.begin(); auto x=gpu.put(h), weights=gpu.put(gain), y=gpu.reserve(n*stride);
        gpu.normalize(x,weights,H,4,n*4); gpu.barrier(); gpu.linear(mat.buf,mat.mat,x,y,n); gpu.finish();
        V norm=gpu.get(x,h.size()), down=gpu.get(y,n*stride), low(n*256), scale(n*4);
        for (U t=0;t<n;++t) {
            for (U i=0;i<256;++i) low[t*256+i]=silu(bf(down[t*stride+i]*.25f));
            if(inject) for (U i=0;i<4;++i) scale[t*4+i]=2.f*sigb(bf(down[t*stride+256+i]*.25f));
        }
        V gates=lin(name+".input_mix_weight_up",low,n), out(n*H);
        if(tr && tr->detail()){ tr->write("mix_normed",norm); tr->write("mix_down",down); tr->write("mix_low",low); tr->write("mix_up",gates); }
        for(U t=0;t<n;++t) for(U i=0;i<H;++i) {
            float sum=0;
            for(U a=0;a<4;++a) { U j=t*R+a*H+i; sum=bf(sum+bf(sigb(gates[j])*norm[j])); }
            out[t*H+i]=bf(sum*.25f);
        }
        return {std::move(out),std::move(scale)};
    }
    void inject(V& h,const V& x,const V& gates,U n) {
        for(U t=0;t<n;++t) for(U a=0;a<4;++a) for(U i=0;i<H;++i) {
            U j=t*R+a*H+i; h[j]=bf(h[j]+bf(x[t*H+i]*gates[t*4+a]));
        }
    }
    V pleEmbedding(std::span<const int32_t> ids,Trace& tr) {
        U n=U(ids.size()); V emb(n*H); std::vector<int32_t> rows(n*16);
        std::array<uint64_t,3> mul{}; uint64_t half=uint64_t(INT64_MAX)/VOCAB/2;
        for (U i=0;i<3;++i) mul[i]=2*(mix64(1234+0x9e3779b97f4a7c15ULL*(i+1))%half)+1;
        for(U t=0;t<n;++t) {
            U id=ids[t]; uint64_t hash=id*mul[0] ^ prev*mul[1];
            for(U a=0;a<16;++a) {
                if(a==8) hash^=(prev==EOS?EOS:older)*mul[2];
                size_t row=hash%w.tableRows[a]; rows[t*16+a]=int32_t(row);
                alignas(4) std::array<uint16_t,36> raw;
                w.engram.read(w.tableBase[a]+row*72,raw.data(),72);
                for (U i=0;i<128;++i) {
                    float q=(raw[i/4]>>(4*(i%4)))&15;
                    emb[t*H+a*128+i]=bf(std::fma(q,b16(raw[32+i/64]),b16(raw[34+i/64])));
                }
            }
            older=prev; prev=id;
        }
        tr.write("ple_rows",rows);
        if(!tr.root.empty()) tr.write("ple_history_xor_eos",std::vector<int32_t>{int32_t(older^EOS),int32_t(prev^EOS)});
        return emb;
    }
    void ple(V& h,std::span<const int32_t> ids,Trace& tr) {
        U n=U(ids.size()); V emb=pleEmbedding(ids,tr);
        std::string p="model.layers.1.ple.";
        auto a=projections(emb,n,{p+"key_proj",p+"value_proj"});
        if(tr.detail()) { tr.write("ple_emb",emb); tr.write("ple_key",a[0]); tr.write("ple_value",a[1]); }
        applyPLE(h,a[0],a[1],n,tr);
    }
    void applyPLE(V& h,V& key,const V& value,U n,Trace& tr,bool keepScratch=false) {
        const std::string p="model.layers.1.ple.";
        const V nk=w.bfWeights(p+"norm_key.weight"), nq=w.bfWeights(p+"norm_query.weight"),
                nc=w.bfWeights(p+"norm_conv.weight"), cw=w.bfWeights(p+"conv1d.weight");
        V query=h, gated(R), in(R), out(R), dbg2(n*R), dbg3(n*R);
        for(U t=0;t<n;++t) for(U g=0;g<4;++g) {
            size_t i=t*R+g*H;
            rms(key.data()+i,nk.data()+g*H,H); rms(query.data()+i,nq.data()+g*H,H);
        }
        V coeffs=gpu.pleCoeff(key,query,n,keepScratch);
        for(U t=0;t<n;++t) {
            for(U g=0;g<4;++g) {
                float coeff=coeffs[t*4+g];
                float gate=sigb(coeff==0.f ? 0.f : std::copysign(bf(std::sqrt(std::max(std::abs(coeff),1e-6f))),coeff));
                for(U j=0;j<H;++j) gated[g*H+j]=bf(gate*value[t*H+j]);
                std::copy_n(gated.data()+g*H,H,in.data()+g*H);
                rms(in.data()+g*H,nc.data()+g*H,H);
            }
            conv_step(out.data(),in.data(),floats(pleHistory).data(),cw.data(),R,3);
            std::copy(gated.begin(),gated.end(),dbg2.begin()+t*R);
            std::copy(out.begin(),out.end(),dbg3.begin()+t*R);
            for(U i=0;i<R;++i) h[t*R+i]=bf(h[t*R+i]+bf(gated[i]+out[i]));
        }
        tr.write("ple_conv",std::span<const float>(floats(pleHistory)));
        if(tr.detail()) { tr.write("ple_coeff",coeffs); tr.write("ple_gateout",dbg2); tr.write("ple_short",dbg3); tr.write("ple_hidden",h); }
    }
    V gdn(U l,const std::string& p,const V& x,U n,Trace& tr) {
        auto a=projections(x,n,{p+"in_proj_qkv",p+"in_proj_z",p+"in_proj_b",p+"in_proj_a"});
        V qkv(n*8192), gates(n*64);
        auto conv=w.bfWeights(p+"conv1d.weight"), alog=w.bfWeights(p+"A_log"), dt=w.bfWeights(p+"dt_bias");
        for(U t=0;t<n;++t) {
            conv_step(qkv.data()+t*8192,a[0].data()+t*8192,floats(convHist[l]).data(),conv.data(),8192,1);
            for (U g=0;g<32;++g) {
                float s=bf(a[3][t*32+g]+dt[g]);
                gates[t*64+g]=bf(std::max(0.f,s)+bf(std::log1p(bf(std::exp(-std::abs(s))))));
                gates[t*64+32+g]=sigb(a[2][t*32+g]);
            }
        }
        V z=gpu.delta(deltaState[l],qkv,gates,alog,n,tr.detail());
        auto norm=w.bfWeights(p+"norm.weight");
        if (tr.detail()) { tr.write("proj_qkv",a[0]); tr.write("qkv_normed",qkv); tr.write("delta_gates",gates); tr.write("gdn_raw",z); }
        if (!tr.root.empty()) {
            tr.write("gdn_conv",std::span<const float>(floats(convHist[l])));
            tr.write("gdn_state",std::span<const float>(static_cast<const float*>(deltaState[l].contents),32*128*128));
        }
        auto m=w.proj(p+"out_proj"); gpu.begin();
        auto z0=gpu.put(z), gain=gpu.put(norm), gate=gpu.put(a[1]), result=gpu.reserve(n*H);
        gpu.deltaNorm(z0,gain,gate,n); gpu.barrier(); gpu.linear(m.buf,m.mat,z0,result,n); gpu.finish();
        if(tr.detail()) tr.write("gdn_normed",std::span<const float>(gpu.at(z0),n*4096));
        return gpu.get(result,n*H);
    }
    V qsa(U l,const std::string& p,const V& x,U n,Trace& tr,bool cacheOnly=false) {
        growAttention(attentionState[l],U(pos),n);
        gpu.begin(); size_t input=gpu.put(x), keys=0;
        size_t out=qsaDecode(l,p,input,n,cacheOnly,&keys);
        gpu.finish();
        if(!tr.root.empty() && n==1) {
            U length=U(pos)+1;
            if(keys) tr.write("qsa_selected_0",std::span<const U>(reinterpret_cast<const U*>(gpu.at(keys)),QsaBudget+length%4));
            else { std::vector<U> selected(length); std::iota(selected.begin(),selected.end(),0); tr.write("qsa_selected_0",selected); }
        }
        return cacheOnly?V{}:gpu.get(out,n*H);
    }
    using ExpertJobs=std::map<int,std::vector<std::pair<U,U>>>;
    static ExpertJobs routeExperts(const V& logits,std::span<int32_t> ids,V& weights,U n) {
        ExpertJobs jobs;
        for(U t=0;t<n;++t) {
            std::array<int,E> ix; std::iota(ix.begin(),ix.end(),0);
            const float* a=logits.data()+t*E;
            std::partial_sort(ix.begin(),ix.begin()+K,ix.end(),[&](int l,int r){return a[l]==a[r]?l<r:a[l]>a[r];});
            for(U j=0;j<K;++j) { ids[t*K+j]=ix[j]; weights[t*K+j]=a[ix[j]]; jobs[ix[j]].emplace_back(t,j); }
        }
        return jobs;
    }
    V moe(U layer,const std::string& p,const V& x,U n,Trace& tr) {
        V logits=projections(x,n,{p+"gate"},false)[0];
        std::vector<int32_t> ids(n*K); V weights(n*K);
        auto jobs=routeExperts(logits,ids,weights,n);
        tr.write("router_ids",ids); tr.write("router_logits",logits);
        auto tm=Clock::now(); size_t i=0;
        const bool draft=p=="draft.mlp.";
        if(draft) {
            check(n==1,"MTP routes one token");
        } else {
            // Prompt experts never enter or age the decode LRU, including tails.
            for(const auto& [id,list]:jobs) {
                w.experts.read((layer*E+id)*w.expertStride,static_cast<char*>(staging.contents)+i++*w.expertStride,w.expertStride);
                expertBytes+=w.expertStride;
            }
        }
        ioSeconds+=elapsed(tm);
        // Isolate the routed/shared projections from router and attention.
        gpu.begin(); auto input=gpu.put(x), probabilities=gpu.put(weights); gpu.routeSoftmax(probabilities,n);
        struct Work { size_t x,g,u,y; U rows,slot; };
        std::vector<Work> work; i=0;
        for(const auto& [id,list]:jobs) {
            U m=U(list.size()); auto xoff=gpu.reserve(m*H);
            for(U j=0;j<m;++j) memcpy(gpu.at(xoff)+j*H,x.data()+list[j].first*H,H*sizeof(float));
            U slot=draft?U(id):U(i); ++i;
            Work a{xoff,gpu.reserve(m*512),gpu.reserve(m*512),gpu.reserve(m*H),m,slot};
            work.push_back(a);
            if(draft) {
                auto gate=mtp->project("ffn_gate_exps.weight",a.slot), up=mtp->project("ffn_up_exps.weight",a.slot);
                gpu.linear(gate.buf,gate.mat,a.x,a.g,m); gpu.linear(up.buf,up.mat,a.x,a.u,m);
            } else {
                gpu.linear(staging,cachedExpertMat(a.slot,0),a.x,a.g,m);
                gpu.linear(staging,cachedExpertMat(a.slot,1),a.x,a.u,m);
            }
        }
        auto sg=projection(p+"shared_expert.gate_proj"),su=projection(p+"shared_expert.up_proj"),
             sd=projection(p+"shared_expert.down_proj"), ss=projection(p+"shared_expert_gate");
        auto g=gpu.reserve(n*512),u=gpu.reserve(n*512),y=gpu.reserve(n*H),share=gpu.reserve(n);
        gpu.linear(sg.buf,sg.mat,input,g,n); gpu.linear(su.buf,su.mat,input,u,n);
        gpu.linear(ss.buf,ss.mat,input,share,n); gpu.barrier();
        for(const auto& a:work) gpu.swiglu(a.g,a.u,a.rows*512);
        gpu.swiglu(g,u,n*512); gpu.barrier();
        for(const auto& a:work) {
            if(draft) { auto d=mtp->project("ffn_down_exps.weight",a.slot); gpu.linear(d.buf,d.mat,a.g,a.y,a.rows); }
            else gpu.linear(staging,cachedExpertMat(a.slot,2),a.g,a.y,a.rows);
        }
        gpu.linear(sd.buf,sd.mat,g,y,n); gpu.finish();
        const float* probs=gpu.at(probabilities);
        if(!tr.root.empty()) tr.write("router_weights",std::span<const float>(probs,n*K));
        std::array<std::array<const float*,K>,BS> routed{};
        V out(n*H); i=0;
        for(const auto& [id,list]:jobs) {
            const float* data=gpu.at(work[i++].y);
            for (U j=0;j<list.size();++j) {
                auto [t,k]=list[j]; routed[t][k]=data+j*H;
            }
        }
        {
            #pragma clang fp contract(off)
            for(U t=0;t<n;++t) for(U k=0;k<K;++k) for(U j=0;j<H;++j)
                out[t*H+j]+=probs[t*K+k]*routed[t][k][j];
        }
        const float* s=gpu.at(share),*shared=gpu.at(y);
        if (tr.detail()) {
            tr.write("moe_routed",out);
            tr.write("moe_shared",std::span<const float>(shared,n*H));
            tr.write("moe_share_logits",std::span<const float>(s,n));
            V stack(n*K*H);
            for(U t=0;t<n;++t) for(U k=0;k<K;++k)
                memcpy(stack.data()+(t*K+k)*H,routed[t][k],H*sizeof(float));
            tr.write("moe_experts",stack);
        }
        for(U t=0;t<n;++t) for(U j=0;j<H;++j) { U a=t*H+j; out[a]=bf(bf(out[a])+bf(sigb(s[t])*shared[a])); }
        return out;
    }
#include "qwen4_decode.inc"
#include "qwen4_prefill.inc"

    template<class Transfer>
    void prefixState(U n,Transfer transfer) {
        auto buffer=[&](id<MTLBuffer> b,size_t bytes) { if(bytes) transfer(b.contents,bytes); };
        auto attention=[&](AttentionState& a,U rows) {
            if(!q4KV || rows<=QsaBudget) { buffer(a.k,size_t(rows)*512*4); buffer(a.v,size_t(rows)*512*4); }
            else for(U first=0;first<rows;first+=KvPageRows)
                buffer(a.pages[first/KvPageRows],size_t(std::min(rows-first,KvPageRows))*KvRowBytes);
            if(rows%4) transfer(floats(a.raw).data()+((rows/4*4)%IndexRingRows)*128,size_t(rows%4)*128*4);
            buffer(a.blocks,size_t(rows/4)*128*4);
        };
        transfer(trunkHidden.data()+trunkHidden.size()-R,R*4);
        buffer(pleHistory,pleHistory.length);
        for(U l=0;l<L;++l) {
            if(l%4==3) attention(attentionState[l],n);
            else { buffer(deltaState[l],deltaState[l].length); buffer(convHist[l],convHist[l].length); }
        }
        if(mtp) attention(draftAttention,n-1);
    }

    size_t snapshotSize(U n) const {
        auto attention=[&](U rows) { return size_t(rows)*(!q4KV || rows<=QsaBudget?2*512*4:KvRowBytes)+(rows/4+rows%4)*128*sizeof(float); };
        return sizeof(PrefixHeader)+size_t(n)*sizeof(int32_t)+sizeof(Digest)+R*4+pleHistory.length+
               (L-L/4)*(deltaState[0].length+convHist[0].length)+(L/4)*attention(n)+(mtp?attention(n-1):0);
    }
 public:
    uint64_t expertBytes=0, expertHits=0; double ioSeconds=0, lastHeadDeviceSeconds=0, lastIOOverlap=0, lastSyncExclusive=0;
    std::array<uint64_t,L> layerRequests{},layerMisses{};
    double lastPread=0;
    double gpuSeconds() const { return gpu.seconds; }
    void setProfile(bool on) { gpu.profile=on; }
    void profileDecode() { gpu.profile=true; }
    GpuTiming gpuTiming() const { return gpu.timing; }
    void printPrefillStream() const {
        std::cerr<<" streamed_experts="<<prefillStream.experts<<" read_extents="<<prefillStream.extents
                 <<" max_layer_experts="<<prefillStream.maxLayer<<" stream_read_s="<<prefillStream.readSeconds
                 <<" pread_calls="<<prefillStream.syscalls.calls<<" max_pread_request_bytes="<<prefillStream.syscalls.maxRequest
                 <<" max_pread_return_bytes="<<prefillStream.syscalls.maxReturned
                 <<" prefetched_layers="<<prefillStream.aheadLayers<<" prefetch_gpu_overlap_s="<<prefillStream.aheadOverlap
                 <<" prefetch_gate_wait_s="<<prefillStream.aheadGateWait
                 <<" seed_entries="<<seedEntries<<" seed_copy_bytes="<<uint64_t(seedEntries-seedDirectEntries)*w.expertStride
                 <<" seed_direct_entries="<<seedDirectEntries<<" seed_s="<<seedSeconds;
    }
    void setPrefillReadPolicy(PrefillReadPolicy policy) { prefillReadPolicy=policy; }
    void setPromptHalf(bool dense,bool experts) { gpu.promptHalfDense=dense; gpu.promptHalfExperts=experts; }
    void setQ4KV(bool on) { q4KV=on; }
    size_t kvPages() const {
        size_t n=0;
        for(const auto& a:attentionState) n+=a.pages.size();
        return n;
    }
    std::pair<uint64_t,uint64_t> promptHalfCalls() const { return {gpu.halfDenseCalls,gpu.halfExpertCalls}; }
    void finishPrefill() { prefillBanks={}; }
    void resetRequest() {
        check(!verifyWidth && !prefixWarm.valid(),"cannot reset active verification or prewarm");
        finishPrefill();
        attentionState={}; draftAttention={}; draftRows=0; trunkHidden.clear();
        pos=0; prev=older=EOS;
        memset(pleHistory.contents,0,pleHistory.length);
        for(U l=0;l<L;++l) if(deltaState[l]) {
            memset(deltaState[l].contents,0,deltaState[l].length);
            memset(convHist[l].contents,0,convHist[l].length);
        }
    }
    void enableExpertCache(U mb,bool globalPolicy=false) { if(mb) cache=std::make_unique<ExpertCache>(gpu,w.experts,mb,globalPolicy,w.expertStride); }
    size_t expertStride() const { return w.expertStride; }
    void preloadExperts() {
        check(cache && w.compactBits,"preload requires the compact expert pack and a cache");
        auto start=Clock::now(); cache->preloadAll();
        std::cerr<<"expert_preload bytes="<<cache->bytes<<" elapsed_s="<<elapsed(start)<<'\n';
    }
    void setSeedPerLayer(U n) { seedPerLayer=n; }
    void setDirectSeed(bool on) { directSeed=on; }
    void setMultiExpertVerify(bool on) { gpu.multiExpertVerify=on; }
    void setExpertIO(U n,bool split) { if(cache) cache->setIO(n,split); }
    uint64_t cacheBytes() const { return cache?cache->bytes:0; }
    std::pair<U,uint64_t> expertCacheState() const { return cache?cache->state():std::pair<U,uint64_t>{}; }
    U prefillSeedEntries() const { return seedEntries; }
    void startPrefixWarm(U limit) {
        if(limit && cache && std::any_of(restoredHints.begin(),restoredHints.end(),[](const auto& layer) { return !layer.empty(); }))
            prefixWarm=cache->warm(std::move(restoredHints),limit);
    }
    void finishPrefixWarm() {
        if(!prefixWarm.valid()) return;
        double start=metalClock();
        auto result=prefixWarm.get();
        cache->publishWarm(result);
        std::cerr<<"prefix_expert_warm entries="<<cache->state().first<<" pread_bytes="<<result.reads.total
                 <<" pread_calls="<<result.reads.calls<<" elapsed_s="<<result.seconds<<" gate_wait_s="<<metalClock()-start<<'\n';
        if(!result.error.empty()) std::cerr<<"prefix_expert_warm: "<<result.error<<'\n';
    }
    U loadPrefix(const fs::path& path,const Digest& identity,std::span<const int32_t> ids,U limit) {
        restoredHints={};
        // The serialized payload shrinks at the dense-to-packed transition.
        size_t maxBytes=std::max(snapshotSize(limit),snapshotSize(std::min(limit,QsaBudget)))+MaxHintBytes;
        struct stat st{};
        if(lstat(path.c_str(),&st)!=0 || !S_ISREG(st.st_mode) || st.st_size<off_t(sizeof(PrefixHeader)) ||
           size_t(st.st_size)>maxBytes) return 0;
        auto data=[NSData dataWithContentsOfFile:ns(path.string()) options:NSDataReadingMappedAlways error:nullptr];
        if(!data || data.length<sizeof(PrefixHeader) || data.length>maxBytes) return 0;
        const char* at=static_cast<const char*>(data.bytes);
        PrefixHeader header; memcpy(&header,at,sizeof(header));
        U n=header.tokens;
        bool withHints=header.magic==prefixHintsMagic;
        if((!withHints && header.magic!=prefixMagic) || header.identity!=identity || header.draft!=bool(mtp) ||
           !n || n%BS || n>limit || n>ids.size()) return 0;
        size_t base=snapshotSize(n);
        if(data.length<base || data.length>base+(withHints?MaxHintBytes:0)) return 0;
        if(memcmp(at+sizeof(header),ids.data(),n*sizeof(int32_t))) return 0;
        Digest digest;
        size_t body=data.length-digest.size();
        CC_SHA256(at,CC_LONG(body),digest.data());
        if(memcmp(digest.data(),at+body,digest.size())) { std::cerr<<"prefix_cache: checksum mismatch\n"; return 0; }
        if(withHints && !readPrefixHints({at+base-sizeof(Digest),data.length-base},restoredHints))
            std::cerr<<"prefix_cache: invalid expert hints; restoring model state only\n";
        for(U l=3;l<L;l+=4) growAttention(attentionState[l],0,n,true);
        if(mtp) { draftRows=n-1; growAttention(draftAttention,0,draftRows,true); }
        trunkHidden.resize(R);
        at+=sizeof(header)+n*sizeof(int32_t);
        prefixState(n,[&](void* dst,size_t bytes) { memcpy(dst,at,bytes); at+=bytes; });
        pos=n; prev=U(ids[n-1]); older=U(ids[n-2]);
        return n;
    }
    void savePrefix(const fs::path& path,const Digest& identity,std::span<const int32_t> ids) {
        check(pos==ids.size() && pos && pos%BS==0 && trunkHidden.size()>=R && (!mtp || draftRows==pos-1),"snapshot state is not a committed prompt prefix");
        PrefixWriter writer(path);
        bool hints=std::any_of(prefixHints.begin(),prefixHints.end(),[](const auto& layer) { return !layer.empty(); });
        PrefixHeader header{hints?prefixHintsMagic:prefixMagic,U(pos),U(bool(mtp)),identity};
        writer.put(&header,sizeof(header)); writer.put(ids.data(),ids.size_bytes());
        prefixState(U(pos),[&](const void* src,size_t bytes) { writer.put(src,bytes); });
        if(hints) for(const auto& layer:prefixHints) {
            uint16_t count=uint16_t(layer.size());
            writer.put(&count,sizeof(count));
            if(count) writer.put(layer.data(),layer.size()*sizeof(uint16_t));
        }
        writer.commit(path);
    }
    V prefixLogits() {
        V h(trunkHidden.end()-R,trunkHidden.end());
        return lin("lm_head",mixer("model.hyper_connection_mixer",h,1,false).first,1);
    }
    Runner(const fs::path& pack,const fs::path& kernels,size_t ctx):gpu(kernels),w(pack,gpu),staging(gpu.buffer(BS*K*w.expertStride)),context(ctx) {
        auto zero=[&](size_t n) { auto b=gpu.buffer(n*sizeof(float)); memset(b.contents,0,b.length); return b; };
        pleHistory=zero(9*R);
        for(U l=0;l<L;++l) {
            if(l%4!=3) { deltaState[l]=zero(32*128*128); convHist[l]=zero(3*8192); }
        }
        expertMat={w.expert("gate_proj",0,H,512,4),w.expert("up_proj",0,H,512,4),w.expert("down_proj",0,512,H,5)};
    }
    void replayAttention(const fs::path& fixture,const fs::path& trace) {
        auto m=json(fixture/"manifest.json");
        check([m[@"format"] isEqual:@"qwen4-qsa-v1"],"wrong QSA fixture format");
        U total=[m[@"tokens"] unsignedIntValue];
        NSArray<NSNumber*>* points=m[@"checkpoints"];
        check(total>2051 && total<=context && points.count,"invalid QSA fixture length");
        for(U layer=3;layer<L;layer+=4) {
            attentionState[layer]={};
            pos=0;
            size_t point=0;
            char name[16]; snprintf(name,sizeof(name),"layer_%02u",layer);
            File data(fixture/(std::string(name)+".input.bin"),size_t(total)*H*sizeof(float));
            std::string prefix="model.layers."+std::to_string(layer)+".self_attn.";
            while(pos<total) {
                @autoreleasepool {
                    size_t next=point<points.count? [points[point] unsignedLongLongValue]:total;
                    check(pos<=next && next<=total,"invalid QSA checkpoint position");
                    bool compare=pos==next;
                    U count=compare?1:U(std::min(size_t(BS),next-pos));
                    V x(count*H); data.read(pos*H*sizeof(float),x.data(),x.size()*sizeof(float));
                    Trace tr=compare?Trace{trace,"pos_"+std::to_string(pos),layer}:Trace{};
                    V out=qsa(layer,prefix,x,count,tr,!compare);
                    if(compare) { tr.write("qsa_out",out); ++point; }
                    pos+=count;
                }
            }
            check(point==points.count,"QSA fixture checkpoint outside input");
            std::cout<<name<<" replayed "<<total<<" tokens ("<<point<<" checks)\n"<<std::flush;
        }
    }
    void testAttentionCapacity() {
        auto clear=[](AttentionState& a) {
            for(id<MTLBuffer> b:{a.k,a.v,a.raw,a.blocks}) if(b) memset(b.contents,0,b.length);
            for(auto b:a.pages) memset(b.contents,0,b.length);
        };
        auto& s=attentionState[3];
        growAttention(s,0,64); clear(s);
        floats(s.k)[63*512]=1.f;
        growAttention(s,64,1);
        check(s.k.length>=65*512*sizeof(float) && floats(s.k)[63*512]==1.f,"KV growth lost a committed row");
        for(U l=3;l<L;l+=4) {
            growAttention(attentionState[l],l==3?64:0,l==3?1984:2048);
            clear(attentionState[l]);
        }
        auto run=[&](U first,bool winner) {
            constexpr U n=4;
            U length=first+n;
            growAttention(s,first,n);
            gpu.begin();
            size_t k=gpu.put(V(n*512)), v=gpu.put(V(n*512)), ix=gpu.put(V(n*640)),
                   q=gpu.put(V(n*8192)), y=gpu.reserve(n*4096), gain=gpu.put(V(128,1.f));
            if(winner) {
                float* i=gpu.at(ix)+(n-1)*640;
                i[127]=i[639]=1.f; // Outside the rotary dimensions.
                std::fill_n(gpu.at(v)+(n-1)*512,512,4096.f);
            }
            appendAttention(s,k,v,ix,first,n,gain);
            auto selected=attention(s,q,ix,y,first,n,gain);
            gpu.finish();
            auto out=gpu.get(y,n*4096);
            for(U t=0;t<n;++t) {
                float expected=winner && t+1==n?1.f:0.f;
                check(std::all_of(out.begin()+t*4096,out.begin()+(t+1)*4096,[&](float x){return x==expected;}),
                      "QSA batch saw a future or rejected row");
            }
            check(selected!=0,"QSA did not prune");
            const auto* keys=reinterpret_cast<const U*>(gpu.at(selected));
            for(U j=0;j<QsaBudget;++j) {
                U expected=winner && length%4==0 && j>=QsaBudget-4?length-4+j%4:j;
                check(keys[j]==expected,"QSA key order or tie break mismatch");
            }
            for(U j=0;j<length%4;++j)
                check(keys[QsaBudget+j]==length/4*4+j,"QSA incomplete tail missing");
        };
        run(2048,true);
        // Accept one row, then replace the rejected block and add a tail.
        run(2049,false);
        growAttention(s,2053,4094-2053); clear(s);
        check(s.pages.size()==1,"KV page allocated too early");
        auto firstPage=s.pages[0];
        run(4094,true);
        check(s.pages.size()==2 && s.pages[0]==firstPage,"KV page address changed during append");
        for(U l=3;l<L;l+=4) {
            auto& a=attentionState[l]; U used=l==3?4098:2048;
            growAttention(a,used,MaxContext-used,true);
            a.k=a.v=nil;
            check(a.packed && a.pages.size()*KvPageRows==MaxContext,"KV did not reach 128K");
            clear(a);
        }
        run(MaxContext-4,true);
        std::cout<<"PASS Q4 KV: ten attention pools at 131072, page crossing, causal batch and rejected-tail overwrite\n";
    }
    V prefill(std::span<const int32_t> ids,Trace tr={},bool allLogits=false,bool needLogits=true,bool keepLast=false,
              bool seed=false,bool capture=false) {
        @autoreleasepool {
            U n=U(ids.size()); check(n>0 && n<=MaxPrefillWidth && pos+n<=context,"chunk or context limit exceeded");
            check(n<=BS || tr.root.empty(),"detailed prompt tracing uses 8-token tiles");
            V h;
            check(!seed || !prefixWarm.valid(),"cannot seed during prefix expert warm");
            if(n>BS) h=prefillGrouped(ids,seed,capture);
            else {
                h=w.embedding(ids); tr.layer=L+1; tr.write("expanded_embeddings",h);
                for(U l=0;l<L;++l) {
                    tr.layer=l; std::string p="model.layers."+std::to_string(l)+".";
                    if(l==1) ple(h,ids,tr);
                    auto [a,i]=mixer(p+"attn_hyper_connection",h,n,true,&tr);
                    if(tr.detail()){ tr.write("attn_in",a); tr.write("attn_inject",i); }
                    V d=l%4==3?qsa(l,p+"self_attn.",a,n,tr):gdn(l,p+"linear_attn.",a,n,tr);
                    inject(h,d,i,n);
                    auto [m,j]=mixer(p+"mlp_hyper_connection",h,n,true);
                    if(tr.detail()){ tr.write("attn_out",d); tr.write("attn_hidden",h); tr.write("mlp_in",m); tr.write("mlp_inject",j); }
                    auto f=moe(l,p+"mlp.",m,n,tr);
                    if(tr.detail()) tr.write("mlp_out",f);
                    inject(h,f,j,n);
                    tr.write("hidden",h);
                }
            }
            if(mtp) trunkHidden=h;
            else if(keepLast) trunkHidden.assign(h.end()-R,h.end());
            pos+=n;
            if(!needLogits) return {};
            if(!allLogits && n>1) { h.erase(h.begin(),h.end()-R); n=1; }
            const double beforeHead=gpu.timing.device;
            V mixed=mixer("model.hyper_connection_mixer",h,n,false).first;
            V logits=lin("lm_head",mixed,n); tr.layer=L; tr.write("mixed_hidden",mixed); tr.write("logits",logits);
            if(gpu.profile) lastHeadDeviceSeconds=gpu.timing.device-beforeHead;
            return logits;
        }
    }
    V decode(std::span<const int32_t> ids,Trace tr={}) {
        check(!verifyWidth && ids.size()==1,"decode requires one token and no pending verification");
        return decodeBatch(ids,tr);
    }
    V verifyTokens(std::span<const int32_t> ids,bool profile=false) {
        check(!verifyWidth && ids.size()>=2 && ids.size()<=VerifyWidth && pos+ids.size()<=context,
              "verification requires two to four tokens within context and no pending verification");
        verifyWidth=U(ids.size()); verifyPrevious=prev;
        U rows=verifyWidth-1;
        if(rows>checkpointRows) {
            savedPle=gpu.buffer(rows*pleHistory.length);
            for(U l=0;l<L;++l) if(l%4!=3) {
                savedHist[l]=gpu.buffer(rows*convHist[l].length);
                savedDelta[l]=gpu.buffer(rows*deltaState[l].length);
            }
            checkpointRows=rows;
        }
        gpu.verifyBatch=true;
        bool previousProfile=gpu.profile; gpu.profile=profile;
        auto logits=decodeBatch(ids,{});
        gpu.verifyBatch=false; gpu.profile=previousProfile;
        return logits;
    }
    void testVerifyProjection() {
        V x=V(4*H);
        for(U i=0;i<x.size();++i) x[i]=bf(float(int(i%127)-63)/64);
        gpu.profile=true;
        for(const auto& matrix: {std::string("lm_head"),std::string("model.layers.0.linear_attn.in_proj_qkv")}) {
            const U runs=8;
            double b1=0,b4=0;
            for(U i=0;i<=runs;++i) {
                auto before=gpu.timing.device;
                auto serial=lin(matrix,V(x.begin(),x.begin()+H),1);
                double s=gpu.timing.device-before;
                before=gpu.timing.device; gpu.verifyBatch=true;
                auto batch=lin(matrix,x,4); gpu.verifyBatch=false;
                double b=gpu.timing.device-before;
                check(batch.size()==serial.size()*4 && std::equal(serial.begin(),serial.end(),batch.begin()),"B=4 projection first column mismatch");
                if(i) { b1+=s; b4+=b; }
            }
            std::cout<<matrix<<" b1_gpu_ms="<<1000*b1/runs<<" b4_gpu_ms="<<1000*b4/runs<<" PASS\n";
        }
        gpu.profile=false;
    }
    void acceptVerify(std::span<const int32_t> ids,U k) {
        check(verifyWidth && ids.size()==verifyWidth && k>=1 && k<=verifyWidth,"invalid verifier commit");
        if(k<verifyWidth) {
            auto restore=[&](__strong id<MTLBuffer>& live,__strong id<MTLBuffer>& saved) {
                if(checkpointRows==1) std::swap(live,saved);
                else memcpy(live.contents,static_cast<const char*>(saved.contents)+(k-1)*live.length,live.length);
            };
            restore(pleHistory,savedPle);
            for(U l=0;l<L;++l) if(l%4!=3) {
                restore(convHist[l],savedHist[l]);
                restore(deltaState[l],savedDelta[l]);
            }
            // Attention reads only the committed prefix; the next append overwrites the tail.
            pos-=verifyWidth-k;
            prev=U(ids[k-1]); older=k==1?verifyPrevious:U(ids[k-2]);
        }
        verifyWidth=0;
    }
    void enableMtp(const fs::path& dir) {
        mtp=std::make_unique<MtpPack>(dir,gpu);
    }
    V captureTrunk() const { return trunkHidden; }
    bool canSpeculate(U width) const { return mtp && pos+width<=context; }
    void trimDraft(size_t count) {
        check(count<=draftRows,"invalid draft KV trim");
        draftRows=U(count);
    }
    U draftLength() const { return draftRows; }
    std::pair<V,V> draftStep(std::span<const float> prior,int32_t id,bool predict) {
        @autoreleasepool {
            check(mtp && prior.size()==R,"MTP requires the target HC residual");
            U position=draftRows+1; // MTP consumes x[i] with target h[i-1].
            check(position<context,"MTP draft context exceeded");
            V h(prior.begin(),prior.end()), e=w.embedding({&id,1});
            auto hn=mtp->gain("nextn.hnorm.weight",R),en=mtp->gain("nextn.enorm.weight",H);
            rms(h.data(),hn.data(),R); rms(e.data(),en.data(),H);
            V eh(R*2);
            for(U i=0;i<4;++i) {
                std::copy_n(e.data(),H,eh.data()+i*2*H);
                std::copy_n(h.data()+i*H,H,eh.data()+i*2*H+H);
            }
            h=lin("draft.eh_proj",eh,4);
            auto [x,scale]=mixer("draft.attn",h,1,true);
            growAttention(draftAttention,draftRows,1);
            gpu.begin(); auto input=gpu.put(x), ix=gpu.reserve(640);
            auto q=fastLinear(projection("draft.qsa.q_proj"),input,1), k=fastLinear(projection("draft.qsa.k_proj"),input,1),
                 v=fastLinear(projection("draft.qsa.v_proj"),input,1);
            auto ik=mtp->project("indexer.k_proj.weight");
            gpu.linear(ik.buf,ik.mat,input,ix+512*sizeof(float),1);
            const bool select=predict && position/4>QsaBudget/4;
            if(select) {
                auto iq=mtp->project("indexer.q_proj.weight");
                gpu.linear(iq.buf,iq.mat,input,ix,1);
            }
            gpu.barrier();
            gpu.encodeRotary(q,k,gpu.put(mtp->gain("attn_q_norm.weight",256)),gpu.put(mtp->gain("attn_k_norm.weight",256)),position,1);
            gpu.barrier();
            appendAttention(draftAttention,k,v,ix,draftRows,1,gpu.put(mtp->gain("indexer.k_norm.weight",128)),1);
            size_t y=0;
            if(predict) {
                y=gpu.reserve(4096);
                attention(draftAttention,q,ix,y,draftRows,1,select?gpu.put(mtp->gain("indexer.q_norm.weight",128)):0,1);
            }
            gpu.finish(); ++draftRows;
            if(!predict) return {};
            auto att=gpu.get(y,4096);
            inject(h,lin("draft.qsa.o_proj",att,1),scale,1);
            auto [m,j]=mixer("draft.ffn",h,1,true);
            Trace tr; inject(h,moe(0,"draft.mlp.",m,1,tr),j,1);
            auto head=mixer("draft.head",h,1,false).first;
            return {std::move(h),lin("lm_head",head,1)};
        }
    }
};

#include "qwen4_tokenizer.inc"

static std::vector<int32_t> readIDs(NSArray* a) {
    std::vector<int32_t> v; v.reserve(a.count); for(NSNumber* o in a) v.push_back(o.intValue); return v;
}

static std::vector<int32_t> checkedPromptIDs(id values) {
    check([values isKindOfClass:[NSArray class]],"--prompt-ids expects a JSON array of token IDs");
    std::vector<int32_t> ids;
    for(id item in (NSArray*)values) {
        check([item isKindOfClass:[NSNumber class]] && CFGetTypeID((__bridge CFTypeRef)item)!=CFBooleanGetTypeID(),"non-integer prompt token ID");
        double x=[item doubleValue];
        check(x>=0 && x<VOCAB && std::floor(x)==x,"prompt token ID outside vocabulary");
        ids.push_back(int32_t(x));
    }
    return ids;
}

static std::vector<int32_t> promptIDs(const fs::path& path) {
    NSData* data=[NSData dataWithContentsOfFile:ns(path.string())];
    check(data!=nil,"cannot read prompt token IDs: "+path.string());
    return checkedPromptIDs([NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr]);
}

static int32_t greedyID(std::span<const float> scores) {
    return int32_t(std::max_element(scores.begin(),scores.end())-scores.begin());
}

static bool stopsAt(int32_t id,bool ignoreEOS) { return !ignoreEOS && (id==EOS || id==248046); }

static void primeDraft(Runner& runner,std::span<const int32_t> ids,V& prior) {
    V hidden=runner.captureTrunk();
    for(size_t t=0;t<ids.size();++t) {
        if(!prior.empty()) runner.draftStep(prior,ids[t],false);
        prior.assign(hidden.begin()+t*R,hidden.begin()+(t+1)*R);
    }
}

struct SpecBatch {
    std::array<int32_t,VerifyWidth> ids{};
    U accepted=0;
    double draft=0, verify=0, commit=0, resync=0;
    GpuTiming timing;
    uint64_t bytes=0,hits=0;
};

static SpecBatch speculate(Runner& runner,V& logits,V& prior,U width,bool ignoreEOS,bool profile) {
    SpecBatch result;
    result.ids[0]=greedyID(logits);
    auto ids=std::span<int32_t>(result.ids).first(width);
    auto tm=Clock::now();
    V hidden=prior; size_t prefix=runner.draftLength();
    for(U j=0;j+1<width;++j) {
        auto [next,draft]=runner.draftStep(hidden,ids[j],true);
        ids[j+1]=greedyID(draft); hidden=std::move(next);
    }
    result.draft=elapsed(tm);
    runner.finishPrefixWarm();
    auto timing=runner.gpuTiming(); auto bytes=runner.expertBytes,hits=runner.expertHits;
    tm=Clock::now(); auto verified=runner.verifyTokens(ids,profile);
    double computed=elapsed(tm);
    U k=1;
    while(k<width && !stopsAt(ids[k],ignoreEOS) && greedyID(std::span<const float>(verified).subspan((k-1)*VOCAB,VOCAB))==ids[k]) ++k;
    runner.acceptVerify(ids,k);
    result.accepted=k; result.verify=elapsed(tm); result.commit=result.verify-computed;
    result.timing=runner.gpuTiming()-timing; result.bytes=runner.expertBytes-bytes; result.hits=runner.expertHits-hits;
    tm=Clock::now(); hidden=runner.captureTrunk();
    // Replace draft KV rows for accepted guesses with the committed target state.
    runner.trimDraft(prefix+1);
    for(U j=1;j<k;++j) runner.draftStep({hidden.data()+(j-1)*R,R},ids[j],false);
    prior.assign(hidden.begin()+(k-1)*R,hidden.begin()+k*R);
    logits.assign(verified.begin()+(k-1)*VOCAB,verified.begin()+k*VOCAB);
    result.resync=elapsed(tm);
    return result;
}

static void runRepl(Runner& runner,Tokenizer& bpe,U tokens,U context,U chunk,bool ignoreEOS,U width) {
    auto emit=[](NSDictionary* row) {
        NSData* data=[NSJSONSerialization dataWithJSONObject:row options:0 error:nullptr];
        check(data!=nil,"cannot encode REPL response");
        std::cout.write(static_cast<const char*>(data.bytes),data.length); std::cout<<'\n'<<std::flush;
    };
    for(std::string line;std::getline(std::cin,line);) @autoreleasepool {
        if(line.empty()) continue;
        std::vector<int32_t> ids;
        try {
            auto data=[NSData dataWithBytes:line.data() length:line.size()];
            id input=[NSJSONSerialization JSONObjectWithData:data options:NSJSONReadingFragmentsAllowed error:nullptr];
            if([input isKindOfClass:[NSString class]]) ids=bpe.chat(sstr(input));
            else ids=checkedPromptIDs(input);
            check(!ids.empty() && ids.size()+tokens<=context,"empty prompt or context limit exceeded");
        } catch(const std::exception& e) { emit(@{@"error":ns(e.what())}); continue; }
        runner.resetRequest();
        auto start=Clock::now(); V logits,prior; double prime=0;
        auto before=runner.expertCacheState().first;
        uint64_t prefillReads=runner.expertBytes;
        for(size_t i=0;i<ids.size();) {
            size_t n=std::min<size_t>(chunk,ids.size()-i);
            auto input=std::span<const int32_t>(ids).subspan(i,n);
            logits=runner.prefill(input,{},false,i+n==ids.size());
            if(width) { auto tm=Clock::now(); primeDraft(runner,input,prior); prime+=elapsed(tm); }
            i+=n;
        }
        runner.finishPrefill(); prefillReads=runner.expertBytes-prefillReads;
        auto ttft=elapsed(start); auto decodeStart=Clock::now();
        uint64_t bytes=runner.expertBytes,hits=runner.expertHits;
        NSMutableArray* generated=[NSMutableArray array]; std::string text;
        auto add=[&](int32_t id) { [generated addObject:@(id)]; text+=bpe.text(id); };
        U batches=0,guesses=0,accepted=0;
        while(generated.count<tokens) {
            int32_t next=greedyID(logits);
            if(stopsAt(next,ignoreEOS)) break;
            if(width && tokens-generated.count>=width && runner.canSpeculate(width)) {
                auto result=speculate(runner,logits,prior,width,ignoreEOS,false);
                for(U j=0;j<result.accepted;++j) add(result.ids[j]);
                ++batches; guesses+=width-1; accepted+=result.accepted-1;
            } else {
                add(next);
                if(generated.count<tokens) logits=runner.decode({&next,1});
            }
        }
        U steps=generated.count?U(generated.count-1):0;
        // Token pieces may end with an incomplete UTF-8 character.
        auto string=[[NSString alloc] initWithBytes:text.data() length:text.size() encoding:NSUTF8StringEncoding];
        emit(@{@"text":string?:@"",@"ids":generated,@"cache_entries_before":@(before),
               @"cache_entries_after":@(runner.expertCacheState().first),@"prefill_read_bytes":@(prefillReads),
               @"decode_read_bytes":@(runner.expertBytes-bytes),@"decode_hits":@(runner.expertHits-hits),
               @"decode_steps":@(steps),@"decode_tok_s":@(steps/elapsed(decodeStart)),@"ttft_s":@(ttft),@"total_s":@(elapsed(start)),
               @"mtp_batches":@(batches),@"mtp_guesses":@(guesses),@"mtp_accepted":@(accepted),@"draft_prime_s":@(prime)});
    }
}

static constexpr size_t NoSeedChunk=size_t(-1);
static size_t seedChunk(size_t begin,size_t end,U width) {
    if(end-begin<=BS || width<=BS) return NoSeedChunk;
    size_t last=begin+(end-begin-1)/width*width;
    // Do not let a short suffix displace the last full group.
    if(last>begin && end-last<std::min(64u,width)) last-=width;
    return last;
}

int main(int argc,const char** argv) {
    @autoreleasepool { try {
        const fs::path affinePack="packed/qwen4-35b-a3b-mlx-4bit", qualityPack="packed/qwen4-35b-a3b-sym-q3";
        fs::path pack, kernels="build/qwen4.metallib",
                 tok="models/Qwen4-35B-A3B-MLX-4bit/tokenizer.json", golden, trace, qsaFixture, mtpDir, idsPath, prefixPath, forcedPath;
        std::string prompt; U tokens=32,ctx=0,cacheMB=5500,draftCount=3;
        U prefillChunk=MaxPrefillWidth,ioWorkers=0;
        std::optional<bool> splitIO;
        bool seedDirect=false;
        U prefixLimit=0,warmPerLayer=0,prefillSeed=0;
        bool globalCache=false,persistHints=true,preloadExperts=false,multiExpertVerify=true,repl=false;
        PrefillReadPolicy prefillReadPolicy=PrefillReadPolicy::Auto;
        bool halfDense=true,halfExperts=true,q4KV=true,kvExplicit=false;
        bool ignoreEOS=false,dumpIDs=false,profile=false,prefillProfile=false,verifyFourTest=false,kvTest=false,dumpGenerated=false;
        for (int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if(arg=="--ignore-eos") { ignoreEOS=true; continue; }
            if(arg=="--dump-ids") { dumpIDs=true; continue; }
            if(arg=="--profile-decode") { profile=true; continue; }
            if(arg=="--profile-prefill") { prefillProfile=true; continue; }
            if(arg=="--prefill-seed" || arg=="--no-prefill-seed") { prefillSeed=arg=="--prefill-seed"?E:0; seedDirect=false; continue; }
            if(arg=="--no-prefix-expert-hints") { persistHints=false; continue; }
            if(arg=="--preload-experts") { preloadExperts=true; continue; }
            if(arg=="--serial-expert-verify") { multiExpertVerify=false; continue; }
            if(arg=="--repl") { repl=true; continue; }
            if(arg=="--split-expert-io" || arg=="--no-split-expert-io") { splitIO=arg=="--split-expert-io"; continue; }
            if(arg=="--prefill-seed-direct") { prefillSeed=E; seedDirect=true; continue; }
            if(arg=="--prefill-half-dense") { halfDense=true; continue; }
            if(arg=="--prefill-half-experts") { halfExperts=true; continue; }
            if(arg=="--no-prefill-half") { halfDense=halfExperts=false; continue; }
            if(arg=="--q4-kv" || arg=="--fp32-kv") { q4KV=arg=="--q4-kv"; kvExplicit=true; continue; }
            if(arg=="--prefill-read-ahead") { prefillReadPolicy=PrefillReadPolicy::ReadAhead; continue; }
            if(arg=="--no-prefill-read-ahead") { prefillReadPolicy=PrefillReadPolicy::Sparse; continue; }
            if(arg=="--dump-generated-ids") { dumpGenerated=true; continue; }
            if(arg=="--test-verify-four") { verifyFourTest=true; continue; }
            if(arg=="--test-kv") { kvTest=true; continue; }
            if(arg=="--help") {
                std::cout << "qwen4-runner (--prompt TEXT | --prompt-ids FILE) [--tokens N] [--context N] [--prefill-chunk N] [--no-prefill-half] [--fp32-kv] [--prefill-read-ahead | --no-prefill-read-ahead] [--profile-prefill] [--prefix-cache FILE] [--prefix-tokens N] [--ignore-eos] [--profile-decode] [--dump-generated-ids] [--expert-cache-mb N]\n"
                             "  Prompt defaults: 1024-token Prefill chunks, compensated FP16 GEMM, and 4-bit paged KV above 2048; context cap 131072 (32768 with --fp32-kv).\n"
                             "  Prompt pack: 3.25 bpw routed experts if installed, otherwise original affine. --pack DIR overrides it. Fixture modes default to original affine.\n"
                             "  --repl: stdin/stdout JSON lines (prompt string or token array); reuse weights and expert cache across independent prompts.\n"
                             "  Expert I/O: compact packs use 8 workers and split events for ordinary inference; affine and fixtures use 4 workers and one event.\n"
                             "    --expert-io-workers N (2..8), --split-expert-io, --no-split-expert-io override these defaults.\n"
                             "  --prefill-seed-direct: read selected experts into final cache slots; seed chunk uses sparse reads.\n"
                             "  Expert cache: [--prefill-seed | --prefill-seed-per-layer N | --no-prefill-seed] [--prefix-warm-per-layer N] [--no-prefix-expert-hints]\n"
                             "  Experimental: --expert-cache-policy layered|global. Benchmark: --forced-decode-ids FILE; --preload-experts (full compact layered cache).\n"
                             "qwen4-runner --golden DIR --trace DIR\n"
                             "qwen4-runner --qsa-fixture DIR --trace DIR [--q4-kv]\n"
                             "qwen4-runner --prompt TEXT --mtp DIR [--mtp-draft 1|2|3] [--tokens N] [--expert-cache-mb N]\n"; return 0;
            }
            check(i+1<argc,"missing value for "+arg); std::string v=argv[++i];
            if(arg=="--pack") pack=v; else if(arg=="--kernels") kernels=v; else if(arg=="--tokenizer") tok=v;
            else if(arg=="--golden") golden=v; else if(arg=="--trace") trace=v; else if(arg=="--prompt") prompt=v;
            else if(arg=="--qsa-fixture") qsaFixture=v;
            else if(arg=="--prompt-ids") idsPath=v;
            else if(arg=="--expert-io-workers") { auto n=std::stoul(v); check(n>=2 && n<=8,"--expert-io-workers must be 2..8"); ioWorkers=U(n); }
            else if(arg=="--forced-decode-ids") forcedPath=v;
            else if(arg=="--prefix-cache") prefixPath=v;
            else if(arg=="--prefill-seed-per-layer") { auto n=std::stoul(v); check(n<=E,"--prefill-seed-per-layer must be 0..256"); prefillSeed=U(n); }
            else if(arg=="--prefix-warm-per-layer") { auto n=std::stoul(v); check(n<=E,"--prefix-warm-per-layer must be 0..256"); warmPerLayer=U(n); }
            else if(arg=="--expert-cache-policy") { check(v=="layered" || v=="global","--expert-cache-policy must be layered or global"); globalCache=v=="global"; }
            else if(arg=="--prefill-chunk") { auto n=std::stoul(v); check(n>=BS && n<=MaxPrefillWidth && n%BS==0,"--prefill-chunk must be a multiple of 8 in 8..1024"); prefillChunk=U(n); }
            else if(arg=="--prefix-tokens") { auto n=std::stoul(v); check(n>=BS && n<=MaxContext,"--prefix-tokens must be 8..131072"); prefixLimit=U(n); }
            else if(arg=="--mtp") mtpDir=v;
            else if(arg=="--mtp-draft") {
                check(v=="1" || v=="2" || v=="3","--mtp-draft must be 1..3"); draftCount=U(v[0]-'0');
            }
            else if(arg=="--expert-cache-mb") {
                auto mb=std::stoul(v); check(mb<=9500 && (!mb || mb>=609),"--expert-cache-mb must be 0 or 609..9500"); cacheMB=U(mb);
            }
            else if(arg=="--tokens") tokens=U(std::stoul(v));
            else if(arg=="--context") { auto cap=std::stoul(v); check(cap>0 && cap<=MaxContext,"--context must be 1..131072"); ctx=U(cap); }
            else check(false,"unknown option "+arg);
        }
        if(pack.empty())
            pack=(golden.empty() && qsaFixture.empty() && !kvTest && fs::is_regular_file(qualityPack/"layout.json"))?qualityPack:affinePack;
        auto configureExpertIO=[&](Runner& runner,bool compactDefaults) {
            bool useSplit=compactDefaults && runner.expertStride()!=STRIDE && cacheMB<=6500 && !globalCache;
            runner.setExpertIO(ioWorkers?ioWorkers:useSplit?8:4,splitIO.value_or(useSplit));
        };
        if(!kvExplicit && (!golden.empty() || !qsaFixture.empty())) q4KV=false;
        if(!ctx) ctx=(q4KV || kvTest)?MaxContext:ExactContext;
        if(cacheMB>6500) {
            int wired=0; size_t length=sizeof(wired);
            check(sysctlbyname("iogpu.wired_limit_mb",&wired,&length,nullptr,0)==0 && wired>=14336,
                  "expert caches above 6500 MB require iogpu.wired_limit_mb >= 14336 (admin opt-in)");
            check(mtpDir.empty() && !prefillSeed && !warmPerLayer && ctx<=4096 && !kvTest && !verifyFourTest && golden.empty() && qsaFixture.empty(),
                  "large expert cache trial requires --context 4096 or lower, without MTP, seeding or prewarm");
        }
        check(q4KV || kvTest || ctx<=ExactContext,"--fp32-kv limits --context to 32768");
        bool input=!prompt.empty() || !idsPath.empty();
        check(!repl || (!input && prefixPath.empty() && golden.empty() && qsaFixture.empty() &&
                        forcedPath.empty() && !kvTest && !verifyFourTest && !preloadExperts && !prefillSeed && !dumpIDs && !dumpGenerated &&
                        !profile && !prefillProfile && trace.empty() && tokens>0 && cacheMB<=6500),
              "--repl supports independent greedy requests without snapshots, profiling or large caches");
        check(prompt.empty() || idsPath.empty(),"use --prompt or --prompt-ids, not both");
        check((mtpDir.empty() && prefixPath.empty()) || ((input || repl) && golden.empty() && qsaFixture.empty() && !verifyFourTest && !kvTest),
              "--mtp and --prefix-cache require prompt mode; REPL only supports --mtp");
        check(!(prefixLimit || warmPerLayer) || !prefixPath.empty(),"prefix options require --prefix-cache");
        check(!globalCache || (!prefillSeed && !warmPerLayer && cacheMB),"global cache is experimental and excludes seeding and prewarming");
        check(!preloadExperts || (input && !globalCache && cacheMB && !prefillSeed && !warmPerLayer && mtpDir.empty() && !kvTest && !verifyFourTest && golden.empty() && qsaFixture.empty()),
              "--preload-experts is for ordinary prompt decode with an otherwise empty layered cache");
        check(forcedPath.empty() || (input && mtpDir.empty() && golden.empty() && qsaFixture.empty() && !kvTest && !verifyFourTest),
              "--forced-decode-ids is for ordinary prompt decode only");
        if(kvTest) {
            check(ctx==MaxContext && !input && golden.empty() && qsaFixture.empty(),"--test-kv requires default context and no input");
            Runner runner(pack,kernels,ctx); runner.enableExpertCache(cacheMB); runner.setQ4KV(true); runner.testAttentionCapacity();
            return 0;
        }
        if(verifyFourTest) {
            check(!golden.empty() && trace.empty(),"--test-verify-four requires --golden without --trace");
            auto m=json(golden/"manifest.json");
            auto promptIDs=readIDs(m[@"prefill_ids"]), candidates=readIDs(m[@"forced_decode_ids"]);
            check(candidates.size()==4,"verifier fixture must have four decode IDs");
            const U width=draftCount+1;
            candidates.resize(width);
            if(width==4) { Runner micro(pack,kernels,ctx); micro.testVerifyProjection(); }
            for(U k=1;k<=width;++k) @autoreleasepool {
                V expected, continuation;
                int32_t next=30319; // Different continuation from every rejected fixture token.
                double serialWall=0;
                {
                    Runner serial(pack,kernels,ctx);
                    serial.enableExpertCache(cacheMB,globalCache);
                    serial.prefill(promptIDs,{},false,false);
                    auto begin=Clock::now();
                    for(auto& id:candidates) { auto y=serial.decode({&id,1}); expected.insert(expected.end(),y.begin(),y.end()); }
                    serialWall=elapsed(begin);
                }
                {
                    Runner serial(pack,kernels,ctx);
                    serial.enableExpertCache(cacheMB,globalCache);
                    serial.prefill(promptIDs,{},false,false);
                    for(U j=0;j<k;++j) serial.decode({&candidates[j],1});
                    continuation=serial.decode({&next,1});
                }
                Runner batch(pack,kernels,ctx);
                batch.enableExpertCache(cacheMB,globalCache);
                batch.setMultiExpertVerify(multiExpertVerify);
                configureExpertIO(batch,false);
                batch.prefill(promptIDs,{},false,false);
                auto begin=Clock::now(); auto got=batch.verifyTokens(candidates,true); batch.acceptVerify(candidates,k);
                double batchWall=elapsed(begin);
                check(got==expected,"verification logits differ from B=1");
                check(batch.decode({&next,1})==continuation,"state rollback continuation differs from B=1");
                std::cout<<"width="<<width<<" k="<<k<<" exact_logits="<<got.size()<<" exact_continuation="<<continuation.size()
                         <<" serial_ms="<<1000*serialWall<<" batch_ms="<<1000*batchWall
                         <<" batch_gpu_ms="<<1000*batch.gpuTiming().device<<" waits="<<batch.gpuTiming().waits<<" PASS\n"<<std::flush;
            }
            return 0;
        }
        if(!qsaFixture.empty()) {
            check(!dumpIDs && !input && golden.empty() && !trace.empty(),
                  "--qsa-fixture requires --trace and excludes other modes");
            check(fs::create_directories(trace),"trace destination must not exist");
            Runner runner(pack,kernels,ctx); runner.setQ4KV(q4KV); runner.replayAttention(qsaFixture,trace);
            return 0;
        }
        if(!golden.empty()) {
            check(!dumpIDs && !input && !trace.empty(),"--golden requires --trace and no prompt");
            check(fs::create_directories(trace),"trace destination must not exist");
            Runner runner(pack,kernels,ctx);
            runner.enableExpertCache(cacheMB,globalCache);
            auto m=json(golden/"manifest.json");
            auto prefill=readIDs(m[@"prefill_ids"]), decode=readIDs(m[@"forced_decode_ids"]);
            runner.prefill(prefill,{trace,"prefill"},true,true);
            for(size_t i=0;i<decode.size();++i) {
                char name[24]; snprintf(name,sizeof(name),"decode_%02zu",i);
                runner.decode(std::span<const int32_t>(&decode[i],1),{trace,name});
            }
            std::cerr<<"trace complete: "<<trace<<", expert_reads="<<runner.expertBytes<<" bytes expert_hits="<<runner.expertHits
                     <<" cache_bytes="<<runner.cacheBytes()<<'\n';
            return 0;
        }
        if(repl) {
            Tokenizer bpe(tok); Runner runner(pack,kernels,ctx);
            runner.enableExpertCache(cacheMB,globalCache);
            runner.setMultiExpertVerify(multiExpertVerify);
            configureExpertIO(runner,true);
            runner.setPrefillReadPolicy(prefillReadPolicy); runner.setPromptHalf(halfDense,halfExperts); runner.setQ4KV(q4KV);
            U width=(!mtpDir.empty() && tokens>draftCount)?1+draftCount:0;
            if(width) runner.enableMtp(mtpDir);
            runRepl(runner,bpe,tokens,ctx,prefillChunk,ignoreEOS,width);
            return 0;
        }
        check(input,"pass --prompt, --prompt-ids, --repl or --golden; see --help");
        auto cold=Clock::now(); Tokenizer bpe(tok);
        auto ids=idsPath.empty()?bpe.chat(prompt):promptIDs(idsPath);
        if(dumpIDs) { for(auto id:ids) std::cout<<id<<' '; std::cout<<'\n'; return 0; }
        check(!ids.empty() && tokens>0 && ids.size()+tokens<=ctx,"empty prompt or prompt + generation exceeds context");
        auto forced=forcedPath.empty()?std::vector<int32_t>{}:promptIDs(forcedPath);
        check(forcedPath.empty() || (tokens>1 && forced.size()==tokens-1),"--forced-decode-ids needs exactly --tokens minus one IDs");
        Runner runner(pack,kernels,ctx);
        runner.enableExpertCache(cacheMB,globalCache);
        runner.setSeedPerLayer(prefillSeed);
        runner.setDirectSeed(seedDirect);
        runner.setMultiExpertVerify(multiExpertVerify);
        configureExpertIO(runner,true);
        const U width=1+draftCount;
        bool mtpActive=!mtpDir.empty() && tokens>=width;
        U cut=prefixPath.empty()?0:U(std::min<size_t>(prefixLimit?prefixLimit:MaxContext,ids.size())/BS*BS);
        bool draftEnabled=!mtpDir.empty() && (mtpActive || cut);
        if(draftEnabled) runner.enableMtp(mtpDir);
        runner.setPrefillReadPolicy(prefillReadPolicy);
        runner.setPromptHalf(halfDense,halfExperts);
        runner.setQ4KV(q4KV);
        runner.setProfile(prefillProfile);
        auto cacheBefore=runner.expertCacheState();
        auto start=Clock::now(); V logits;
        V prior; double primeSeconds=0, prefixLoadSeconds=0, prefixSaveSeconds=0;
        Digest identity{}; U restored=0;
        if(cut) {
            identity=prefixIdentity(pack,kernels,draftEnabled?mtpDir:fs::path{});
            identity[0]^=unsigned(halfDense)|unsigned(halfExperts)<<1|unsigned(q4KV)<<2;
            @autoreleasepool { restored=runner.loadPrefix(prefixPath,identity,ids,cut); }
            prefixLoadSeconds=elapsed(start);
            if(restored && draftEnabled) prior=runner.captureTrunk();
        }
        bool savePrefix=cut>restored;
        size_t atCut=savePrefix?seedChunk(restored,cut,prefillChunk):NoSeedChunk;
        size_t suffix=std::max(cut,restored), total=ids.size();
        size_t atEnd=seedChunk(suffix,total,prefillChunk), seedAt=NoSeedChunk;
        if(prefillSeed && cacheMB && tokens>1) {
            if(atCut!=NoSeedChunk && total-suffix<std::min(64u,prefillChunk)) seedAt=atCut;
            else seedAt=atEnd;
        }
        if(restored && tokens>1 && seedAt==NoSeedChunk) runner.startPrefixWarm(warmPerLayer);
        if(restored==total) logits=runner.prefixLogits();
        U chunks=0;
        for(size_t i=restored;i<ids.size();) {
            size_t end=i<cut?cut:ids.size();
            size_t n=std::min<size_t>(prefillChunk,end-i);
            bool save=savePrefix && i+n==cut;
            logits=runner.prefill(std::span<const int32_t>(ids.data()+i,n),{},false,i+n==ids.size(),save,
                                  i==seedAt,i==atCut && persistHints && !globalCache);
            if(draftEnabled) {
                auto tm=Clock::now(); primeDraft(runner,{ids.data()+i,n},prior);
                primeSeconds+=elapsed(tm);
            }
            if(save) {
                auto before=Clock::now();
                try { runner.savePrefix(prefixPath,identity,{ids.data(),cut}); }
                catch(const std::exception& e) { std::cerr<<"prefix_cache: "<<e.what()<<'\n'; savePrefix=false; }
                prefixSaveSeconds=elapsed(before);
            }
            i+=n; ++chunks;
        }
        runner.finishPrefill();
        auto [cacheEntries,cacheEpoch]=runner.expertCacheState();
        check(cacheEntries==cacheBefore.first+runner.prefillSeedEntries() && cacheEpoch==cacheBefore.second,
              "prefill changed cache beyond empty-slot seeding");
        if(preloadExperts) runner.preloadExperts();
        double ttft=elapsed(start),coldTTFT=elapsed(cold);
        if(prefillProfile) {
            auto timing=runner.gpuTiming();
            auto [halfDenseCalls,halfExpertCalls]=runner.promptHalfCalls();
            std::cerr<<"prefill_profile tokens="<<ids.size()-restored<<" chunks="<<chunks<<" chunk_limit="<<prefillChunk
                     <<" half_dense_calls="<<halfDenseCalls<<" half_expert_calls="<<halfExpertCalls<<" q4_kv="<<q4KV<<" kv_pages="<<runner.kvPages()
                     <<" expert_pread_bytes="<<runner.expertBytes<<" expert_read_s="<<runner.ioSeconds
                     <<" gpu_s="<<timing.device<<" wait_s="<<timing.wait<<" wait_calls="<<timing.waits
                     <<" decode_cache_entries_before="<<cacheBefore.first<<" decode_cache_entries_after="<<cacheEntries
                     <<" decode_cache_touches="<<cacheEpoch-cacheBefore.second;
            runner.printPrefillStream(); std::cerr<<'\n';
        }
        runner.setProfile(false);
        if(!prefixPath.empty()) std::cerr<<"prefix_cache_hit_tokens="<<restored<<" prefix_cache_saved_tokens="<<(savePrefix?cut:0)
                                        <<" prefix_load_s="<<prefixLoadSeconds<<" prefix_save_s="<<prefixSaveSeconds<<'\n';
        std::vector<int32_t> generatedIDs;
        auto emit=[&](int32_t id) {
            if(dumpGenerated) generatedIDs.push_back(id);
            std::cout<<bpe.text(id);
        };
        auto reportIDs=[&] {
            if(!dumpGenerated) return;
            std::cerr<<"generated_ids:";
            for(int32_t id:generatedIDs) std::cerr<<' '<<id;
            std::cerr<<'\n';
        };
        if(mtpActive) {
            U produced=0,batches=0,accepted=0,guessed=0,singleSteps=0; std::array<U,4> hist{};
            double draftWall=0,verifyWall=0,resyncWall=0,preadWall=0,gpuWall=0;
            auto decodeStart=Clock::now();
            uint64_t saved=runner.expertBytes,verifyBytes=0,verifyHits=0;
            while(produced<tokens) {
                int32_t first=greedyID(logits);
                if(stopsAt(first,ignoreEOS)) break;
                if(tokens-produced<width || !runner.canSpeculate(width)) {
                    emit(first); std::cout<<std::flush; ++produced;
                    if(produced<tokens) { runner.finishPrefixWarm(); logits=runner.decode({&first,1}); ++singleSteps; }
                    continue;
                }
                emit(first); std::cout<<std::flush;
                auto result=speculate(runner,logits,prior,width,ignoreEOS,profile);
                U k=result.accepted;
                auto bytes=result.bytes,hits=result.hits;
                auto timing=result.timing;
                double checked=result.verify,drafted=result.draft;
                draftWall+=drafted; verifyWall+=checked; resyncWall+=result.resync;
                verifyBytes+=bytes; verifyHits+=hits; preadWall+=runner.lastPread; gpuWall+=timing.device;
                ++batches; accepted+=k-1; guessed+=draftCount; ++hist[k-1];
                for(U j=1;j<k;++j) emit(result.ids[j]);
                std::cout<<std::flush; produced+=k;
                if(profile) std::cerr<<"mtp_batch="<<batches<<" pos="<<ids.size()+produced-k<<" k="<<k<<" width="<<width<<" verify_ms="<<1000*checked
                    <<" draft_ms="<<1000*drafted<<" gpu_ms="<<1000*timing.device
                    <<" pread_ms="<<1000*runner.lastPread
                    <<" verify_other_ms="<<1000*(checked-timing.device-runner.lastPread+runner.lastIOOverlap)
                    <<" sync_bubble_ms="<<1000*runner.lastSyncExclusive
                    <<" io_gpu_overlap_ms="<<1000*runner.lastIOOverlap
                    <<" wait_calls="<<timing.waits
                     <<" accept_commit_ms="<<1000*result.commit<<" miss_experts="<<bytes/runner.expertStride()<<" pread_bytes="<<bytes
                     <<" cached_experts="<<hits<<" route_union="<<hits+bytes/runner.expertStride()<<'\n';
            }
            double sec=elapsed(decodeStart);
            std::cout<<'\n';
            std::cerr<<"prompt_tokens="<<ids.size()<<" generated="<<produced<<" ttft_s="<<ttft<<" cold_ttft_s="<<coldTTFT
                     <<" decode_tok_s="<<(produced>1?(produced-1)/sec:0)<<" mtp_batches="<<batches
                     <<" mtp_accepted="<<accepted<<" mtp_guesses="<<guessed<<" mtp_k1="<<hist[0]<<" mtp_k2="<<hist[1]
                     <<" mtp_k3="<<hist[2]<<" mtp_k4="<<hist[3]<<" draft_s="<<draftWall<<" draft_prime_s="<<primeSeconds
                     <<" mtp_single_steps="<<singleSteps
                     <<" verify_s="<<verifyWall<<" draft_resync_s="<<resyncWall<<" expert_pread_bytes="<<runner.expertBytes-saved
                     <<" mtp_width="<<width
                     <<" verify_pread_bytes="<<verifyBytes<<" verify_cache_hits="<<verifyHits
                     <<" verify_pread_s="<<preadWall<<" verify_gpu_s="<<gpuWall
                   <<" expert_cache_bytes="<<runner.cacheBytes()<<" expert_stride_bytes="<<runner.expertStride()
                   <<" expert_cache_entries="<<runner.expertCacheState().first<<'\n';
            reportIDs();
            return 0;
        }
        struct DecodeSample {
            double wall, expert, head, ioOverlap, syncExclusive;
            GpuTiming gpu;
            uint64_t bytes,hits;
        };
        std::vector<DecodeSample> samples;
        std::vector<int32_t> greedy;
        std::vector<Digest> logitHashes;
        auto recordForced=[&](int32_t argmax) {
            if(forced.empty()) return;
            greedy.push_back(argmax);
            logitHashes.emplace_back();
            CC_SHA256(logits.data(),CC_LONG(logits.size()*sizeof(float)),logitHashes.back().data());
        };
        if(profile) { samples.reserve(tokens-1); runner.profileDecode(); }
        uint64_t saved=runner.expertBytes, hitsBefore=runner.expertHits; auto decode=Clock::now(); U produced=0,steps=0;
        for(U i=0;i<tokens;++i) {
            int32_t id=int32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
            recordForced(id);
            if(!forced.empty() && i<forced.size()) id=forced[i];
            if(forced.empty() && !ignoreEOS && (id==EOS || id==248046)) break;
            emit(id); std::cout<<std::flush; ++produced;
            if(i+1<tokens) {
                if(i==0) runner.finishPrefixWarm();
                if(profile) {
                    auto timing=runner.gpuTiming(); double expert=runner.ioSeconds;
                    uint64_t bytes=runner.expertBytes,hits=runner.expertHits;
                    auto started=Clock::now(); logits=runner.decode(std::span<const int32_t>(&id,1));
                    double wall=elapsed(started);
                    samples.push_back({wall, runner.ioSeconds-expert, runner.lastHeadDeviceSeconds,
                                       runner.lastIOOverlap,runner.lastSyncExclusive,
                                        runner.gpuTiming()-timing,
                                       runner.expertBytes-bytes,runner.expertHits-hits});
                } else logits=runner.decode(std::span<const int32_t>(&id,1));
                ++steps;
            }
        }
        auto took=elapsed(decode);
        std::cout<<'\n';
        std::cerr<<"prompt_tokens="<<ids.size()<<" generated="<<produced<<" ttft_s="<<ttft<<" cold_ttft_s="<<coldTTFT
                 <<" decode_tok_s="<<(steps/took)<<" expert_bytes_per_decode="<<(steps?(runner.expertBytes-saved)/steps:0)
                  <<" expert_io_s="<<runner.ioSeconds<<" metal_wait_s="<<runner.gpuSeconds()
                  <<" expert_hits_decode="<<runner.expertHits-hitsBefore
                  <<" expert_hit_pct_decode="<<(steps?100.*(runner.expertHits-hitsBefore)/(size_t(steps)*L*K):0)
                   <<" expert_cache_bytes="<<runner.cacheBytes()<<" expert_stride_bytes="<<runner.expertStride()
                   <<" expert_cache_entries="<<runner.expertCacheState().first<<'\n';
        reportIDs();
        if(!forced.empty()) {
            std::cerr<<"forced_greedy_ids:";
            for(auto id:greedy) std::cerr<<' '<<id;
            std::cerr<<"\nforced_logit_sha256:";
            for(const auto& hash:logitHashes) {
                std::cerr<<' ';
                for(auto byte:hash) { char hex[3]; snprintf(hex,sizeof(hex),"%02x",unsigned(byte)); std::cerr<<hex; }
            }
            std::cerr<<'\n';
        }
        for(size_t i=0;i<samples.size();++i) {
            const auto& s=samples[i];
            // The blocking wait overlaps device execution. Count it only once.
            double bubble=s.syncExclusive;
            double other=s.wall-(s.expert-s.ioOverlap)-s.gpu.device-bubble;
            std::cerr<<"decode_profile step="<<i+1<<" wall_ms="<<1000*s.wall<<" expert_pread_ms="<<1000*s.expert
                     <<" expert_gpu_overlap_ms="<<1000*s.ioOverlap<<" gpu_ms="<<1000*s.gpu.device;
            std::cerr<<" gpu_tail_with_last_moe_ms="<<1000*s.head;
            std::cerr<<" bubble_ms="<<1000*bubble<<" other_ms="<<1000*other
                     <<" wait_raw_ms="<<1000*s.gpu.wait<<" command_lifecycle_ms="<<1000*s.gpu.lifecycle
                      <<" command_buffers="<<s.gpu.buffers<<" wait_calls="<<s.gpu.waits
                      <<" expert_pread_bytes="<<s.bytes<<" expert_hits="<<s.hits
                      <<" expert_hit_pct="<<100.*s.hits/(L*K)<<'\n';
        }
        if(profile) for(U l=0;l<L;++l)
            std::cerr<<"decode_expert_layer layer="<<l<<" requests="<<runner.layerRequests[l]<<" misses="<<runner.layerMisses[l]<<'\n';
        return 0;
    } catch(const std::exception& e) { std::cerr<<"qwen4-runner: "<<e.what()<<'\n'; return 1; } }
}
