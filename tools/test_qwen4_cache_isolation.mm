// In-process replay: clear only sequence state, leaving the real decode LRU warm.
#define QWEN_CACHE_ISOLATION_TEST
#define main qwen_cli_main
#include "qwen4_runner.mm"
#undef main

struct CacheIsolationTest {
    static void resetSequence(Runner& r) {
        r.attentionState={}; r.trunkHidden.clear();
        r.pos=0; r.prev=r.older=EOS;
        auto clear=[](id<MTLBuffer> b) { if(b) memset(b.contents,0,b.length); };
        clear(r.pleHistory);
        for(U l=0;l<L;++l) { clear(r.deltaState[l]); clear(r.convHist[l]); }
    }

    static void seedAdmission(const fs::path& kernels) {
        Runner r("packed/qwen4-35b-a3b-mlx-4bit",kernels,MaxContext);
        r.enableExpertCache(609);
        constexpr U layer=0, old=255;
        const std::array<U,1> one{old};
        auto resident=r.cache->plan(layer,one);
        auto* keep=static_cast<char*>(resident.buffer.contents)+resident.slots[0]*STRIDE;
        memset(keep,0x7c,STRIDE);
        auto staged=r.gpu.buffer(9*STRIDE);
        std::array<U,E> slots{};
        const std::array<uint16_t,9> ranked{old,7,6,5,4,3,2,1,0};
        for(U i=0;i<ranked.size();++i) {
            slots[ranked[i]]=i;
            memset(static_cast<char*>(staged.contents)+i*STRIDE,int(i),STRIDE);
        }
        auto before=r.expertCacheState();
        U added=r.cache->seed(layer,ranked,staged.contents,slots);
        check(added==7 && r.expertCacheState()==std::pair{U(8),before.second},"seed overwrote cache or changed LRU age");
        check(keep[0]==0x7c && keep[STRIDE-1]==0x7c,"seed overwrote the existing expert bytes");
        const std::array<U,8> request{old,7,6,5,4,3,2,1};
        auto plan=r.cache->plan(layer,request);
        check(!plan.count && plan.hitMask==0xff,"seed did not retain ranked IDs");
        for(U i=1;i<request.size();++i) {
            auto* dst=static_cast<char*>(plan.buffer.contents)+plan.slots[i]*STRIDE;
            check(dst[0]==char(i) && dst[STRIDE-1]==char(i),"seed used the wrong staging offset");
        }
        std::cout<<"PASS: seed filled only seven empty slots; existing bytes and LRU age preserved\n";
    }

    static void run(std::span<const int32_t> ids,const fs::path& kernels) {
        Runner r("packed/qwen4-35b-a3b-mlx-4bit",kernels,MaxContext);
        r.enableExpertCache(5500);
        std::vector<int32_t> reference;
        for(const char* mode:{"cold","warm-repeat"}) {
            @autoreleasepool {
                auto before=r.expertCacheState();
                auto bytesBefore=r.expertBytes;
                auto begin=Clock::now();
                V logits;
                for(size_t t=0;t<ids.size();t+=PrefillWidth) {
                    size_t n=std::min<size_t>(PrefillWidth,ids.size()-t);
                    logits=r.prefill(ids.subspan(t,n),{},false,t+n==ids.size());
                }
                r.finishPrefill();
                auto after=r.expertCacheState();
                check(before==after,"prefill changed cache residents or age");
                std::cout<<mode<<" prefill_tokens="<<ids.size()<<" prefill_s="<<elapsed(begin)
                         <<" prefill_pread_bytes="<<r.expertBytes-bytesBefore<<" entries_before="<<before.first
                         <<" entries_after="<<after.first<<" lru_touches="<<after.second-before.second<<std::endl;
                auto argmax=[](const V& v) { return int32_t(std::max_element(v.begin(),v.end())-v.begin()); };
                std::vector<int32_t> got{argmax(logits)};
                uint64_t hits=0; double minPct=100;
                double decodeSeconds=0;
                r.setProfile(true);
                for(U i=0;i<16;++i) {
                    uint64_t h=r.expertHits,b=r.expertBytes;
                    auto timing=r.gpuTiming();
                    int32_t id=got.back(); auto start=Clock::now();
                    logits=r.decode({&id,1});
                    decodeSeconds+=elapsed(start);
                    got.push_back(argmax(logits));
                    U k=U(r.expertHits-h);
                    double pct=100.*k/(L*K);
                    hits+=k; minPct=std::min(minPct,pct);
                    check((r.gpuTiming()-timing).waits==41,"decode scheduling changed");
                    check(r.expertBytes-b==size_t(L*K-k)*STRIDE,"hits/misses do not account for all target routes");
                    std::cout<<mode<<" step="<<i+1<<" hits="<<k<<" requests="<<L*K<<" hit_pct="<<pct<<'\n';
                    if(i==0 && !before.first) check(!k,"cold decode cannot have a first-step hit");
                }
                r.setProfile(false);
                std::cout<<mode<<" mean_hit_pct="<<100.*hits/(16*L*K)<<" min_hit_pct="<<minPct
                         <<" decode_tok_s="<<16/decodeSeconds<<std::endl;
                if(reference.empty()) { reference=got; resetSequence(r); }
                else check(got==reference,"warm cache changed greedy continuation");
            }
        }
        std::cout<<"PASS: prefill never touched LRU; warmed and cold outputs match\n";
    }
};

int main(int argc,char** argv) {
    @autoreleasepool { try {
        check(argc==2 || argc==3,"usage: cache-isolation-test (PROMPT.json | --seed-admission) [KERNELS]");
        if(std::string(argv[1])=="--seed-admission") {
            CacheIsolationTest::seedAdmission(argc==3?argv[2]:"build/qwen4.metallib");
            return 0;
        }
        auto ids=promptIDs(argv[1]);
        check(ids.size()==2049,"test needs exactly 2049 tokens");
        CacheIsolationTest::run(ids,argc==3?argv[2]:"build/qwen4.metallib");
        return 0;
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; } }
}
