    struct PrefillStream {
        uint64_t experts=0, extents=0;
        U maxLayer=0,aheadLayers=0;
        double readSeconds=0,aheadOverlap=0,aheadGateWait=0;
        File::ReadStats syscalls;
    } prefillStream;
    PrefillReadPolicy prefillReadPolicy=PrefillReadPolicy::Auto;
    std::array<id<MTLBuffer>,2> prefillBanks{};
    struct PrefillRead { Interval time; U experts=0,extents=0; File::ReadStats stats; };
    struct PrefillAhead { std::future<PrefillRead> pending; std::vector<Interval> reads; };
    ExpertHints prefixHints, restoredHints;
    std::future<ExpertCache::WarmResult> prefixWarm;
    U seedEntries=0;
    U seedPerLayer=E;
    bool overlapSeed=false;
    double seedSeconds=0,seedAllocSeconds=0,seedCopySeconds=0,seedGateSeconds=0;

    void accountPrefillRead(const PrefillRead& r) {
        prefillStream.extents+=r.extents; prefillStream.experts+=r.experts;
        prefillStream.syscalls.add(r.stats);
        double seconds=r.time.end-r.time.start;
        prefillStream.readSeconds+=seconds; ioSeconds+=seconds;
        expertBytes+=size_t(r.experts)*STRIDE;
    }

    std::future<PrefillRead> readPrefillLayer(U layer) {
        auto bank=prefillBanks[layer%2];
        return std::async(std::launch::async,[this,layer,bank] {
            @autoreleasepool {
                PrefillRead r{{metalClock(),0},E,1,{}};
                w.experts.read(size_t(layer)*E*STRIDE,bank.contents,size_t(E)*STRIDE,&r.stats);
                r.time.end=metalClock();
                return r;
            }
        });
    }

    void prefillExperts(U layer,const std::string& p,size_t h,size_t input,size_t scale,const V& logits,U n,PrefillAhead* ahead,
                        bool seed,bool capture) {
        V weights(n*K);
        std::vector<int32_t> ids(n*K);
        auto jobs=routeExperts(logits,ids,weights,n);
        struct Job { U id, first, count; };
        std::vector<Job> active;
        active.reserve(jobs.size());
        prefillStream.maxLayer=std::max(prefillStream.maxLayer,U(jobs.size()));
        gpu.timeline.reset();
        gpu.begin(false);
        auto probabilities=gpu.put(weights), packed=gpu.reserve(n*K*H), indices=gpu.reserve(n*K),
             gates=gpu.reserve(n*K*512), ups=gpu.reserve(n*K*512), routed=gpu.reserve(n*K*H);
        auto* scatter=reinterpret_cast<U*>(gpu.at(indices));
        U at=0;
        for(const auto& [id,list]:jobs) {
            active.push_back({U(id),at,U(list.size())});
            for(auto [token,rank]:list) {
                memcpy(gpu.at(packed)+at*H,gpu.at(input)+token*H,H*sizeof(float));
                scatter[token*K+rank]=at++;
            }
        }
        auto sg=projection(p+"shared_expert.gate_proj"), su=projection(p+"shared_expert.up_proj"),
             sd=projection(p+"shared_expert.down_proj"), ss=projection(p+"shared_expert_gate");
        auto g=gpu.reserve(n*512), u=gpu.reserve(n*512), shared=gpu.reserve(n*H), share=gpu.reserve(n);
        gpu.routeSoftmax(probabilities,n);
        gpu.promptLinear(sg.buf,sg.mat,input,g,n); gpu.promptLinear(su.buf,su.mat,input,u,n);
        gpu.promptLinear(ss.buf,ss.mat,input,share,n);
        gpu.barrier(); gpu.swiglu(g,u,n*512); gpu.barrier();
        gpu.promptLinear(sd.buf,sd.mat,g,shared,n);
        auto read=[&](U first) {
            return std::async(std::launch::async,[&,first] {
                U end=U(active.size());
                PrefillRead r{{metalClock(),0},end,0,{}};
                auto dst=static_cast<char*>(prefillBanks[0].contents);
                // Compact the ordered active set into a full-layer staging bank.
                for(U i=first;i<end;) {
                    U k=i+1;
                    while(k<end && active[k].id==active[k-1].id+1) ++k;
                    w.experts.read((layer*E+active[i].id)*STRIDE,dst+(i-first)*STRIDE,(k-i)*STRIDE,&r.stats);
                    ++r.extents; i=k;
                }
                r.time.end=metalClock();
                return r;
            });
        };
        auto encode=[&](id<MTLBuffer> buf,U end) {
            auto slot=[&](U j) { return ahead?active[j].id:j; };
            for(U j=0;j<end;++j) {
                auto a=active[j]; U s=slot(j);
                auto off=a.first*512*sizeof(float);
                auto in=packed+a.first*H*sizeof(float);
                if(a.count==1) gpu.expertGateUp(buf,cachedExpertMat(s,0),cachedExpertMat(s,1),in,gates+off,1);
                else {
                    gpu.expertLinear(buf,cachedExpertMat(s,0),in,gates+off,a.count);
                    gpu.expertLinear(buf,cachedExpertMat(s,1),in,ups+off,a.count);
                }
            }
            gpu.barrier();
            for(U j=0;j<end;++j) if(auto a=active[j];a.count>1) {
                auto off=a.first*512*sizeof(float);
                gpu.swiglu(gates+off,ups+off,a.count*512);
            }
            gpu.barrier();
            for(U j=0;j<end;++j) {
                auto a=active[j];
                gpu.expertLinear(buf,cachedExpertMat(slot(j),2),gates+a.first*512*sizeof(float),routed+a.first*H*sizeof(float),a.count);
            }
        };
        auto pending=ahead?std::future<PrefillRead>{}:read(0);
        auto sharedCommand=gpu.submit();
        uint64_t before=prefillStream.experts;
        double rankSeconds=0;
        std::vector<uint16_t> ranked;
        std::array<U,E> slots{};
        std::future<ExpertCache::SeedSample> copying;
        try {
            if((seed || capture) && cache) {
                const double start=metalClock();
                std::array<U,E> tail{},total{};
                slots.fill(E);
                ranked.reserve(active.size());
                for(U j=0;j<active.size();++j) {
                    U id=active[j].id;
                    total[id]=active[j].count; slots[id]=ahead?id:j;
                    ranked.push_back(uint16_t(id));
                }
                for(U t=n-std::min(n,128u);t<n;++t) for(U k=0;k<K;++k) ++tail[ids[t*K+k]];
                std::sort(ranked.begin(),ranked.end(),[&](U a,U b) {
                    if(tail[a]!=tail[b]) return tail[a]>tail[b];
                    if(total[a]!=total[b]) return total[a]>total[b];
                    return a<b;
                });
                if(capture) prefixHints[layer].assign(ranked.begin(),ranked.begin()+std::min<size_t>(cache->capacity(layer),ranked.size()));
                if(seed) ranked.resize(std::min<size_t>(seedPerLayer,ranked.size()));
                rankSeconds=metalClock()-start;
            }
            if(ahead) {
                double start=metalClock();
                auto r=ahead->pending.get();
                double gate=metalClock()-start;
                if(layer+1<L) ahead->pending=readPrefillLayer(layer+1);
                accountPrefillRead(r);
                ++prefillStream.aheadLayers;
                prefillStream.aheadGateWait+=gate;
                if(gpu.profile) {
                    ahead->reads.push_back(r.time);
                    std::cerr<<"prefill_read_ahead layer="<<layer<<" pos="<<pos<<" bytes="<<E*STRIDE
                             <<" pread_calls="<<r.stats.calls<<" max_return_bytes="<<r.stats.maxReturned
                             <<" read_s="<<r.time.end-r.time.start<<" gate_wait_s="<<gate<<'\n';
                }
            } else accountPrefillRead(pending.get());
            auto bank=prefillBanks[ahead?layer%2:0];
            auto copy=[&,bank] {
                @autoreleasepool {
                    ExpertCache::SeedSample sample;
                    cache->seed(layer,ranked,bank.contents,slots,&sample);
                    return sample;
                }
            };
            if(seed && overlapSeed) {
                // This layer's pread has completed. The worker and GPU only
                // read this bank; the worker writes exclusively to the cache.
                double start=metalClock();
                copying=std::async(std::launch::async,copy);
                seedGateSeconds+=metalClock()-start;
            }
            gpu.begin(false);
            encode(bank,U(active.size()));
            gpu.barrier();
            gpu.point(Metal::ReduceInject,n*H,{gpu.buf(routed),gpu.buf(probabilities),gpu.buf(shared),gpu.buf(share),gpu.buf(h),gpu.buf(indices),gpu.buf(scale)});
            auto cb=gpu.submit(); gpu.waitFast(cb);
            gpu.collect(sharedCommand); sharedCommand=nil;
            gpu.collect(cb);
            if(seed) {
                double start=metalClock();
                // Join before return, hence before either bank can be reused
                // and before any cache consumer can see these slots.
                auto result=copying.valid()?copying.get():copy();
                seedGateSeconds+=rankSeconds+metalClock()-start;
                seedEntries+=result.count;
                seedAllocSeconds+=result.alloc; seedCopySeconds+=result.copy;
                seedSeconds+=rankSeconds+result.alloc+result.copy;
            }
        } catch(...) {
            gpu.discardEncoding();
            if(sharedCommand) [sharedCommand waitUntilCompleted];
            throw;
        }
        if(gpu.profile) std::cerr<<"prefill_layer layer="<<layer<<" pos="<<pos<<" tokens="<<n
                                 <<" unique_experts="<<active.size()<<" expert_reads="<<prefillStream.experts-before<<'\n';
    }

    size_t promptConv(size_t x,size_t weight,id<MTLBuffer> history,U width,U dilation,U n) {
        auto y=gpu.reserve(n*width);
        U dims[]={width,dilation,n,0};
        gpu.point(Metal::PromptConv,width,{gpu.buf(x),gpu.buf(weight),{history,0},gpu.buf(y)},dims);
        gpu.barrier();
        return y;
    }

    void promptPLE(size_t h,size_t input,U n) {
        const std::string p="model.layers.1.ple.";
        auto key=tiledLinear(p+"key_proj",input,n), value=tiledLinear(p+"value_proj",input,n);
        gpu.finish();
        // CPU PLE RMSNorm differs at rare BF16 boundaries. Keep that reference
        // once per prompt chunk, not once per projection tile.
        V hidden=gpu.get(h,n*R), k=gpu.get(key,n*R), v=gpu.get(value,n*H);
        Trace tr; applyPLE(hidden,k,v,n,tr,true);
        memcpy(gpu.at(h),hidden.data(),hidden.size()*sizeof(float));
    }

    size_t promptGDN(U layer,const std::string& p,size_t x,U n) {
        auto qkv=tiledLinear(p+"in_proj_qkv",x,n), z=tiledLinear(p+"in_proj_z",x,n),
             b=tiledLinear(p+"in_proj_b",x,n), a=tiledLinear(p+"in_proj_a",x,n);
        auto gates=gpu.reserve(n*64), y=gpu.reserve(n*4096); gpu.barrier();
        auto conv=promptConv(qkv,fastWeight(p+"conv1d.weight"),convHist[layer],8192,1,n);
        gpu.point(Metal::Gates,n*32,{gpu.buf(a),gpu.buf(b),gpu.buf(fastWeight(p+"dt_bias")),gpu.buf(gates)}); gpu.barrier();
        gpu.encodeDelta(deltaState[layer],conv,gates,y,fastWeight(p+"A_log"),n); gpu.barrier();
        gpu.deltaNorm(y,fastWeight(p+"norm.weight"),z,n); gpu.barrier();
        return tiledLinear(p+"out_proj",y,n);
    }

    size_t promptQSA(U l,const std::string& p,size_t x,U first,U n) {
        auto q=tiledLinear(p+"q_proj",x,n), k=tiledLinear(p+"k_proj",x,n), v=tiledLinear(p+"v_proj",x,n),
             ix=tiledLinear(p+"indexer.index_qk_proj",x,n), y=gpu.reserve(n*4096);
        auto& s=attentionState[l]; gpu.barrier();
        gpu.encodeRotary(q,k,fastWeight(p+"q_norm.weight"),fastWeight(p+"k_norm.weight"),first,n); gpu.barrier();
        auto kgain=fastWeight(p+"indexer.k_layernorm.weight"), qgain=(first+n)/4>QsaBudget/4?fastWeight(p+"indexer.q_layernorm.weight"):0;
        // The raw index ring must be populated at most one tile at a time.
        for(U t=0;t<n;t+=BS) {
            U tile=std::min(BS,n-t);
            auto idx=ix+t*640*sizeof(float);
            appendAttention(s,k+t*512*sizeof(float),v+t*512*sizeof(float),idx,first+t,tile,kgain);
            attention(s,q+t*8192*sizeof(float),idx,y+t*4096*sizeof(float),first+t,tile,qgain);
            gpu.barrier();
        }
        return tiledLinear(p+"o_proj",y,n);
    }

    V prefillGrouped(std::span<const int32_t> ids,bool seed,bool capture) {
        const size_t first=pos;
        U n=U(ids.size());
        PrefillAhead ahead;
        const bool full=usePrefillReadAhead(prefillReadPolicy,n);
        if(!prefillBanks[0]) prefillBanks[0]=gpu.buffer(E*STRIDE);
        if(full) {
            if(!prefillBanks[1]) prefillBanks[1]=gpu.buffer(E*STRIDE);
            ahead.pending=readPrefillLayer(0);
            gpu.capturePrefillGpu=gpu.profile;
            gpu.prefillGpu.clear();
        }
        gpu.ensureScratch((size_t(24)+size_t(n+7)/8*4)<<20);
        gpu.begin();
        auto h=gpu.put(w.embedding(ids)), input=gpu.reserve(n*H), scale=gpu.reserve(n*4);
        auto mark=gpu.scratchMark();
        for(U l=0;l<L;++l) @autoreleasepool {
            std::string p="model.layers."+std::to_string(l)+".";
            if(l) gpu.begin(false);
            if(l==1) {
                Trace tr;
                promptPLE(h,gpu.put(pleEmbedding(ids,tr)),n);
                gpu.rewindScratch(mark);
                gpu.begin(false);
            }
            auto [a,i]=fastMixer(p+"attn_hyper_connection",h,1,n,0,0,true);
            size_t out;
            if(l%4==3) {
                growAttention(attentionState[l],U(first),n);
                if(gpu.promptHalfDense && n>=16) out=promptQSA(l,p+"self_attn.",a,U(first),n);
                else {
                    out=gpu.reserve(n*H);
                    for(U t=0;t<n;t+=BS) {
                        pos=first+t;
                        U rows=std::min(BS,n-t);
                        size_t off=t*H*sizeof(float);
                        auto y=qsaDecode(l,p+"self_attn.",a+off,rows);
                        gpu.barrier(); fastCopy(y,out+off,rows*H); gpu.barrier();
                    }
                    pos=first;
                }
            } else out=promptGDN(l,p+"linear_attn.",a,n);
            gpu.barrier();
            auto [m,j]=fastMixer(p+"mlp_hyper_connection",h,1,n,out,i,true);
            fastCopy(m,input,n*H); fastCopy(j,scale,n*4);
            auto route=tiledLinear(p+"mlp.gate",m,n,false);
            gpu.finish();
            auto logits=gpu.get(route,n*E);
            gpu.rewindScratch(mark);
            // Previous layer is fenced before the other bank can be reused.
            prefillExperts(l,p+"mlp.",h,input,scale,logits,n,full?&ahead:nullptr,seed,capture);
            gpu.rewindScratch(mark);
        }
        if(full && gpu.profile) {
            prefillStream.aheadOverlap+=DecodeTimeline::overlap(ahead.reads,gpu.prefillGpu);
            gpu.capturePrefillGpu=false;
        }
        return gpu.get(h,n*R);
    }
