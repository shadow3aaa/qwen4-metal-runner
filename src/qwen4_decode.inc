    id<MTLBuffer> savedPle=nil;
    std::array<id<MTLBuffer>,L> savedDelta{},savedHist{};

    static std::span<float> floats(id<MTLBuffer> b) {
        return {static_cast<float*>(b.contents),b.length/sizeof(float)};
    }
    // At a router fence no work references this layer. KV pages never move;
    // only the exact short prefix and the indexer's pooled blocks can grow.
    void growAttention(AttentionState& s,U first,U n,bool restore=false) {
        const U end=first+n;
        check(end<=context,"attention context exceeded");
        auto grow=[&](__strong id<MTLBuffer>& b,U stride,U rows,U live) {
            if(!rows || b.length>=size_t(rows)*stride*sizeof(float)) return;
            auto next=gpu.buffer(size_t(rows)*stride*sizeof(float));
            if(live) memcpy(next.contents,b.contents,size_t(live)*stride*sizeof(float));
            b=next;
        };
        U cap=std::min(U(context),std::max(64u,std::bit_ceil(end)));
        if(!q4KV) { grow(s.k,512,cap,first); grow(s.v,512,cap,first); }
        else if(first<QsaBudget && !(restore && end>QsaBudget)) {
            U dense=std::min(cap,QsaBudget);
            grow(s.k,512,dense,first); grow(s.v,512,dense,first);
        } else if(s.packed) s.k=s.v=nil;
        grow(s.raw,128,IndexRingRows,0);
        grow(s.blocks,128,std::max(1u,cap/4),first/4);
        if(!q4KV || end<=QsaBudget) return;
        if(!s.table) s.table=gpu.buffer(sizeof(uint64_t)*(MaxContext/KvPageRows));
        for(size_t i=s.pages.size();i*KvPageRows<end;++i) {
            auto page=gpu.buffer(size_t(KvPageRows)*KvRowBytes);
            static_cast<uint64_t*>(s.table.contents)[i]=page.gpuAddress;
            s.pages.push_back(page);
        }
        if(restore) s.packed=true;
    }

    void packKV(AttentionState& s,Metal::Slice k,Metal::Slice v,U first,U n) {
        for(U t=0;t<n;) {
            U row=(first+t)%KvPageRows, count=std::min(n-t,KvPageRows-row);
            gpu.point(Metal::KvPack,count*64,{k,v,{s.pages[(first+t)/KvPageRows],size_t(row)*KvRowBytes}});
            t+=count;
            k.offset+=size_t(count)*512*sizeof(float); v.offset+=size_t(count)*512*sizeof(float);
        }
    }

    void appendAttention(AttentionState& s,size_t k,size_t v,size_t ix,U first,U n,size_t gain,U origin=0) {
        if(!q4KV || first<QsaBudget) {
            U dims[]={first,q4KV?std::min(n,QsaBudget-first):n};
            size_t off=size_t(first)*512*sizeof(float);
            gpu.point(Metal::Cache,n*512,{gpu.buf(k),gpu.buf(v),gpu.buf(ix),{s.k,off},{s.v,off},{s.raw,0}},dims);
        } else gpu.point(Metal::QsaRaw,n*128,{gpu.buf(ix),{s.raw,0}},{&first,1});
        if(!s.pages.empty()) {
            if(!s.packed) { packKV(s,{s.k,0},{s.v,0},0,first); s.packed=true; }
            packKV(s,gpu.buf(k),gpu.buf(v),first,n);
        }
        gpu.barrier();
        U from=first/4,count=(first+n)/4-from;
        if(!count) return;
        size_t pooled=gpu.reserve(count*128);
        gpu.point(Metal::QsaPool,count*128,{{s.raw,0},gpu.buf(pooled)},{&from,1}); gpu.barrier();
        gpu.normalize(pooled,gain,128,1,count); gpu.barrier();
        U dims[]={origin+from*4,1};
        gpu.dispatch(gpu.fastP[Metal::QsaRope],{gpu.buf(pooled)},MTLSizeMake(count,1,1),MTLSizeMake(32,1,1),dims); gpu.barrier();
        gpu.point(Metal::Copy,count*128,{gpu.buf(pooled),{s.blocks,size_t(from)*128*sizeof(float)}}); gpu.barrier();
    }

    // Return the optional selected-key list for component replay diagnostics.
    size_t attention(AttentionState& s,size_t q,size_t ix,size_t y,U first,U n,size_t gain,U origin=0) {
        if(first+n<=QsaBudget) {
            gpu.encodeSDPA(q,{s.k,0},{s.v,0},y,first,n); return 0;
        }
        gpu.useKvPages(s.pages);
        size_t selected=0;
        for(U t=0;t<n;++t) {
            U length=first+t+1,blocks=length/4;
            size_t keys=0; U count=0;
            // Until the 513th block is complete, the selected keys are the
            // entire causal prefix, including the incomplete block.
            if(blocks>QsaBudget/4) {
                auto input=ix+size_t(t)*640*sizeof(float);
                gpu.normalize(input,gain,128,1,4); gpu.barrier();
                U dims[]={origin+length-1,4};
                gpu.dispatch(gpu.fastP[Metal::QsaRope],{gpu.buf(input)},MTLSizeMake(4,1,1),MTLSizeMake(32,1,1),dims); gpu.barrier();
                size_t scores=gpu.reserve(blocks); count=QsaBudget+length%4; keys=gpu.reserve(count);
                gpu.dispatch(gpu.fastP[Metal::QsaScores],{gpu.buf(input),{s.blocks,0},gpu.buf(scores)},
                             MTLSizeMake((blocks+3)/4,1,1),MTLSizeMake(128,1,1),{&blocks,1}); gpu.barrier();
                gpu.dispatch(gpu.fastP[Metal::QsaSelect],{gpu.buf(scores),gpu.buf(keys)},
                             MTLSizeMake(1,1,1),MTLSizeMake(256,1,1),{&length,1}); gpu.barrier();
                selected=keys;
            }
            gpu.encodeSDPA(q+size_t(t)*8192*sizeof(float),{s.k,0},{s.v,0},y+size_t(t)*4096*sizeof(float),
                           length-1,1,count,keys,length>QsaBudget?s.table:nil);
        }
        return selected;
    }
    size_t fastLinear(P p,size_t x,U n,bool round=true) {
        size_t y=gpu.reserve(n*p.mat.out);
        gpu.linear(p.buf,p.mat,x,y,n,round); return y;
    }
    size_t fastLinear(const std::string& name,size_t x,U n,bool round=true) {
        return fastLinear(w.proj(name),x,n,round);
    }
    size_t tiledLinear(const std::string& name,size_t x,U n,bool round=true) {
        auto p=w.proj(name); size_t y=gpu.reserve(n*p.mat.out);
        gpu.promptLinear(p.buf,p.mat,x,y,n,round);
        return y;
    }
    size_t fastWeight(const std::string& name) { return gpu.put(w.bfWeights(name)); }
    void fastCopy(size_t x,size_t y,U n) { gpu.point(Metal::Copy,n,{gpu.buf(x),gpu.buf(y)}); }
    std::pair<size_t,size_t> fastMixer(const std::string& p,size_t h,U inject,U n,
                                       size_t residual=0,size_t residualScale=0,bool prompt=false) {
        auto project=[&](const std::string& name,size_t x) {
            return prompt?tiledLinear(name,x,n):fastLinear(name,x,n);
        };
        auto x=gpu.reserve(n*R), gain=fastWeight(p+".hc_norm.weight");
        U add=U(residual!=0);
        gpu.dispatch(gpu.fastP[Metal::HcNorm],{gpu.buf(h),gpu.buf(gain),gpu.buf(x),gpu.buf(residual),gpu.buf(residualScale)},
                     MTLSizeMake(n*4,1,1),MTLSizeMake(H/4,1,1),{&add,1});
        gpu.barrier();
        auto down=project(p+".input_mix_weight_down",x), low=gpu.reserve(n*256), scale=gpu.reserve(n*4);
        gpu.barrier();
        gpu.point(Metal::MixLow,n*(256+4*inject),{gpu.buf(down),gpu.buf(low),gpu.buf(scale)},{&inject,1}); gpu.barrier();
        auto gate=project(p+".input_mix_weight_up",low), out=gpu.reserve(n*H); gpu.barrier();
        gpu.point(Metal::MixOut,n*H,{gpu.buf(x),gpu.buf(gate),gpu.buf(out)}); gpu.barrier();
        return {out,scale};
    }
    size_t fastConv(size_t input,size_t w0,id<MTLBuffer> hist,U width,U dilation,U n,id<MTLBuffer> saved) {
        auto y=gpu.reserve(n*width); const U dims[]={width,dilation};
        for(U t=0;t<n;++t) {
            size_t off=size_t(t)*width*sizeof(float);
            gpu.point(Metal::Conv,width,{gpu.buf(input+off),gpu.buf(w0),{hist,0},gpu.buf(y+off)},dims);
            if(t+1<n) {
                gpu.barrier();
                gpu.point(Metal::Copy,3*dilation*width,{{hist,0},{saved,t*hist.length}});
                gpu.barrier();
            }
        }
        return y;
    }
    void fastPLE(size_t h,size_t input,U n) {
        const std::string p="model.layers.1.ple.";
        auto key=fastLinear(p+"key_proj",input,n), value=fastLinear(p+"value_proj",input,n), query=gpu.reserve(n*R);
        fastCopy(h,query,n*R); gpu.barrier();
        gpu.normalize(key,fastWeight(p+"norm_key.weight"),H,4,4*n);
        gpu.normalize(query,fastWeight(p+"norm_query.weight"),H,4,4*n); gpu.barrier();
        auto coeff=gpu.reserve(n*4), gated=gpu.reserve(n*R), norm=gpu.reserve(n*R);
        gpu.encodePleCoeff(key,query,coeff,n); gpu.barrier();
        gpu.point(Metal::PleValue,n*R,{gpu.buf(value),gpu.buf(coeff),gpu.buf(gated),gpu.buf(norm)}); gpu.barrier();
        gpu.normalize(norm,fastWeight(p+"norm_conv.weight"),H,4,4*n); gpu.barrier();
        auto conv=fastConv(norm,fastWeight(p+"conv1d.weight"),pleHistory,R,3,n,savedPle); gpu.barrier();
        gpu.point(Metal::PleAdd,n*R,{gpu.buf(h),gpu.buf(gated),gpu.buf(conv)}); gpu.barrier();
    }
    size_t fastGDN(U l,const std::string& p,size_t x,U n) {
        auto qkv=fastLinear(p+"in_proj_qkv",x,n), z=fastLinear(p+"in_proj_z",x,n),
             b=fastLinear(p+"in_proj_b",x,n), a=fastLinear(p+"in_proj_a",x,n);
        auto gates=gpu.reserve(n*64), y=gpu.reserve(n*4096); gpu.barrier();
        auto conv=fastConv(qkv,fastWeight(p+"conv1d.weight"),convHist[l],8192,1,n,savedHist[l]);
        auto dt=fastWeight(p+"dt_bias");
        gpu.point(Metal::Gates,n*32,{gpu.buf(a),gpu.buf(b),gpu.buf(dt),gpu.buf(gates)}); gpu.barrier();
        gpu.encodeDelta(deltaState[l],conv,gates,y,fastWeight(p+"A_log"),n,n>1?savedDelta[l]:nil); gpu.barrier();
        gpu.deltaNorm(y,fastWeight(p+"norm.weight"),z,n); gpu.barrier();
        return fastLinear(p+"out_proj",y,n);
    }
    size_t qsaDecode(U l,const std::string& p,size_t x,U n,bool cacheOnly=false,size_t* keys=nullptr) {
        auto q=fastLinear(p+"q_proj",x,n), k=fastLinear(p+"k_proj",x,n), v=fastLinear(p+"v_proj",x,n),
             idx=fastLinear(p+"indexer.index_qk_proj",x,n);
        auto& s=attentionState[l]; gpu.barrier();
        gpu.encodeRotary(q,k,fastWeight(p+"q_norm.weight"),fastWeight(p+"k_norm.weight"),U(pos),n); gpu.barrier();
        appendAttention(s,k,v,idx,U(pos),n,fastWeight(p+"indexer.k_layernorm.weight"));
        if(cacheOnly) return 0;
        auto y=gpu.reserve(n*4096);
        auto gain=(pos+n)/4>QsaBudget/4?fastWeight(p+"indexer.q_layernorm.weight"):0;
        size_t selected=attention(s,q,idx,y,U(pos),n,gain); gpu.barrier();
        if(keys) *keys=selected;
        return fastLinear(p+"o_proj",y,n);
    }
    struct FastMoe {
        size_t x, scale, weights, shared, sharedLogit, outputs, rows;
        struct Job { U slot,count,outputRow; size_t x,g; id<MTLBuffer> buffer; };
        std::array<Job,VerifyWidth*K> jobs;
        U count,hits;
    };
    void fastShared(FastMoe& m,const std::string& p,U n) {
        auto g=fastLinear(p+"shared_expert.gate_proj",m.x,n), u=fastLinear(p+"shared_expert.up_proj",m.x,n);
        m.sharedLogit=fastLinear(p+"shared_expert_gate",m.x,n); gpu.barrier();
        gpu.swiglu(g,u,n*512); gpu.barrier();
        m.shared=fastLinear(p+"shared_expert.down_proj",g,n);
    }
    void fastExperts(FastMoe& m,U mask) {
        if(!mask) return;
        for(U k=0;k<m.count;++k) if(mask&(1u<<k)) {
            auto& j=m.jobs[k];
            j.g=gpu.reserve(j.count*512);
            gpu.expertGateUp(j.buffer,cachedExpertMat(j.slot,0),cachedExpertMat(j.slot,1),j.x,j.g,j.count);
        }
        gpu.barrier();
        for(U k=0;k<m.count;++k) if(mask&(1u<<k)) {
            auto& j=m.jobs[k];
            auto down=cachedExpertMat(j.slot,2);
            auto output=m.outputs+j.outputRow*H*sizeof(float);
            if(j.count>1 && w.compactBits && gpu.multiExpertVerify) gpu.expertLinear(j.buffer,down,j.g,output,j.count);
            else gpu.linear(j.buffer,down,j.g,output,j.count);
        }
    }
    void fastRouted(FastMoe& m,size_t h,U n,U remaining) {
        fastExperts(m,remaining);
        gpu.barrier();
        gpu.point(Metal::ReduceInject,n*H,{gpu.buf(m.outputs),gpu.buf(m.weights),gpu.buf(m.shared),gpu.buf(m.sharedLogit),gpu.buf(h),gpu.buf(m.rows),gpu.buf(m.scale)});
        gpu.barrier();
    }
    V decodeBatch(std::span<const int32_t> ids,Trace tr) {
        @autoreleasepool {
            check(!prefixWarm.valid(),"prefix expert warm must be joined before decode");
            U n=U(ids.size());
            check(n>=1 && n<=VerifyWidth && pos+n<=context,"decode context exceeded");
            const bool trace=!tr.root.empty();
            check(!trace || n==1,"trace expects one decode token");
            const double ioBefore=ioSeconds;
            const double wallStart=gpu.profile?metalClock():0;
            gpu.fastTiming=gpu.profile; gpu.timeline.reset();
            if(n>1) gpu.ensureScratch((n>2?160u:96u)<<20);
            tr.layer=L+1; auto emb=w.embedding(ids); tr.write("expanded_embeddings",emb);
            tr.layer=1; auto pleEmb=pleEmbedding(ids,tr);
            gpu.begin(); auto h=gpu.put(emb), pleInput=gpu.put(pleEmb);
            size_t snapshot=trace?gpu.reserve(R):0;
            FastMoe previous{};
            id<MTLCommandBuffer> shared=nil,early=nil;
            ExpertCache::Reads reads;
            auto waitForRoute=[&] {
                auto cb=gpu.submit(); gpu.waitFast(cb);
                double afterIO=0;
                if(reads.tail) {
                    reads.tail->verify();
                    if(reads.early) reads.early->verify();
                    afterIO=reads.tail->end;
                    double start=reads.tail->start,end=afterIO;
                    if(reads.early) { start=std::min(start,reads.early->start); end=std::max(end,reads.early->end); }
                    if(gpu.profile) gpu.timeline.io.push_back({start,end});
                    ioSeconds+=end-start;
                }
                if(shared) gpu.collect(shared);
                if(early) gpu.collect(early,reads.early->end);
                reads={}; early=nil;
                shared=nil;
                return gpu.collect(cb,afterIO);
            };
            auto beginRouted=[&] {
                U mask=(~0u>>(32-previous.count))^previous.hits;
                if(reads.early) {
                    gpu.begin(false,reads.early->ready,reads.early->value);
                    fastExperts(previous,reads.early->mask);
                    early=gpu.submit(); mask^=reads.early->mask;
                }
                gpu.begin(false,reads.tail?reads.tail->ready:nil,reads.tail?reads.tail->value:0);
                fastRouted(previous,h,n,mask);
            };
            try {
                for(U l=0;l<L;++l) {
                    if(l%4==3) growAttention(attentionState[l],U(pos),n);
                    if(l) {
                        beginRouted();
                        if(trace) { fastCopy(h,snapshot,R); gpu.barrier(); }
                    }
                    if(l==1) fastPLE(h,pleInput,n);
                    std::string p="model.layers."+std::to_string(l)+".";
                    auto [a,i]=fastMixer(p+"attn_hyper_connection",h,1,n);
                    size_t keys=0;
                    auto att=l%4==3?qsaDecode(l,p+"self_attn.",a,n,false,trace?&keys:nullptr):fastGDN(l,p+"linear_attn.",a,n);
                    gpu.barrier();
                    auto [m,j]=fastMixer(p+"mlp_hyper_connection",h,1,n,att,i);
                    auto logits=fastLinear(p+"mlp.gate",m,n,false), routeIDs=gpu.reserve(n*K), probs=gpu.reserve(n*K);
                    gpu.barrier();
                    gpu.dispatch(gpu.fastP[Metal::Top8],{gpu.buf(logits),gpu.buf(routeIDs),gpu.buf(probs)},
                                 MTLSizeMake(n,1,1),MTLSizeMake(32,1,1));
                    gpu.barrier(); gpu.routeSoftmax(probs,n);
                    waitForRoute();
                    // The route fence has retired every preceding staging and
                    // slab read. Route rank stays fixed for MoE reduction.
                    std::array<U,VerifyWidth*K> route{},unique{},rows{};
                    memcpy(route.data(),gpu.at(routeIDs),n*K*sizeof(U));
                    std::array<U,E> mask{};
                    for(U t=0;t<n;++t) for(U k=0;k<K;++k) {
                        U id=route[t*K+k]; check(id<E,"invalid GPU expert ID"); mask[id]|=1u<<t;
                    }
                    previous={m,j,probs,0,0,gpu.reserve(n*K*H),gpu.reserve(n*K),{},0,0};
                    U outRow=0;
                    gpu.begin(false);
                    for(U e=0;e<(n==1?K:E);++e) {
                        U id=n==1?route[e]:e;
                        U bits=mask[id]; if(!bits) continue;
                        U count=std::popcount(bits), first=std::countr_zero(bits);
                        bool contiguous=(bits>>first)==(1u<<count)-1;
                        size_t x=contiguous?m+first*H*sizeof(float):gpu.reserve(count*H);
                        U slot=previous.count++;
                        unique[slot]=id; previous.jobs[slot]={slot,count,outRow,x,0,staging};
                        for(U t=first,j0=0;t<n;++t) if(bits&(1u<<t)) {
                            if(!contiguous) fastCopy(m+t*H*sizeof(float),x+j0*H*sizeof(float),H);
                            for(U k=0;k<K;++k) if(route[t*K+k]==id) rows[t*K+k]=outRow;
                            ++outRow; ++j0;
                        }
                    }
                    memcpy(gpu.at(previous.rows),rows.data(),n*K*sizeof(U));
                    const std::span<const U> requests(unique.data(),previous.count);
                    ExpertCache::Plan plan;
                    const bool cached=cache && cache->fits(l,requests.size());
                    if(cached) {
                        plan=cache->plan(l,requests);
                        previous.hits=U(plan.hitMask);
                        for(U k=0;k<previous.count;++k) {
                            previous.jobs[k].slot=plan.slots[k]; previous.jobs[k].buffer=plan.target(k);
                        }
                    }
                    if(gpu.profile) { layerRequests[l]+=requests.size(); layerMisses[l]+=cached?plan.count:requests.size(); }
                    if(n>2) gpu.barrier();
                    fastShared(previous,p+"mlp.",n);
                    fastExperts(previous,previous.hits); shared=gpu.submit();
                    if(cached) {
                        reads=cache->load(l,plan,requests);
                        expertBytes+=plan.count*w.expertStride; expertHits+=previous.count-plan.count;
                    } else {
                        auto readStart=Clock::now(); double t=gpu.profile?metalClock():0;
                        auto dst=static_cast<char*>(staging.contents);
                        std::array<U,VerifyWidth*K> order;
                        std::iota(order.begin(),order.end(),0);
                        if(n==1) std::sort(order.begin(),order.begin()+K,[&](U a,U b){return unique[a]<unique[b];});
                        for(U i=0;i<requests.size();++i) {
                            U k=order[i];
                            w.experts.read((l*E+requests[k])*w.expertStride,dst+k*w.expertStride,w.expertStride);
                            expertBytes+=w.expertStride;
                        }
                        if(gpu.profile) gpu.timeline.io.push_back({t,metalClock()});
                        ioSeconds+=elapsed(readStart);
                    }
                    if(trace) {
                        if(l) { tr.layer=l-1; tr.write("hidden",std::span<const float>(gpu.at(snapshot),R)); }
                        tr.layer=l;
                        tr.write("router_ids",std::span<const U>(route.data(),K));
                        tr.write("router_logits",std::span<const float>(gpu.at(logits),E));
                        tr.write("router_weights",std::span<const float>(gpu.at(probs),K));
                        if(l==1) tr.write("ple_conv",std::span<const float>(floats(pleHistory)));
                        if(l%4!=3) {
                            tr.write("gdn_conv",std::span<const float>(floats(convHist[l])));
                            tr.write("gdn_state",std::span<const float>(static_cast<const float*>(deltaState[l].contents),32*128*128));
                        } else if(keys) {
                            tr.write("qsa_selected_0",std::span<const U>(reinterpret_cast<const U*>(gpu.at(keys)),QsaBudget+(pos+1)%4));
                        } else {
                            std::vector<U> selected(pos+1); std::iota(selected.begin(),selected.end(),0);
                            tr.write("qsa_selected_0",selected);
                        }
                    }
                }
                beginRouted();
                auto mixed=fastMixer("model.hyper_connection_mixer",h,0,n).first;
                auto logits=fastLinear("lm_head",mixed,n);
                // The tail buffer includes layer 39's routed experts as well as the head.
                lastHeadDeviceSeconds=waitForRoute();
                if(gpu.profile) {
                    lastIOOverlap=DecodeTimeline::overlap(gpu.timeline.io,gpu.timeline.device);
                    lastSyncExclusive=gpu.timeline.exclusiveSync();
                    check(!gpu.timeline.device.empty() && gpu.timeline.device.front().start>=wallStart &&
                          gpu.timeline.device.back().end<=metalClock(),"Metal and host clocks disagree");
                }
                lastPread=ioSeconds-ioBefore;
                if(mtp) trunkHidden=gpu.get(h,n*R);
                gpu.fastTiming=false; pos+=n;
                if(trace) {
                    tr.layer=L-1; tr.write("hidden",std::span<const float>(gpu.at(h),R));
                    tr.layer=L; tr.write("mixed_hidden",std::span<const float>(gpu.at(mixed),H));
                    tr.write("logits",std::span<const float>(gpu.at(logits),VOCAB));
                }
                return gpu.get(logits,n*VOCAB);
            } catch(...) {
                gpu.discardEncoding();
                // In particular a failed pread must not let GPU work outlive
                // the no-copy resident mapping on the exception path.
                if(shared) [shared waitUntilCompleted];
                if(reads.early) reads.early->join();
                if(reads.tail) reads.tail->join();
                if(early) [early waitUntilCompleted];
                throw;
            }
        }
    }
