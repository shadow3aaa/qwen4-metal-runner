// Fixed byte budget, with per-layer slabs by default. Metal and SSD workers
// access disjoint routed slots until the IO event.
using ExpertHints=std::array<std::vector<uint16_t>,L>;
class ExpertCache {
    static constexpr U Workers=8;
    struct Slab {
        id<MTLBuffer> buffer=nil;
        U capacity=0;
        std::array<int,E> slots;
        std::array<int,E> owners;
        std::array<uint64_t,E> used{};
        Slab() { slots.fill(-1); owners.fill(-1); }
    };
    Metal& gpu;
    const File& file;
    const size_t stride;
    std::shared_ptr<std::atomic<bool>> pressure;
    dispatch_source_t pressureWatch=nullptr;
    std::array<Slab,L> slabs;
    static constexpr U SlotsPerPage=64;
    struct GlobalSlot { int key=-1, prev=-1, next=-1; };
    std::vector<GlobalSlot> global;
    std::vector<id<MTLBuffer>> pages;
    std::array<int,L*E> byKey;
    U allocated=0;
    int oldest=-1,newest=-1;
    dispatch_queue_t queue=dispatch_queue_create("qwen4.expert-reads",DISPATCH_QUEUE_CONCURRENT);
    uint64_t age=0, signal=0;
    U ioWorkers=4;
    id<MTLSharedEvent> earlyEvent=nil;
    static void admit(Slab& s,U slot,U id) {
        s.owners[slot]=int(id); s.slots[id]=int(slot);
    }
    void touch(U slot) {
        if(int(slot)==newest) return;
        auto& x=global[slot];
        if(x.prev>=0) global[x.prev].next=x.next;
        else if(oldest==int(slot)) oldest=x.next;
        if(x.next>=0) global[x.next].prev=x.prev;
        x.prev=newest; x.next=-1;
        if(newest>=0) global[newest].next=int(slot);
        else oldest=int(slot);
        newest=int(slot);
    }
public:
    id<MTLSharedEvent> event;
    uint64_t bytes=0;
    struct Plan {
        id<MTLBuffer> buffer=nil;
        std::array<id<MTLBuffer>,BS*K> buffers{};
        std::array<U,BS*K> slots{};
        std::array<U,BS*K> misses{};
        U count=0;
        uint64_t hitMask=0;
        id<MTLBuffer> target(U i) const { return buffer?buffer:buffers[i]; }
    };
    struct Ticket {
        dispatch_group_t group=dispatch_group_create();
        std::atomic<U> remaining{0};
        std::atomic<bool> done{false};
        std::array<std::exception_ptr,Workers> errors{};
        uint64_t value=0;
        uint32_t mask=0;
        id<MTLSharedEvent> ready=nil;
        double start=0,end=0;
        void join() const { dispatch_group_wait(group,DISPATCH_TIME_FOREVER); }
        void verify() const {
            check(done.load(std::memory_order_acquire),"expert event completed before reads");
            for(auto& e:errors) if(e) std::rethrow_exception(e);
        }
    };
    using Read=std::shared_ptr<Ticket>;
    struct Reads { Read early,tail; };

    ExpertCache(Metal& gpu0,const File& f,U mb,bool globalPolicy=false,size_t stride0=STRIDE):gpu(gpu0),file(f),stride(stride0),event(gpu.sharedEvent()) {
        check(event!=nil,"Metal shared events unavailable");
        U slots=std::min(L*E,U(uint64_t(mb)*1000000/stride));
        check(slots>=L*K && slots<=L*E,"expert cache must hold 8..256 experts per layer");
        if(globalPolicy) {
            global.resize(slots); pages.resize((slots+SlotsPerPage-1)/SlotsPerPage); byKey.fill(-1);
        } else for(U l=0;l<L;++l) slabs[l].capacity=slots/L+U(l<slots%L);
        bytes=uint64_t(slots)*stride;
        file.uncached();
        if(mb>6500) {
            pressure=std::make_shared<std::atomic<bool>>(false);
            auto flag=pressure;
            pressureWatch=dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,0,
                DISPATCH_MEMORYPRESSURE_WARN|DISPATCH_MEMORYPRESSURE_CRITICAL,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0));
            check(pressureWatch!=nullptr,"cannot enable memory pressure guard");
            dispatch_source_set_event_handler(pressureWatch,^{ flag->store(true,std::memory_order_relaxed); });
            dispatch_activate(pressureWatch);
        }
    }
    ~ExpertCache() { if(pressureWatch) dispatch_source_cancel(pressureWatch); }
    void checkMemory() const {
        check(!pressure || !pressure->load(std::memory_order_relaxed),"macOS memory pressure: stopping large expert-cache trial");
    }
    void setIO(U workers,bool split) {
        check(workers>=2 && workers<=Workers,"invalid expert IO worker count");
        ioWorkers=workers;
        if(split) { earlyEvent=gpu.sharedEvent(); check(earlyEvent!=nil,"no early expert IO event"); }
        else earlyEvent=nil;
    }
    void preloadAll() {
        check(global.empty() && bytes==L*E*stride && !state().first,"preload requires an empty layered cache that fits every expert");
        for(U l=0;l<L;++l) @autoreleasepool {
            checkMemory();
            auto& s=slabs[l];
            s.buffer=gpu.buffer(E*stride);
            auto dst=static_cast<char*>(s.buffer.contents);
            // Check pressure between modest read extents, rather than doing
            // a single 225+ MiB demand-paged allocation on this path.
            for(U first=0;first<E;first+=16) {
                checkMemory();
                file.read((l*E+first)*stride,dst+first*stride,16*stride);
                for(U id=first;id<first+16;++id) admit(s,id,id);
            }
        }
        checkMemory();
    }
    bool fits(U layer,size_t count) const { return count<=(global.empty()?slabs[layer].capacity:global.size()); }
    U capacity(U layer) const { return slabs[layer].capacity; }
    std::pair<U,uint64_t> state() const {
        if(!global.empty()) return {allocated,age};
        U count=0;
        for(const auto& slab:slabs) for(int id:slab.owners) count+=id>=0;
        return {count,age};
    }
    U seed(U layer,std::span<const uint16_t> ids,const void* data,const std::array<U,E>& sourceSlots) {
        auto& s=slabs[layer];
        auto src=static_cast<const char*>(data);
        U slot=0,count=0;
        for(U id:ids) {
            check(id<E,"invalid expert seed ID");
            if(s.slots[id]>=0) continue;
            while(slot<s.capacity && s.owners[slot]>=0) ++slot;
            if(slot==s.capacity) break;
            check(sourceSlots[id]<E,"expert seed is not staged");
            if(!s.buffer) s.buffer=gpu.buffer(size_t(s.capacity)*stride);
            memcpy(static_cast<char*>(s.buffer.contents)+slot*stride,src+sourceSlots[id]*stride,stride);
            admit(s,slot,id); ++slot; ++count;
        }
        return count;
    }
    struct DirectSeed {
        id<MTLBuffer> buffer=nil;
        std::array<int,E> slots;
        U count=0;
        DirectSeed() { slots.fill(-1); }
    };
    DirectSeed planSeed(U layer,std::span<const uint16_t> ids) {
        check(global.empty(),"direct seed uses the layered cache");
        auto& slab=slabs[layer]; DirectSeed plan;
        U slot=0;
        for(U id:ids) {
            if(slab.slots[id]>=0) continue;
            while(slot<slab.capacity && slab.owners[slot]>=0) ++slot;
            if(slot==slab.capacity) break;
            plan.slots[id]=int(slot++); ++plan.count;
        }
        if(plan.count && !slab.buffer) slab.buffer=gpu.buffer(size_t(slab.capacity)*stride);
        plan.buffer=slab.buffer;
        return plan;
    }
    void commitSeed(U layer,const DirectSeed& plan) {
        auto& s=slabs[layer];
        for(U id=0;id<E;++id) if(plan.slots[id]>=0) {
            U slot=U(plan.slots[id]);
            check(s.slots[id]<0 && s.owners[slot]<0,"direct seed cannot replace an expert");
            admit(s,slot,id);
        }
    }

    struct WarmResult {
        std::array<Slab,L> loaded;
        File::ReadStats reads;
        double seconds=0;
        std::string error;
    };
    // Single worker. Private buffers/metadata until joined; Prefill may run
    // concurrently but must not seed while a warm is in flight.
    std::future<WarmResult> warm(ExpertHints ids,U limit) {
        check(global.empty() && !state().first,"prefix warm requires an empty layered decode cache");
        return std::async(std::launch::async,[this,ids=std::move(ids),limit] {
            @autoreleasepool {
                WarmResult result;
                double start=metalClock();
                try {
                    for(U l=0;l<L;++l) {
                        auto& s=result.loaded[l];
                        s.capacity=slabs[l].capacity;
                        U n=std::min({s.capacity,limit,U(ids[l].size())});
                        if(!n) continue;
                        s.buffer=gpu.buffer(size_t(s.capacity)*stride);
                        auto dst=static_cast<char*>(s.buffer.contents);
                        std::array<U,E> order;
                        std::iota(order.begin(),order.begin()+n,0);
                        std::sort(order.begin(),order.begin()+n,[&](U a,U b) { return ids[l][a]<ids[l][b]; });
                        for(U j=0;j<n;++j) {
                            U slot=order[j],id=ids[l][slot];
                            file.read((l*E+id)*stride,dst+slot*stride,stride,&result.reads);
                            admit(s,slot,id);
                        }
                    }
                } catch(const std::exception& e) { result.error=e.what(); }
                result.seconds=metalClock()-start;
                return result;
            }
        });
    }
    void publishWarm(WarmResult& result) {
        check(!state().first,"decode cache changed during prefix warm");
        for(U l=0;l<L;++l) if(result.loaded[l].buffer) slabs[l]=std::move(result.loaded[l]);
    }
    Plan plan(U layer,std::span<const U> ids) {
        checkMemory();
        check(fits(layer,ids.size()),"expert batch exceeds layer slab");
        if(!global.empty()) {
            Plan result;
            auto place=[&](U i,U slot) {
                U page=slot/SlotsPerPage;
                if(!pages[page]) pages[page]=gpu.buffer(std::min<size_t>(SlotsPerPage,global.size()-size_t(page)*SlotsPerPage)*stride);
                result.buffers[i]=pages[page]; result.slots[i]=slot%SlotsPerPage;
                touch(slot); ++age;
            };
            // Move every hit to MRU before admitting misses. Since the route
            // fits the pool, its entries cannot reach the LRU head this plan.
            for(U i=0;i<ids.size();++i) {
                check(ids[i]<E,"invalid expert ID");
                int slot=byKey[layer*E+ids[i]];
                if(slot<0) continue;
                result.hitMask|=uint64_t(1)<<i; place(i,U(slot));
            }
            for(U i=0;i<ids.size();++i) if(!((result.hitMask>>i)&1)) {
                U slot=allocated<global.size()?allocated++:U(oldest);
                auto& x=global[slot];
                if(x.key>=0) byKey[x.key]=-1;
                x.key=int(layer*E+ids[i]); byKey[x.key]=int(slot);
                place(i,slot); result.misses[result.count++]=i;
            }
            return result;
        }
        auto& s=slabs[layer];
        if(!s.buffer) s.buffer=gpu.buffer(size_t(s.capacity)*stride);
        Plan result; result.buffer=s.buffer;
        // Pin *all* hits before admitting any miss; no layer read can evict
        // another member of the same route. Only this thread mutates metadata.
        std::array<bool,E> pinned{};
        for(U i=0;i<ids.size();++i) {
            U id=ids[i]; check(id<E,"invalid expert ID");
            if(s.slots[id]<0) continue;
            U slot=U(s.slots[id]); pinned[slot]=true; result.slots[i]=slot;
            result.hitMask|=uint64_t(1)<<i; s.used[slot]=++age;
        }
        for(U i=0;i<ids.size();++i) {
            if((result.hitMask>>i)&1) continue;
            U victim=E;
            for(U j=0;j<s.capacity;++j) if(!pinned[j]) {
                if(s.owners[j]<0) { victim=j; break; }
                if(victim==E || s.used[j]<=s.used[victim]) victim=j;
            }
            check(victim<E,"expert slab has no evictable slot");
            if(s.owners[victim]>=0) s.slots[s.owners[victim]]=-1;
            U id=ids[i]; admit(s,victim,id); s.used[victim]=++age;
            pinned[victim]=true; result.slots[i]=victim; result.misses[result.count++]=i;
        }
        return result;
    }
    Reads load(U layer,const Plan& p,std::span<const U> ids) {
        if(!p.count) return {};
        check(ids.size()<=32,"read ticket mask exceeds verifier width");
        // Sort by disk offset, then give each worker a contiguous portion of
        // that list. pread writes directly into the final GPU-visible slot.
        struct Request { U expert,slot,index; id<MTLBuffer> buffer; };
        auto requests=std::make_shared<std::array<Request,BS*K>>();
        for(U i=0;i<p.count;++i) { U j=p.misses[i]; (*requests)[i]={ids[j],p.slots[j],j,p.target(j)}; }
        std::sort(requests->begin(),requests->begin()+p.count,[](const auto& a,const auto& b){return a.expert<b.expert;});
        const uint64_t value=++signal;
        const auto slotBytes=stride;
        const File* source=&file;
        auto launch=[=,this](U begin,U end,U cap,id<MTLSharedEvent> ready) {
        // The asynchronous blocks retain their own backing data; do not
        // capture a reference to the planning frame or the launch closure.
        auto work=requests;
        const auto bytesPerSlot=slotBytes;
        const File* inputFile=source;
        const U inputLayer=layer;
        U workers=std::min(cap,end-begin);
        auto ticket=std::make_shared<Ticket>();
        ticket->remaining=workers;
        ticket->value=value; ticket->ready=ready;
        ticket->start=metalClock();
        for(U i=begin;i<end;++i) ticket->mask|=1u<<(*work)[i].index;
        for(U worker=0;worker<workers;++worker) {
            U from=begin+worker*(end-begin)/workers,to=begin+(worker+1)*(end-begin)/workers;
            dispatch_group_async(ticket->group,queue,^{ @autoreleasepool {
                for(U i=from;i<to;++i) {
                    const auto& r=(*work)[i];
                    auto dst=static_cast<char*>(r.buffer.contents)+r.slot*bytesPerSlot;
                    try { inputFile->read((inputLayer*E+r.expert)*bytesPerSlot,dst,bytesPerSlot); }
                    catch(...) { ticket->errors[worker]=std::current_exception(); memset(dst,0,bytesPerSlot); }
                }
                if(ticket->remaining.fetch_sub(1,std::memory_order_acq_rel)==1) {
                    ticket->end=metalClock();
                    ticket->done.store(true,std::memory_order_release);
                    // Always release the GPU, even on IO failure. The host
                    // checks and rethrows the original error at the next fence.
                    ready.signaledValue=ticket->value;
                }
            }});
        }
        return ticket;
        };
        // Independent events: the second half may finish first and must not
        // accidentally release kernels for the first half's unread slots.
        if(earlyEvent && p.count>=2) {
            U first=p.count/2;
            auto a=launch(0,first,ioWorkers/2,earlyEvent);
            auto b=launch(first,p.count,ioWorkers-ioWorkers/2,event);
            return {a,b};
        }
        return {{},launch(0,p.count,ioWorkers,event)};
    }
};
