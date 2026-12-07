// Fixed byte budget, with per-layer slabs by default. Metal and SSD workers
// access disjoint routed slots until the IO event.
using ExpertHints=std::array<std::vector<uint16_t>,L>;
class ExpertCache {
    static constexpr U Workers=4;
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
        double start=0,end=0;
        void join() const { dispatch_group_wait(group,DISPATCH_TIME_FOREVER); }
        void verify() const {
            check(done.load(std::memory_order_acquire),"expert event completed before reads");
            for(auto& e:errors) if(e) std::rethrow_exception(e);
        }
    };
    using Read=std::shared_ptr<Ticket>;

    ExpertCache(Metal& gpu0,const File& f,U mb,bool globalPolicy=false):gpu(gpu0),file(f),event(gpu.sharedEvent()) {
        check(event!=nil,"Metal shared events unavailable");
        U slots=U(uint64_t(mb)*1000000/STRIDE);
        check(slots>=L*K && slots<=L*E,"expert cache must hold 8..256 experts per layer");
        if(globalPolicy) {
            global.resize(slots); pages.resize((slots+SlotsPerPage-1)/SlotsPerPage); byKey.fill(-1);
        } else for(U l=0;l<L;++l) slabs[l].capacity=slots/L+U(l<slots%L);
        bytes=uint64_t(slots)*STRIDE;
        file.uncached();
    }
    bool fits(U layer,size_t count) const { return count<=(global.empty()?slabs[layer].capacity:global.size()); }
    U capacity(U layer) const { return slabs[layer].capacity; }
    std::pair<U,uint64_t> state() const {
        if(!global.empty()) return {allocated,age};
        U count=0;
        for(const auto& slab:slabs) for(int id:slab.owners) count+=id>=0;
        return {count,age};
    }
    struct SeedSample { U count=0; double alloc=0,copy=0; };
    U seed(U layer,std::span<const uint16_t> ids,const void* data,const std::array<U,E>& sourceSlots,SeedSample* sample=nullptr) {
        auto& s=slabs[layer];
        auto src=static_cast<const char*>(data);
        U slot=0,count=0;
        double started=metalClock();
        for(U id:ids) {
            check(id<E,"invalid expert seed ID");
            if(s.slots[id]>=0) continue;
            while(slot<s.capacity && s.owners[slot]>=0) ++slot;
            if(slot==s.capacity) break;
            check(sourceSlots[id]<E,"expert seed is not staged");
            if(!s.buffer) {
                double t=metalClock();
                s.buffer=gpu.buffer(size_t(s.capacity)*STRIDE);
                if(sample) sample->alloc+=metalClock()-t;
            }
            memcpy(static_cast<char*>(s.buffer.contents)+slot*STRIDE,src+sourceSlots[id]*STRIDE,STRIDE);
            admit(s,slot,id); ++slot; ++count;
        }
        if(sample) { sample->count=count; sample->copy=metalClock()-started-sample->alloc; }
        return count;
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
                        s.buffer=gpu.buffer(size_t(s.capacity)*STRIDE);
                        auto dst=static_cast<char*>(s.buffer.contents);
                        std::array<U,E> order;
                        std::iota(order.begin(),order.begin()+n,0);
                        std::sort(order.begin(),order.begin()+n,[&](U a,U b) { return ids[l][a]<ids[l][b]; });
                        for(U j=0;j<n;++j) {
                            U slot=order[j],id=ids[l][slot];
                            file.read((l*E+id)*STRIDE,dst+slot*STRIDE,STRIDE,&result.reads);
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
        check(fits(layer,ids.size()),"expert batch exceeds layer slab");
        if(!global.empty()) {
            Plan result;
            auto place=[&](U i,U slot) {
                U page=slot/SlotsPerPage;
                if(!pages[page]) pages[page]=gpu.buffer(std::min<size_t>(SlotsPerPage,global.size()-size_t(page)*SlotsPerPage)*STRIDE);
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
        if(!s.buffer) s.buffer=gpu.buffer(size_t(s.capacity)*STRIDE);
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
    Read load(U layer,const Plan& p,std::span<const U> ids) {
        if(!p.count) return {};
        // Sort by disk offset, then give each worker a contiguous portion of
        // that list. pread writes directly into the final GPU-visible slot.
        struct Request { U expert,slot; id<MTLBuffer> buffer; };
        std::array<Request,BS*K> requests{};
        for(U i=0;i<p.count;++i) { U j=p.misses[i]; requests[i]={ids[j],p.slots[j],p.target(j)}; }
        std::sort(requests.begin(),requests.begin()+p.count,[](const auto& a,const auto& b){return a.expert<b.expert;});
        U workers=std::min(Workers,p.count);
        auto ticket=std::make_shared<Ticket>();
        ticket->remaining=workers;
        ticket->value=++signal;
        ticket->start=metalClock();
        auto ready=event;
        const File* source=&file;
        for(U worker=0;worker<workers;++worker) {
            U from=worker*p.count/workers,to=(worker+1)*p.count/workers;
            dispatch_group_async(ticket->group,queue,^{ @autoreleasepool {
                for(U i=from;i<to;++i) {
                    const auto& r=requests[i];
                    auto dst=static_cast<char*>(r.buffer.contents)+r.slot*STRIDE;
                    try { source->read((layer*E+r.expert)*STRIDE,dst,STRIDE); }
                    catch(...) { ticket->errors[worker]=std::current_exception(); memset(dst,0,STRIDE); }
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
    }
};
