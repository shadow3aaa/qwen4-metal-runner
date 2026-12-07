// Disk snapshots are local to the same packed weights and Metal build.
using Digest = std::array<unsigned char,CC_SHA256_DIGEST_LENGTH>;
struct PrefixHeader {
    std::array<char,8> magic;
    U tokens, draft;
    Digest identity;
};
static constexpr std::array<char,8> prefixMagic={'Q','4','P','F','X','0','0','2'};
static constexpr std::array<char,8> prefixHintsMagic={'Q','4','P','F','X','0','0','3'};
static constexpr size_t MaxHintBytes=L*(1+E)*sizeof(uint16_t);
static_assert(sizeof(PrefixHeader)==48);

// The section is in layer order; each uint16 count is followed by ranked IDs.
// Reject the entire section on any malformed layer, independently of KV reuse.
static bool readPrefixHints(std::span<const char> bytes,ExpertHints& out) {
    ExpertHints parsed;
    auto next=[&] {
        uint16_t x; memcpy(&x,bytes.data(),sizeof(x)); bytes=bytes.subspan(sizeof(x)); return x;
    };
    for(auto& layer:parsed) {
        if(bytes.size()<sizeof(uint16_t)) return false;
        U n=next();
        if(n>E || bytes.size()<n*sizeof(uint16_t)) return false;
        std::array<bool,E> seen{};
        for(U i=0;i<n;++i) {
            auto id=next();
            if(id>=E || seen[id]) return false;
            seen[id]=true; layer.push_back(id);
        }
    }
    if(!bytes.empty()) return false;
    out=std::move(parsed); return true;
}

static Digest prefixIdentity(const fs::path& pack,const fs::path& kernels,const fs::path& draft) {
    std::vector<uint64_t> fields;
    auto add=[&](const fs::path& p) {
        struct stat st{};
        check(stat(p.c_str(),&st)==0,"cannot identify "+p.string());
        for(uint64_t f:{uint64_t(st.st_dev),uint64_t(st.st_ino),uint64_t(st.st_size),
                        uint64_t(st.st_mtimespec.tv_sec),uint64_t(st.st_mtimespec.tv_nsec),
                        uint64_t(st.st_ctimespec.tv_sec),uint64_t(st.st_ctimespec.tv_nsec)}) fields.push_back(f);
    };
    add(kernels);
    for(const char* name:{"layout.json","resident.bin","experts.bin","engram.bin"}) add(pack/name);
    if(fs::is_regular_file(pack/"embedding.bin")) add(pack/"embedding.bin");
    if(!draft.empty()) { add(draft/"mtp.json"); add(draft/"mtp.bin"); }
    Digest ret;
    CC_SHA256(fields.data(),CC_LONG(fields.size()*sizeof(fields[0])),ret.data());
    return ret;
}

class PrefixWriter {
    std::string tmp;
    int fd=-1;
    bool replace=false;
    CC_SHA256_CTX hash;
public:
    explicit PrefixWriter(const fs::path& path) {
        // Never replace an unrelated file, including a symlink.
        struct stat st{};
        if(lstat(path.c_str(),&st)==0) {
            check(S_ISREG(st.st_mode),"snapshot destination is not a regular file");
            int in=open(path.c_str(),O_RDONLY|O_NOFOLLOW|O_NONBLOCK);
            std::array<char,8> magic{};
            ssize_t n=in<0?-1:read(in,magic.data(),magic.size());
            if(in>=0) close(in);
            check(n==ssize_t(magic.size()) && (magic==prefixHintsMagic || magic==prefixMagic || magic==std::array<char,8>{'Q','4','P','F','X','0','0','1'}),
                  "refusing to replace a non-snapshot file");
            replace=true;
        } else check(errno==ENOENT,"cannot inspect snapshot destination");
        tmp=path.string()+".XXXXXX";
        fd=mkstemp(tmp.data());
        check(fd>=0,"cannot create snapshot: "+std::string(strerror(errno)));
        CC_SHA256_Init(&hash);
    }
    PrefixWriter(const PrefixWriter&)=delete;
    ~PrefixWriter() { if(fd>=0) close(fd); if(!tmp.empty()) unlink(tmp.c_str()); }
    void put(const void* data,size_t n,bool checksum=true) {
        if(checksum) CC_SHA256_Update(&hash,data,CC_LONG(n));
        auto p=static_cast<const char*>(data);
        while(n) {
            auto k=write(fd,p,n);
            if(k<0 && errno==EINTR) continue;
            check(k>0,"snapshot write: "+std::string(strerror(errno)));
            p+=k; n-=size_t(k);
        }
    }
    void commit(const fs::path& path) {
        Digest digest;
        CC_SHA256_Final(digest.data(),&hash);
        put(digest.data(),digest.size(),false);
        check(fsync(fd)==0 && renameatx_np(AT_FDCWD,tmp.c_str(),AT_FDCWD,path.c_str(),replace?0:RENAME_EXCL)==0,
              "cannot commit snapshot: "+std::string(strerror(errno)));
        tmp.clear();
    }
};
