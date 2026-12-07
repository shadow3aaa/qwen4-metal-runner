// Native, single-layer draft pack. The token embedding and LM head are shared
// with the target; all layer-40 weights are separate from its resident mmap.
class MtpPack {
    NSDictionary* manifest;
    File file;
    Mapping image;
    id<MTLBuffer> buffer;
    NSDictionary* entry(const std::string& name) const {
        NSDictionary* d=manifest[@"tensors"][ns("blk.40."+name)];
        check(d!=nil,"missing MTP tensor: "+name); return d;
    }
    static size_t offset(NSDictionary* d,NSString* key) {
        check(d[key]!=nil,"missing MTP tensor offset"); return [d[key] unsignedLongLongValue];
    }
    void bounds(size_t off,size_t n) const { check(off<=image.size && n<=image.size-off,"MTP tensor outside mtp.bin"); }
public:
    MtpPack(const fs::path& dir,Metal& gpu):manifest(json(dir/"mtp.json")),
        file(dir/"mtp.bin",[manifest[@"bytes"] unsignedLongLongValue]),
        image(file,[manifest[@"bytes"] unsignedLongLongValue]) {
        check([manifest[@"format"] isEqual:@"qwen4-mtp-affine-v1"] && [manifest[@"shared_embedding_and_head"] boolValue],"unsupported MTP pack");
        check(image.size%PAGE==0 && image.size<=gpu.maxBuffer(),"MTP pack exceeds Metal mapping limit");
        buffer=gpu.mapped(image.data,image.size);
    }
    Weights::Projection project(const std::string& name,U expert=0) const {
        auto d=entry(name); NSArray* shape=d[@"shape"];
        check(shape.count>=1 && shape.count<=3,"MTP projection shape");
        U in=[shape.lastObject unsignedIntValue];
        U out=shape.count==1?1:[shape[shape.count-2] unsignedIntValue];
        U bits=[d[@"bits"] unsignedIntValue];
        check((bits==0 || bits==4 || bits==8) && in && out && (shape.count==3 ? expert<[shape[0] unsignedIntValue]:!expert),"MTP projection format");
        size_t count=size_t(in)*out, stride=count*(bits?bits:16)/8, w=offset(d,@"weight")+expert*stride,s=w,b=w;
        bounds(w,stride);
        if(bits) {
            check(in%64==0 && [d[@"group_size"] unsignedIntValue]==64,"MTP group geometry");
            size_t groups=count/64*2;
            s=offset(d,@"scales")+expert*groups; b=offset(d,@"biases")+expert*groups;
            bounds(s,groups); bounds(b,groups);
        }
        return {buffer,{w,s,b,in,out,bits}};
    }
    V gain(const std::string& name,U n) const {
        auto p=project(name);
        check(!p.mat.bits && p.mat.in==n && p.mat.out==1,"MTP norm shape");
        auto a=reinterpret_cast<const uint16_t*>(image.data+p.mat.w);
        V out(n); std::transform(a,a+n,out.begin(),b16); return out;
    }
};
