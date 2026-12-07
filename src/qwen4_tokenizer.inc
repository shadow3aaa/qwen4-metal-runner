// Qwen4 byte-level BPE for the single-turn text CLI.
class Tokenizer {
    struct Merge { int rank, token; };
    std::unordered_map<std::string,int32_t> vocab;
    std::unordered_map<uint64_t,Merge> merges;
    std::vector<std::string> decoded=std::vector<std::string>(VOCAB);
    std::array<std::string,256> symbols;
    std::array<int,512> bytes;
    std::unordered_map<int,std::string> special;
    NSRegularExpression* regex;

    static uint64_t pair(int a,int b) { return (uint64_t(U(a))<<32)|U(b); }
    void piece(const std::string& text,std::vector<int32_t>& out) const {
        if(text.empty()) return;
        std::string encoded;
        for(unsigned char c:text) encoded+=symbols[c];
        if(auto it=vocab.find(encoded); it!=vocab.end()) { out.push_back(it->second); return; }
        std::vector<int> ids; for(unsigned char c:text) ids.push_back(vocab.at(symbols[c]));
        for (;;) {
            size_t pos=ids.size(); int rank=INT_MAX,token=0;
            for(size_t i=1;i<ids.size();++i) {
                auto m=merges.find(pair(ids[i-1],ids[i]));
                if(m!=merges.end() && m->second.rank<rank) { rank=m->second.rank; token=m->second.token; pos=i; }
            }
            if(pos==ids.size()) break;
            ids[pos-1]=token; ids.erase(ids.begin()+pos);
        }
        out.insert(out.end(),ids.begin(),ids.end());
    }
    void encode(const std::string& text,std::vector<int32_t>& out) const {
        NSString* input=ns(text); check(input!=nil,"prompt is not valid UTF-8");
        NSUInteger offset=0;
        for(NSTextCheckingResult* hit in [regex matchesInString:input options:0 range:NSMakeRange(0,input.length)]) {
            if(hit.range.location>offset) piece(sstr([input substringWithRange:NSMakeRange(offset,hit.range.location-offset)]),out);
            piece(sstr([input substringWithRange:hit.range]),out); offset=NSMaxRange(hit.range);
        }
        if(offset<input.length) piece(sstr([input substringFromIndex:offset]),out);
    }
public:
    explicit Tokenizer(const fs::path& path) {
        auto config=json(path); NSDictionary* model=config[@"model"];
        check([model[@"type"] isEqual:@"BPE"] && [model[@"ignore_merges"] boolValue],"unexpected tokenizer");
        bytes.fill(-1); U next=256;
        for(U i=0;i<256;++i) {
            unichar c=((i>=33 && i<=126)||(i>=161 && i<=172)||(i>=174 && i<=255))?i:next++;
            symbols[i]=sstr([NSString stringWithCharacters:&c length:1]); bytes[c]=i;
        }
        NSDictionary* table=model[@"vocab"]; vocab.reserve(table.count);
        for(NSString* value in table) {
            int id=[table[value] intValue]; check(id>=0 && id<int(VOCAB),"token ID outside vocabulary");
            vocab.emplace(sstr(value),id);
            auto& raw=decoded[id];
            for(NSUInteger i=0;i<value.length;++i) {
                U c=[value characterAtIndex:i]; check(c<bytes.size() && bytes[c]>=0,"non-byte BPE token"); raw.push_back(char(bytes[c]));
            }
        }
        NSArray* entries=model[@"merges"]; merges.reserve(entries.count);
        int rank=0;
        for(NSArray* entry in entries) {
            auto a=sstr(entry[0]),b=sstr(entry[1]);
            merges.emplace(pair(vocab.at(a),vocab.at(b)),Merge{rank++,vocab.at(a+b)});
        }
        for(NSDictionary* a in config[@"added_tokens"]) special[[a[@"id"] intValue]]=sstr(a[@"content"]);
        NSString* pattern=config[@"pre_tokenizer"][@"pretokenizers"][0][@"pattern"][@"Regex"];
        NSError* err=nil; regex=[NSRegularExpression regularExpressionWithPattern:pattern options:0 error:&err];
        check(regex!=nil,"BPE pretokenizer regex: "+sstr(err.localizedDescription));
    }
    std::vector<int32_t> chat(const std::string& prompt) const {
        std::vector<int32_t> ids{248045}; encode("user\n"+prompt,ids); ids.push_back(248046);
        encode("\n",ids); ids.push_back(248045); encode("assistant\n",ids);
        ids.push_back(248068); ids.push_back(248069); return ids;
    }
    std::string text(int id) const {
        if(auto it=special.find(id); it!=special.end()) return it->second;
        return decoded.at(id);
    }
};
