#include "slie/adapter.hpp"
#include "down_variant.hpp"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif

namespace slie {
using namespace std;

Digest sha256(span<const uint8_t> data) {
    Digest result{};
#ifdef __APPLE__
    CC_SHA256_CTX ctx;
    if (!CC_SHA256_Init(&ctx)) throw runtime_error("SHA-256 initialization failed");
    while (!data.empty()) {
        auto n=min<size_t>(data.size(),1U<<26);
        if (!CC_SHA256_Update(&ctx,data.data(),static_cast<CC_LONG>(n)))
            throw runtime_error("SHA-256 update failed");
        data=data.subspan(n);
    }
    if (!CC_SHA256_Final(result.data(),&ctx)) throw runtime_error("SHA-256 finalization failed");
#else
    if (!EVP_Digest(data.data(),data.size(),result.data(),nullptr,EVP_sha256(),nullptr))
        throw runtime_error("SHA-256 failed");
#endif
    return result;
}

static Digest checkpoint_hash(const MappedModel& file) {
#ifdef __linux__
    unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx(EVP_MD_CTX_new(),EVP_MD_CTX_free);
    if (!ctx || !EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr))
        throw runtime_error("SHA-256 initialization failed");
    auto data=file.bytes();
    while (!data.empty()) {
        const auto chunk=data.first(min<size_t>(data.size(),1U<<26));
        if (!EVP_DigestUpdate(ctx.get(),chunk.data(),chunk.size()))
            throw runtime_error("SHA-256 update failed");
        file.release_pages(chunk);
        data=data.subspan(chunk.size());
    }
    Digest result{};
    if (!EVP_DigestFinal_ex(ctx.get(),result.data(),nullptr))
        throw runtime_error("SHA-256 finalization failed");
    return result;
#else
    return sha256(file.bytes());
#endif
}

string hex_digest(const Digest& digest) {
    constexpr char digits[]="0123456789abcdef";
    string result;
    for (auto byte : digest) {
        result+=digits[byte>>4];
        result+=digits[byte&15];
    }
    return result;
}

namespace {
static_assert(endian::native==endian::little && sizeof(float)==4 && numeric_limits<float>::is_iec559);
constexpr string_view magic="SLIEOUT1",positive_magic="SLIEPOS1",multi_magic="SLIEPOS2",signed_magic="SLIESGN1",gate_magic="SLIEGAT1";
constexpr string_view down_magic="SLIEFFN1";
constexpr size_t header=8+4*4+32*3, trailer=32;
constexpr size_t max_bytes=256U<<20;
size_t extent(const Qwen2& model,size_t in,size_t out,size_t rank,bool gated,bool down) {
    const size_t extra=gated ? 8 : 0;
    const auto& c=model.config();
    if (in!=(down ? c.intermediate : c.hidden) || out!=(down ? c.hidden : c.vocab) || !rank ||
        (down && (rank>32 || gated)) ||
        rank>min(in,out) || rank>(max_bytes-header-trailer-extra)/sizeof(float)/(in+out))
        throw invalid_argument("adapter dimensions or size incompatible with model");
    return header+extra+(in+out)*rank*sizeof(float)+trailer;
}

struct File {
    int fd;
    ~File() { if (fd>=0) close(fd); }
};
[[noreturn]] void io_error(const char* operation) { throw system_error(errno,generic_category(),operation); }

void publish(const filesystem::path& path,span<const uint8_t> bytes) {
    string tmp=(path.parent_path()/".slie-adapter-XXXXXX").string();
    File file{mkstemp(tmp.data())};
    if (file.fd<0) io_error("create adapter temporary file");
    struct Remove { const char* name; ~Remove(){unlink(name);} } cleanup{tmp.c_str()};
    while (!bytes.empty()) {
        auto n=write(file.fd,bytes.data(),bytes.size());
        if (n<0 && errno==EINTR) continue;
        if (n<=0) io_error("write adapter");
        bytes=bytes.subspan(size_t(n));
    }
    if (fsync(file.fd)) io_error("sync adapter");
    // Atomic create-only publication on the same filesystem. No overwrite or symlink traversal.
    if (link(tmp.c_str(),path.c_str())) io_error("create new adapter");
}

vector<uint8_t> read_file(const filesystem::path& path) {
    File file{open(path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW|O_NONBLOCK)};
    if (file.fd<0) io_error("open adapter");
    struct stat info{};
    if (fstat(file.fd,&info)) io_error("stat adapter");
    if (!S_ISREG(info.st_mode) || info.st_size<off_t(header+trailer) || info.st_size>off_t(max_bytes))
        throw runtime_error("invalid adapter file size or type");
    vector<uint8_t> bytes(static_cast<size_t>(info.st_size));
    size_t offset=0;
    while (offset<bytes.size()) {
        auto n=read(file.fd,bytes.data()+offset,bytes.size()-offset);
        if (n<0 && errno==EINTR) continue;
        if (n<0) io_error("read adapter");
        if (!n) throw runtime_error("truncated adapter");
        offset+=size_t(n);
    }
    return bytes;
}
}

OutputAdapter::OutputAdapter(const Qwen2& m,LoRA head,Digest id,Digest recipe,Digest parent,Digest checkpoint)
    : model_(&m),head_(std::move(head)),id_(id),recipe_(recipe),parent_(parent),checkpoint_(checkpoint) {}

namespace {
Digest save_adapter(const Qwen2& model,const filesystem::path& path,
                    const LoRA& head,Digest recipe,Digest parent,bool down,
                    const FinalDownAdapter* variant=nullptr) {
    if (down && (head.rectified() || head.alpha()!=float(head.rank())))
        throw invalid_argument("expected linear unit-scale final FFN adapter");
    vector<uint8_t> bytes(extent(model,head.input(),head.output(),head.rank(),head.gate().has_value(),down));
    size_t offset=0;
    auto put=[&](const void* data,size_t size) {
        memcpy(bytes.data()+offset,data,size);
        offset+=size;
    };
    auto tag=down ? down_magic : head.gate() ? gate_magic : head.signed_margin() ? signed_magic : head.positive_margin() ? (head.rank()==1 ? positive_magic : multi_magic) : magic;
    put(tag.data(),tag.size());
    for (auto x : {uint32_t(head.input()),uint32_t(head.output()),uint32_t(head.rank()),
                   bit_cast<uint32_t>(head.alpha())}) put(&x,4);
    const auto checkpoint=variant ? variant->checkpoint() : checkpoint_hash(model.file());
    for (auto d : {checkpoint,recipe,parent}) put(d.data(),d.size());
    for (const auto* v : {&head.weights().a,&head.weights().b}) put(v->data(),v->size()*sizeof(float));
    if (head.gate()) {
        put(&head.gate()->token,4);
        put(&head.gate()->minimum,4);
    }
    auto id=sha256(span(bytes).first(offset));
    put(id.data(),id.size());
    publish(path,bytes);
    if (variant && read_file(path)!=bytes)
        throw runtime_error("scaled variant readback mismatch");
    return id;
}

struct Decoded {
    LoRA factors;
    Digest id,recipe,parent,checkpoint;
};
Decoded load_adapter(const Qwen2& model,const filesystem::path& path,bool down) {
    auto bytes=read_file(path);
    const bool multi=!memcmp(bytes.data(),multi_magic.data(),multi_magic.size());
    const bool positive=multi || !memcmp(bytes.data(),positive_magic.data(),positive_magic.size());
    const bool gated=!memcmp(bytes.data(),gate_magic.data(),gate_magic.size());
    const bool signed_head=gated || !memcmp(bytes.data(),signed_magic.data(),signed_magic.size());
    if (down ? memcmp(bytes.data(),down_magic.data(),down_magic.size())!=0 :
            (!signed_head && !positive && memcmp(bytes.data(),magic.data(),magic.size())))
        throw runtime_error("unsupported adapter format");
    auto u32=[&](size_t offset){uint32_t x; memcpy(&x,bytes.data()+offset,4); return x;};
    size_t in=u32(8),out=u32(12),rank=u32(16);
    if (positive && multi!=(rank>1)) throw runtime_error("positive margin format rank mismatch");
    float alpha=bit_cast<float>(u32(20));
    if (bytes.size()!=extent(model,in,out,rank,gated,down)) throw runtime_error("wrong adapter extent");
    if (down && alpha!=float(rank)) throw runtime_error("invalid final FFN scale");
    auto digest=[&](size_t offset){Digest d; memcpy(d.data(),bytes.data()+offset,d.size()); return d;};
    auto id=digest(bytes.size()-trailer);
    if (sha256(span(bytes).first(bytes.size()-trailer))!=id) throw runtime_error("adapter checksum mismatch");
    if (checkpoint_hash(model.file())!=digest(24)) throw runtime_error("adapter checkpoint mismatch");
    LoRA::Factors factors{vector<float>(in*rank),vector<float>(out*rank)};
    memcpy(factors.a.data(),bytes.data()+header,in*rank*4);
    memcpy(factors.b.data(),bytes.data()+header+in*rank*4,out*rank*4);
    optional<LoRA::Gate> gate;
    if (gated) gate=LoRA::Gate{u32(bytes.size()-trailer-8),bit_cast<float>(u32(bytes.size()-trailer-4))};
    auto mode=signed_head ? LoRA::Mode::SignedMargin : positive ? LoRA::Mode::PositiveMargin : LoRA::Mode::Linear;
    LoRA head(in,out,rank,alpha,std::move(factors),mode,gate);
    return {std::move(head),id,digest(56),digest(88),digest(24)};
}
}

Digest offline::write_variant(const FinalDownAdapter& source,const filesystem::path& path,
                              const LoRA& factors,Digest recipe) {
    if (factors.rank()!=source.down().rank())
        throw invalid_argument("scaled variant rank mismatch");
    return save_adapter(source.model(),path,factors,recipe,source.parent(),true,&source);
}

FinalDownAdapter::FinalDownAdapter(const Qwen2& model,LoRA down,Digest id,Digest recipe,Digest parent,Digest checkpoint)
    : model_(&model),down_(std::move(down)),id_(id),recipe_(recipe),parent_(parent),checkpoint_(checkpoint) {}

Digest OutputAdapter::save(const Qwen2& model,const filesystem::path& path,
                           const LoRA& factors,Digest recipe,Digest parent) {
    return save_adapter(model,path,factors,recipe,parent,false);
}

OutputAdapter::Ptr OutputAdapter::load(const Qwen2& model,const filesystem::path& path) {
    auto a=load_adapter(model,path,false);
    return Ptr(new OutputAdapter(model,std::move(a.factors),a.id,a.recipe,a.parent,a.checkpoint));
}

Digest FinalDownAdapter::save(const Qwen2& model,const filesystem::path& path,
                           const LoRA& factors,Digest recipe,Digest parent) {
    return save_adapter(model,path,factors,recipe,parent,true);
}

FinalDownAdapter::Ptr FinalDownAdapter::load(const Qwen2& model,const filesystem::path& path) {
    auto a=load_adapter(model,path,true);
    return Ptr(new FinalDownAdapter(model,std::move(a.factors),a.id,a.recipe,a.parent,a.checkpoint));
}
}
