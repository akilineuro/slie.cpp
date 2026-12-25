#include "slie/merge.hpp"
#include "projection_edit.hpp"
#include "parallel.hpp"
#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstring>
#include <istream>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unistd.h>

namespace slie {
namespace {
using namespace std;
using U=uint64_t;
static_assert(endian::native==endian::little && sizeof(float)==4 && numeric_limits<float>::is_iec559);

[[noreturn]] void failure(const char* operation) {
    throw system_error(errno,generic_category(),operation);
}

struct Writer {
    string path;
    int fd;
    U length=0;
    explicit Writer(const filesystem::path& target)
        : path((target.parent_path()/".slie-merge-XXXXXX").string()),fd(mkstemp(path.data())) {
        if (fd<0) failure("create temporary GGUF");
    }
    Writer(const Writer&)=delete;
    ~Writer(){ close(fd); unlink(path.c_str()); }
    void write_bytes(const void* data, size_t size) {
        auto bytes=static_cast<const uint8_t*>(data);
        while (size) {
            auto n=write(fd,bytes,min<size_t>(size,16U<<20));
            if (n<0 && errno==EINTR) continue;
            if (n<=0) failure("write GGUF");
            bytes+=n;
            size-=size_t(n);
            length+=U(n);
        }
    }
    void u32(uint32_t value) {write_bytes(&value,4);}
    void u64(U value) {write_bytes(&value,8);}
    void text(string_view value) {u64(value.size()); write_bytes(value.data(),value.size());}
    void align(U alignment) {
        static constexpr uint8_t zeros[4096]{};
        auto n=(alignment-length%alignment)%alignment;
        while (n) {
            auto piece=min<U>(n,sizeof(zeros));
            write_bytes(zeros,piece);
            n-=piece;
        }
    }
};

struct Entry {
    const Tensor* source;
    string name;
    uint32_t kind;
    U offset;
    bool update,copy;
};

U checked_product(U a,U b) {
    if (a && b>numeric_limits<U>::max()/a) throw overflow_error("export size overflow");
    return a*b;
}

bool is_projection(string_view name, uint32_t layers) {
    if (!name.starts_with("blk.")) return false;
    name.remove_prefix(4);
    const auto dot=name.find('.');
    if (dot==string_view::npos) return false;
    uint32_t layer{};
    const auto result=from_chars(name.data(),name.data()+dot,layer);
    if (result.ec!=errc{} || result.ptr!=name.data()+dot || layer>=layers ||
        name.substr(0,dot)!=to_string(layer)) return false;
    name.remove_prefix(dot+1);
    for (auto part:{"attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight",
                    "ffn_up.weight","ffn_gate.weight","ffn_down.weight"})
        if (name==part) return true;
    return false;
}

bool partial_q8(ExportFormat format) {
    return format==ExportFormat::HeadQ8 || format==ExportFormat::DownQ8;
}

vector<Entry> layout(const Qwen2& model,ExportFormat format,string_view target) {
    if (target=="output.weight" && format==ExportFormat::DownQ8)
        throw invalid_argument("down-q8 requires a final down adapter");
    if (target!="output.weight" && format==ExportFormat::HeadQ8)
        throw invalid_argument("head-q8 requires an output adapter");
    if (format!=ExportFormat::Mixed && format!=ExportFormat::F32 && format!=ExportFormat::Q8_0 &&
        !partial_q8(format))
        throw invalid_argument("unknown GGUF export format");
    const auto& meta=model.file().model();
    if (meta.alignment>1U<<20) throw invalid_argument("excessive GGUF export alignment");
    vector<Entry> entries;
    U offset=0;
    auto add=[&](const Tensor& source,string name) {
        bool head=name=="output.weight";
        bool update=name==target;
        bool copy=!update && (format==ExportFormat::Mixed || partial_q8(format));
        // Qwen validation resolves the rank of every tensor. Ignore padded unit axes.
        bool matrix=head || source.name=="token_embd.weight" || source.name.ends_with("_q.weight") ||
                    source.name.ends_with("_k.weight") || source.name.ends_with("_v.weight") ||
                    source.name.ends_with("_output.weight") || source.name.ends_with("_up.weight") ||
                    source.name.ends_with("_gate.weight") || source.name.ends_with("_down.weight");
        bool quantize=(format==ExportFormat::Q8_0 && matrix) || (partial_q8(format) && update);
        uint32_t kind=copy ? source.kind : (quantize ? 8U : 0U);
        if (kind==8 && source.shape.front()%32) throw invalid_argument("Q8_0 requires rows divisible by 32");
        entries.push_back({&source,std::move(name),kind,offset,update,copy});
        U bytes=copy ? source.bytes : (kind==8 ? checked_product(source.elements/32,34)
                                              : checked_product(source.elements,4));
        if (offset>numeric_limits<U>::max()-meta.alignment ||
            bytes>numeric_limits<U>::max()-meta.alignment-offset)
            throw overflow_error("GGUF export exceeds address space");
        offset+=bytes;
        offset+=(meta.alignment-offset%meta.alignment)%meta.alignment;
    };
    for (const auto& t : meta.tensors) add(t,t.name);
    // Materialize a separate output tensor for tied models. Never alter their input embeddings.
    if (target=="output.weight" && model.config().tied_output) add(model.file().tensor("token_embd.weight"),"output.weight");
    return entries;
}

template<class Adapter>
void header(Writer& out,const Qwen2& model,const Adapter& adapter,string_view target,
            const vector<Entry>& entries,ExportFormat format) {
    const auto& meta=model.file().model();
    const bool whole=format==ExportFormat::F32 || format==ExportFormat::Q8_0;
    const bool quantized=partial_q8(format) || format==ExportFormat::Q8_0;
    vector<MetadataRange> retained;
    for (const auto& item : meta.entries) {
        if (item.key.starts_with("split.")) throw invalid_argument("split GGUF export unsupported");
        if (item.key.starts_with("slie.merge.")) continue;
        if (whole && (item.key=="general.file_type" || item.key.starts_with("quantize.imatrix."))) continue;
        if ((whole || quantized) && item.key=="general.quantization_version") continue;
        retained.push_back(item);
    }
    const auto count=retained.size()+4+size_t(target!="output.weight")+size_t(whole)+size_t(quantized);
    if (count>65536 || entries.size()>1000000) throw length_error("GGUF directory limit exceeded");
    out.u32(0x46554747); out.u32(3);
    out.u64(entries.size()); out.u64(count);
    auto data=model.file().bytes();
    for (const auto& item : retained) out.write_bytes(data.data()+item.start,item.bytes);
    if (whole) {
        out.text("general.file_type"); out.u32(4); out.u32(format==ExportFormat::F32 ? 0U : 7U);
    }
    if (quantized) {
        out.text("general.quantization_version"); out.u32(4); out.u32(2);
    }
    auto field=[&](string_view name,string_view value){out.text(name);out.u32(8);out.text(value);};
    if (target!="output.weight") field("slie.merge.tensor",target);
    field("slie.merge.base_sha256",hex_digest(sha256(data)));
    field("slie.merge.adapter_id",hex_digest(adapter.id()));
    field("slie.merge.parent_id",hex_digest(adapter.parent()));
    field("slie.merge.format",format==ExportFormat::Mixed ? "mixed" :
                              format==ExportFormat::F32 ? "f32" :
                              format==ExportFormat::HeadQ8 ? "head-q8" :
                              format==ExportFormat::DownQ8 ? "down-q8" : "q8_0");
    for (const auto& e : entries) {
        out.text(e.name);
        out.u32(uint32_t(e.source->shape.size()));
        for (auto dim : e.source->shape) out.u64(dim);
        out.u32(e.kind); out.u64(e.offset);
    }
    out.align(meta.alignment);
}

// Nonnegative finite binary32 to binary16, round to nearest with ties to even.
uint16_t scale16(float x) {
    if (!(x>=0 && x<65520.f)) throw overflow_error("Q8_0 scale exceeds binary16 range");
    if (x<0x1p-14f) return uint16_t(nearbyint(ldexp(x,24)));
    auto bits=bit_cast<uint32_t>(x);
    return uint16_t(((bits+0xfffU+((bits>>13)&1U))>>13)-0x1c000U);
}

void pack(const float* values,uint8_t* dest) {
    float peak=0;
    for (int i=0;i<32;++i) peak=max(peak,abs(values[i]));
    float scale=peak/127.f;
    auto encoded=scale16(scale);
    if (!encoded && peak>0) throw underflow_error("Q8_0 scale rounded to zero");
    dest[0]=uint8_t(encoded); dest[1]=uint8_t(encoded>>8);
    for (int i=0;i<32;++i) {
        auto v=scale==0 ? 0.f : clamp(round(values[i]/scale),-127.f,127.f);
        dest[2+i]=bit_cast<uint8_t>(int8_t(v));
    }
}

void emit(Writer& out,const Qwen2& model,const LoRA& delta_layer,const Entry& entry) {
    auto& t=*entry.source;
    if (entry.copy) {
        auto data=model.file().raw(t.name);
        out.write_bytes(data.data(),data.size());
        return;
    }
    const size_t width=t.shape.front(), rows=t.elements/width;
    const size_t chunk=max<size_t>(1,(1U<<20)/width);
    const size_t stride=entry.kind==8 ? width/32*34 : width*4;
    const auto& weights=delta_layer.weights();
    const double scale=double(delta_layer.alpha())/double(delta_layer.rank());
    vector<float> values(min(chunk,rows)*width);
    vector<uint8_t> packed(entry.kind==8 ? min(chunk,rows)*stride : 0);
    for (size_t start=0;start<rows;) {
        auto n=min(rows-start,chunk);
        model.file().decode(t.name,start*width,span(values).first(n*width));
        cpu::parallel_rows(n,[&](size_t begin,size_t end){
            for (auto row=begin;row<end;++row) {
                auto x=values.data()+row*width;
                for (size_t j=0;j<width;++j) {
                    if (entry.update) {
                        double delta=0;
                        for (size_t r=0;r<delta_layer.rank();++r)
                            delta+=double(weights.b[(start+row)*delta_layer.rank()+r])*weights.a[r*width+j];
                        const double updated=double(x[j])+scale*delta;
                        if (!(abs(updated)<=numeric_limits<float>::max()))
                            throw domain_error("merged tensor exceeds FP32 range");
                        x[j]=float(updated);
                    }
                    if (!isfinite(x[j])) throw domain_error("nonfinite tensor in export");
                }
                if (entry.kind==8)
                    for (size_t j=0;j<width;j+=32) pack(x+j,packed.data()+row*stride+j/32*34);
            }
        });
        if (entry.kind==8) out.write_bytes(packed.data(),stride*n);
        else out.write_bytes(values.data(),stride*n);
        start+=n;
    }
}

template<class Adapter>
Digest merge_impl(const Qwen2& model,const Adapter& adapter,const LoRA& layer,string_view target,
                  const filesystem::path& destination,ExportFormat format) {
    if (layer.rectified()) throw invalid_argument("cannot merge nonlinear correction into a linear tensor");
    if (&model!=&adapter.model()) throw invalid_argument("wrong adapter model instance");
    const auto& t=model.file().tensor(target=="output.weight" && model.config().tied_output
                                      ? "token_embd.weight" : target);
    if (t.shape.front()!=layer.input() || t.elements/t.shape.front()!=layer.output())
        throw invalid_argument("adapter target shape mismatch");
    if (filesystem::exists(destination)) throw invalid_argument("destination already exists");
    auto entries=layout(model,format,target);
    Writer out(destination);
    header(out,model,adapter,target,entries,format);
    auto start=out.length;
    for (const auto& e : entries) {
        if (out.length-start!=e.offset) throw runtime_error("incorrect tensor alignment");
        emit(out,model,layer,e);
        out.align(model.file().model().alignment);
    }
    if (fsync(out.fd)) failure("sync GGUF");
    Qwen2 check(out.path);
    const bool down=target!="output.weight";
    if (check.config().tied_output!=(down && model.config().tied_output) ||
        (down && check.file().model().metadata.at("slie.merge.tensor")!=target) || check.file().model().file_bytes!=out.length ||
        check.file().model().metadata.at("slie.merge.adapter_id")!=hex_digest(adapter.id()))
        throw runtime_error("export validation failed");
    auto digest=sha256(check.file().bytes());
    if (link(out.path.c_str(),destination.c_str())) failure("create new GGUF");
    return digest;
}
}

Digest merge_gguf(const Qwen2& model,const OutputAdapter& adapter,
                  const filesystem::path& destination,ExportFormat format) {
    return merge_impl(model,adapter,adapter.head(),"output.weight",destination,format);
}

Digest merge_gguf(const Qwen2& model,const FinalDownAdapter& adapter,
                  const filesystem::path& destination,ExportFormat format) {
    auto target="blk."+to_string(model.config().layers-1)+".ffn_down.weight";
    return merge_impl(model,adapter,adapter.down(),target,destination,format);
}
}

namespace slie {
Digest merge_attention_pair(const Qwen2& model,span<const float> factors,const filesystem::path& dest) {
    const size_t n=model.config().hidden;
    if (model.config().layers<=16 || factors.size()!=4*n || n>8192 || filesystem::exists(dest))
        throw invalid_argument("invalid attention pair or destination");
    for (float v:factors) if (!isfinite(v)) throw invalid_argument("nonfinite factors");
    map<string,vector<float>> edits;
    for (size_t layer=0;layer<2;++layer) {
        auto& delta=edits["blk."+to_string(15+layer)+".attn_output.weight"];
        delta.resize(n*n);
        auto a=factors.subspan(layer*2*n,2*n);
        for (size_t i=0;i<n;++i) for (size_t j=0;j<n;++j)
            delta[i*n+j]=a[n+i]*a[j];
    }
    return merge_attention_deltas(model,edits,dest);
}

Digest merge_attention_deltas(const Qwen2& model,const map<string,vector<float>>& edits,
                              const filesystem::path& dest) {
    for (const auto& [name,delta]:edits)
        if (name.find(".attn_")==string::npos) throw invalid_argument("expected attention tensor");
    return merge_internal_deltas(model,edits,dest);
}

void materialize_projection(const Qwen2& model, string_view name, span<const float> delta,
                            vector<float>& matrix) {
    const auto& t=model.file().tensor(name);
    if (!is_projection(name,model.config().layers) || !t.fits_rank(2) || t.elements!=delta.size())
        throw invalid_argument("invalid internal tensor");
    matrix.resize(delta.size());
    model.file().decode(name,0,matrix);
    for (size_t i=0;i<matrix.size();++i) {
        if (delta[i]!=0) matrix[i]+=delta[i];
        if (!isfinite(matrix[i])) throw overflow_error("internal update");
    }
}

Digest merge_internal_deltas(const Qwen2& model,const map<string,vector<float>>& edits,
                             const filesystem::path& dest) {
    const auto& file=model.file();
    const auto& meta=file.model();
    if (edits.empty() || filesystem::exists(dest)) throw invalid_argument("missing edits or destination exists");
    for (auto& [name,delta]:edits) {
        const auto& t=file.tensor(name);
        if (!is_projection(name,model.config().layers) || !t.fits_rank(2) || t.elements!=delta.size())
            throw invalid_argument("invalid internal tensor");
    }
    auto entries=layout(model,ExportFormat::Mixed,edits.begin()->first);
    Writer out(dest);
    // Keep all original metadata. Provenance is recorded in the experiment manifest.
    out.u32(0x46554747); out.u32(3); out.u64(entries.size()); out.u64(meta.entries.size());
    for (auto& e:meta.entries) {
        if (e.key.starts_with("split.") || e.key.starts_with("slie.merge."))
            throw invalid_argument("expected single base GGUF");
        out.write_bytes(file.bytes().data()+e.start,e.bytes);
    }
    U offset=0;
    for (auto& e:entries) {
        const auto& t=*e.source;
        e.copy=!edits.contains(t.name);
        out.text(t.name); out.u32(uint32_t(t.shape.size()));
        for (auto dim:t.shape) out.u64(dim);
        out.u32(e.copy ? t.kind : 0);
        out.u64(offset);
        offset+=e.copy ? t.bytes : checked_product(t.elements,sizeof(float));
        offset+=(meta.alignment-offset%meta.alignment)%meta.alignment;
    }
    out.align(meta.alignment);
    vector<float> matrix;
    for (auto& e:entries) {
        if (e.copy) {
            auto bytes=file.raw(e.name);
            out.write_bytes(bytes.data(),bytes.size());
        } else {
            const auto& delta=edits.at(e.name);
            materialize_projection(model,e.name,delta,matrix);
            out.write_bytes(matrix.data(),matrix.size()*sizeof(float));
        }
        out.align(meta.alignment);
    }
    if (fsync(out.fd)) failure("sync attention GGUF");
    Qwen2 check(out.path);
    for (auto& e:entries) if (e.copy && !ranges::equal(file.raw(e.name),check.file().raw(e.name)))
        throw runtime_error("unexpected tensor change");
    for (const auto& [name,delta]:edits) {
        matrix.resize(delta.size());
        file.decode(name,0,matrix);
        auto raw=check.file().raw(name);
        if (raw.size()!=delta.size()*sizeof(float)) throw runtime_error("invalid merged shape");
        for (size_t j=0;j<delta.size();++j)
            if (delta[j]!=0) matrix[j]+=delta[j];
        if (memcmp(raw.data(),matrix.data(),raw.size())) throw runtime_error("internal edit audit failed");
    }
    auto digest=sha256(check.file().bytes());
    if (link(out.path.c_str(),dest.c_str())) failure("create internal GGUF");
    return digest;
}
// Offline only. Preserve the complete GGUF layout, including padding and metadata.
Digest export_f32_projections(const MappedModel& file, const string& parent,
                              span<const ProjectionEdit> edits, const filesystem::path& dest) {
    const auto config=validate_dense_analysis(file.model());
    if (edits.empty() || edits.size()>(1u<<20) || filesystem::exists(dest))
        throw invalid_argument("invalid edit count or existing output");
    for (const auto& t:file.model().tensors) {
        if (t.kind!=0 || t.bytes!=checked_product(t.elements,4))
            throw invalid_argument("offline export requires F32 storage");
        const auto raw=file.raw(t.name);
        for (size_t i=0;i<raw.size();i+=4) {
            float v;
            memcpy(&v,raw.data()+i,4);
            if (!isfinite(v)) throw invalid_argument("non-finite source weight");
        }
    }
    const auto bytes=file.bytes();
    if (hex_digest(sha256(bytes))!=parent) throw invalid_argument("wrong parent digest");
    map<U,float> changes;
    for (const auto& edit:edits) {
        const auto& t=file.tensor(edit.name);
        if (!is_projection(t.name,config.layers) || !t.fits_rank(2) ||
            edit.index>=t.elements || !isfinite(edit.delta))
            throw invalid_argument("invalid projection coordinate");
        const U pos=t.offset+edit.index*4;
        float before;
        memcpy(&before,bytes.data()+pos,4);
        const float after=before+edit.delta;
        if (!isfinite(after) || before==after || !changes.emplace(pos,after).second)
            throw invalid_argument("duplicate or ineffective projection update");
    }
    Writer out(dest);
    U cursor=0;
    for (auto [pos,value]:changes) {
        out.write_bytes(bytes.data()+cursor,pos-cursor);
        out.write_bytes(&value,4);
        cursor=pos+4;
    }
    out.write_bytes(bytes.data()+cursor,bytes.size()-cursor);
    if (fsync(out.fd)) failure("sync offline GGUF");
    MappedModel check(out.path);
    validate_dense_analysis(check.model());
    const auto result=check.bytes();
    if (result.size()!=bytes.size()) throw runtime_error("offline export length mismatch");
    cursor=0;
    for (auto [pos,value]:changes) {
        if (memcmp(result.data()+cursor,bytes.data()+cursor,pos-cursor) ||
            memcmp(result.data()+pos,&value,4)) throw runtime_error("offline export audit failed");
        cursor=pos+4;
    }
    if (memcmp(result.data()+cursor,bytes.data()+cursor,bytes.size()-cursor) ||
        hex_digest(sha256(bytes))!=parent) throw runtime_error("offline export source changed");
    const auto digest=sha256(result);
    if (link(out.path.c_str(),dest.c_str())) failure("create offline GGUF");
    return digest;
}

// Add only complete GGML blocks. No original row is decoded or requantized.
Digest expand_ffn(const MappedModel& file,const string& parent,uint32_t extra,
                  U expected_bytes,const filesystem::path& dest,istream* slices) {
    const auto& meta=file.model();
    const auto cfg=validate_dense_analysis(meta);
    if (!extra || extra>UINT32_MAX-cfg.intermediate || meta.alignment>(1U<<20) ||
        filesystem::exists(dest)) throw invalid_argument("invalid expansion or existing destination");
    const auto total=cfg.intermediate+extra;
    const auto key=meta.metadata.at("general.architecture")+".feed_forward_length";
    const auto source=file.bytes();
    if (hex_digest(sha256(source))!=parent) throw invalid_argument("wrong parent digest");
    uint32_t active=0;
    auto read_exact=[&](void* data,size_t count) {
        if (count>size_t(numeric_limits<streamsize>::max()) ||
            !slices->read(static_cast<char*>(data),streamsize(count)))
            throw invalid_argument("incomplete FFN slice stream");
    };
    auto expect=[&](const string& text) {
        string actual(text.size(), ' ');
        read_exact(actual.data(),actual.size());
        if (actual!=text) throw invalid_argument("wrong FFN slice binding");
    };
    if (slices) {
        if (cfg.family!=DenseFamily::Qwen2) throw invalid_argument("unsupported FFN edit architecture");
        expect("SLIE_FFN_V1 "+parent+" "+to_string(extra)+"\n");
        read_exact(&active,sizeof(active));
        if (!active || active>extra) throw invalid_argument("invalid active width");
    }
    struct Region {
        const Tensor* tensor;
        U offset, chunks, original, padding;
        vector<U> shape;
        Digest decoded{};
    };
    vector<Region> regions;
    U offset=0, growth=0, changed=0;
    auto add=[](U& value,U delta) {
        if (delta>numeric_limits<U>::max()-value) throw overflow_error("expanded GGUF too large");
        value+=delta;
    };
    for (const auto& t:meta.tensors) {
        Region r{&t,offset,1,t.bytes,0,t.shape};
        const bool down=t.name.ends_with(".ffn_down.weight");
        if (down || t.name.ends_with(".ffn_gate.weight") || t.name.ends_with(".ffn_up.weight")) {
            if (!is_projection(t.name,cfg.layers) || !t.fits_rank(2))
                throw invalid_argument("unexpected projection");
            if (t.type!="F32" && t.type!="F16" && t.type!="BF16" &&
                t.type!="Q5_0" && t.type!="Q4_K" && t.type!="Q6_K")
                throw invalid_argument("unsupported expansion format");
            if (down) {
                if (extra%ggml_block_elements(t.kind)) throw invalid_argument("partial packed block");
                r.chunks=cfg.hidden;
                r.original=t.bytes/r.chunks;
            }
            r.padding=checked_product(r.original,extra)/cfg.intermediate;
            r.shape[down ? 0 : 1]=total;
            add(growth,checked_product(r.padding,r.chunks));
            ++changed;
        }
        add(offset,t.bytes);
        add(offset,checked_product(r.padding,r.chunks));
        add(offset,(meta.alignment-offset%meta.alignment)%meta.alignment);
        regions.push_back(std::move(r));
    }
    if (changed!=3ULL*cfg.layers || growth!=expected_bytes)
        throw invalid_argument("expansion plan mismatch");
    add(offset,meta.data_offset);
    Writer out(dest);
    out.write_bytes(source.data(),24);
    for (const auto& entry:meta.entries) {
        if (entry.key.starts_with("split.") || entry.key.starts_with("slie.merge."))
            throw invalid_argument("split or merged checkpoint cannot be expanded");
        if (entry.key==key) {
            out.text(key); out.u32(4); out.u32(total);
        } else out.write_bytes(source.data()+entry.start,entry.bytes);
    }
    for (const auto& r:regions) {
        out.text(r.tensor->name);
        out.u32(uint32_t(r.shape.size()));
        for (auto dim:r.shape) out.u64(dim);
        out.u32(r.tensor->kind); out.u64(r.offset);
    }
    out.align(meta.alignment);
    if (out.length!=meta.data_offset) throw runtime_error("unexpected GGUF header length");
    static constexpr uint8_t zeros[65536]{};
    for (auto& r:regions) {
        auto data=file.raw(r.tensor->name);
        vector<uint8_t> patch;
        if (slices && r.padding) {
            expect(r.tensor->name+" "+to_string(r.chunks*r.padding)+"\n");
            read_exact(r.decoded.data(),r.decoded.size());
            patch.resize(r.chunks*r.padding);
            read_exact(patch.data(),patch.size());
        }
        for (U i=0;i<r.chunks;++i) {
            out.write_bytes(data.data()+i*r.original,r.original);
            if (!patch.empty()) out.write_bytes(patch.data()+i*r.padding,r.padding);
            else for (U n=r.padding;n;) {
                const U count=min<U>(n,sizeof(zeros));
                out.write_bytes(zeros,count);
                n-=count;
            }
        }
        out.align(meta.alignment);
    }
    if (slices && (slices->peek()!=char_traits<char>::eof() || slices->bad()))
        throw invalid_argument("trailing or unreadable FFN slice stream");
    if (out.length!=offset) throw runtime_error("expanded length mismatch");
    if (fsync(out.fd)) failure("sync expanded GGUF");
    MappedModel check(out.path);
    if (validate_dense_analysis(check.model()).intermediate!=total ||
        check.model().tensor_bytes-meta.tensor_bytes!=growth)
        throw runtime_error("expanded model mismatch");
    for (const auto& r:regions) {
        const auto& t=check.tensor(r.tensor->name);
        const auto old=file.raw(t.name), now=check.raw(t.name);
        if (t.kind!=r.tensor->kind || t.shape!=r.shape ||
            now.size()!=r.chunks*(r.original+r.padding)) throw runtime_error("expanded layout mismatch");
        for (U i=0;i<r.chunks;++i) {
            auto row=now.data()+i*(r.original+r.padding);
            if (memcmp(row,old.data()+i*r.original,r.original) ||
                (!slices && any_of(row+r.original,row+r.original+r.padding,[](uint8_t b){return b!=0;})))
                throw runtime_error("expanded weight audit failed");
        }
        if (slices && r.padding) {
            const bool down=t.name.ends_with(".ffn_down.weight");
            vector<float> decoded(checked_product(cfg.hidden,extra));
            if (down) {
                for (U i=0;i<cfg.hidden;++i)
                    check.decode(t.name,i*total+cfg.intermediate,span(decoded).subspan(i*extra,extra));
            } else check.decode(t.name,r.tensor->elements,decoded);
            for (U i=0;i<decoded.size();++i) {
                const U slot=down ? i%extra : i/cfg.hidden;
                if (!isfinite(decoded[i]) || (slot>=active && decoded[i]!=0))
                    throw runtime_error("invalid or occupied FFN padding");
                if (decoded[i]==0) decoded[i]=0; // canonicalize negative zero
            }
            if (sha256({reinterpret_cast<const uint8_t*>(decoded.data()),decoded.size()*sizeof(float)})!=r.decoded)
                throw runtime_error("FFN slice decode mismatch");
        }
    }
    const auto digest=sha256(check.bytes());
    if (hex_digest(sha256(source))!=parent) throw runtime_error("parent changed during expansion");
    if (link(out.path.c_str(),dest.c_str())) failure("create expanded GGUF");
    return digest;
}
}
