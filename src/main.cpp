#include <algorithm>
#include "slie/sequence.hpp"
#include "slie/loss.hpp"
#include "score_preview.hpp"
#include "decision_probe.hpp"
#include "branch_down.hpp"
#include "down_margins.hpp"
#ifdef SLIE_METAL
#include "metal_down_scoring.hpp"
#include "metal_choice_trace.hpp"
#endif
#include "slie/metal.hpp"
#include "slie/discrete.hpp"
#include "slie/tokenizer.hpp"
#include "slie/sampling.hpp"
#include <charconv>
#include <bit>
#include <cmath>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <string_view>
#include <sstream>

static std::uint64_t number(std::string_view text) {
    std::uint64_t n{};
    const auto end = text.data() + text.size();
    auto [ptr, ec] = std::from_chars(text.data(), end, n);
    if (ec != std::errc{} || ptr != end) throw std::invalid_argument("expected unsigned integer");
    return n;
}

static void activations(const char* path, std::uint64_t token, bool full) {
    using namespace std;
    slie::Qwen2 model(path);
    if (token >= model.config().vocab) throw out_of_range("token ID outside vocabulary");
    const auto id = static_cast<uint32_t>(token);
    vector<float> input(model.config().hidden);
    model.embed(span(&id, 1), input);
    const auto a = model.project_qkv(0, input);
    cout << setprecision(numeric_limits<float>::max_digits10);
    if (full) cout << "stage\tindex\tvalue\n";
    else cout << "stage\twidth\tmin\tmax\tmean\trms\n";
    auto print = [&](string_view stage, const vector<float>& v) {
        double total = 0, squares = 0;
        for (size_t i = 0; i < v.size(); ++i) {
            double x = v[i];
            if (!isfinite(x)) throw runtime_error("non-finite activation in " + string(stage));
            if (full) cout << stage << '\t' << i << '\t' << x << '\n';
            total += x;
            squares += x*x;
        }
        if (full) return;
        auto [lo, hi] = minmax_element(v.begin(), v.end());
        double n = static_cast<double>(v.size());
        cout << stage << '\t' << v.size() << '\t' << *lo << '\t' << *hi
             << '\t' << total/n << '\t' << sqrt(squares/n) << '\n';
    };
    print("embedding", input);
    print("blk.0.attn_norm", a.normalized);
    print("blk.0.query", a.query);
    print("blk.0.key", a.key);
    print("blk.0.value", a.value);
}

struct ScoringRows {
    std::vector<std::vector<std::uint32_t>> records;
    std::vector<std::size_t> starts;
};

static ScoringRows read_scoring_rows(const slie::Qwen2& model, bool multi, bool prompt_only=false, bool choices=false) {
    using namespace std;
    const auto& cfg=model.config();
    string input;
    char chunk[4096];
    while (cin.read(chunk,sizeof(chunk)) || cin.gcount()) {
        input.append(chunk,size_t(cin.gcount()));
        if (input.size()>1U<<20) throw length_error("comparison input exceeds 1 MiB");
    }
    if (cin.bad() || input.empty()) throw invalid_argument("missing comparison data");
    istringstream stream(input);
    string line;
    ScoringRows data;
    auto& [records, starts] = data;
    while (getline(stream,line)) {
        if (records.size()>=4096) throw length_error("too many comparison rows");
        auto& row=records.emplace_back();
        istringstream parts(line);
        string token;
        uint64_t first=0;
        if (multi) {
            if (!(parts>>token)) throw invalid_argument("missing target position");
            first=number(token);
        }
        while (parts>>token) {
            auto id=number(token);
            if (id>=cfg.vocab || row.size()>=size_t(cfg.context)+(choices ? 31 : 0))
                throw invalid_argument("invalid comparison token or length");
            row.push_back(uint32_t(id));
        }
        if (row.empty() || (!prompt_only && row.size()<2)) throw invalid_argument("insufficient input tokens");
        if (multi && (!first || first>=row.size())) throw invalid_argument("invalid target position");
        starts.push_back(multi ? size_t(first) : row.size()-1);
    }
    return data;
}

static void compare_down(int argc,char** argv) {
    using namespace std;
    const bool frozen=string_view(argv[1])=="score-choices";
    bool choices=frozen,metal=false;
    int begin=3;
    for (;begin<argc;++begin) {
        const string_view arg(argv[begin]);
        if (arg=="--choices" && !choices) choices=true;
        else if (arg=="--metal" && !metal) metal=true;
        else if (arg.starts_with("--")) throw invalid_argument("unknown or repeated comparison option");
        else break;
    }
#ifndef SLIE_METAL
    if (metal) throw invalid_argument("Metal support not built");
#endif
    if (frozen && argc!=begin) throw invalid_argument("score-choices takes no adapters");
    if (!frozen && (argc<=begin || argc>begin+8)) throw invalid_argument("expected 1 to 8 final FFN adapters");
    slie::Qwen2 model(argv[2]);
    auto [records, starts]=read_scoring_rows(model,true,false,choices);
    size_t remaining=16384;
    for (size_t i=0;i<records.size();++i) {
        const size_t n=records[i].size()-starts[i];
        if (n>remaining/size_t(argc-begin+1)) throw length_error("comparison exceeds 16384 output rows");
        remaining-=n*size_t(argc-begin+1);
    }
    vector<slie::FinalDownAdapter::Ptr> adapters;
    vector<string> names{"base"};
    for (int i=begin;i<argc;++i) {
        auto adapter=slie::FinalDownAdapter::load(model,argv[i]);
        auto name=slie::hex_digest(adapter->id());
        if (find(names.begin(),names.end(),name)!=names.end())
            throw invalid_argument("duplicate comparison adapter");
        names.push_back(name);
        adapters.push_back(std::move(adapter));
    }
#ifdef SLIE_METAL
    unique_ptr<slie::diagnostics::MetalDownScorer> scorer;
    if (metal) {
        size_t context=0;
        for (size_t i=0;i<records.size();++i) {
            slie::diagnostics::validate_comparison(model,records[i],starts[i],adapters,choices);
            context=max(context,choices ? starts[i] : records[i].size()-1);
        }
        scorer=make_unique<slie::diagnostics::MetalDownScorer>(model,adapters,uint32_t(context));
    }
#endif
    ostringstream out;
    out<<setprecision(15)<<"row\tadapter\tposition\ttarget\tpredicted\tnll\n";
    for (size_t i=0;i<records.size();++i) {
        vector<vector<slie::TokenLoss>> scores;
#ifdef SLIE_METAL
        if (scorer) scores=scorer->score(records[i],starts[i],choices);
        else
#endif
        if (frozen) scores.push_back(slie::score_choices(model,records[i],starts[i]));
        else scores=slie::compare_final_down(model,records[i],starts[i],adapters,choices);
        for (size_t v=0;v<scores.size();++v) {
            auto position=starts[i];
            for (const auto& row:scores[v])
                out<<i<<'\t'<<names[v]<<'\t'<<(choices ? starts[i] : position++)<<'\t'<<row.target<<'\t'<<row.predicted<<'\t'<<row.nll<<'\n';
        }
    }
    cout<<out.str();
    if (!cout) throw runtime_error("comparison output failed");
}

#ifdef SLIE_TEXT
// Evaluate identical teacher-forced contexts. Only final linear maps may differ.
static void gate_adapter(char** argv) {
    using namespace std;
    slie::Qwen2 model(argv[2]);
    auto source=slie::OutputAdapter::load(model,argv[3]);
    const auto& h=source->head();
    if (!h.signed_margin() || h.gate()) throw invalid_argument("expected ungated signed adapter");
    auto token=number(argv[5]);
    string_view text=argv[6];
    float minimum{};
    auto [ptr,ec]=from_chars(text.data(),text.data()+text.size(),minimum);
    if (token>=h.output() || ec!=errc{} || ptr!=text.data()+text.size())
        throw invalid_argument("invalid token or activation minimum");
    slie::LoRA gated(h.input(),h.output(),h.rank(),h.alpha(),h.weights(),slie::LoRA::Mode::SignedMargin,
                     slie::LoRA::Gate{uint32_t(token),minimum});
    auto recipe="gate-v1/"+slie::hex_digest(source->id())+"/"+to_string(token)+"/"+to_string(bit_cast<uint32_t>(minimum));
    auto digest=slie::sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    auto id=slie::OutputAdapter::save(model,argv[4],gated,digest,source->parent());
    cout<<"adapter_id\t"<<slie::hex_digest(id)<<"\ncomponent\t"<<gated.gated_component()<<"\n";
}

static slie::Tokenizer standalone_tokenizer(const std::filesystem::path& path) {
#ifdef SLIE_OFFLINE_SPARSE
    if (path.extension()==".sliesparse" || path.extension()==".sliepack") {
        slie::Qwen2 source(path,slie::Qwen2::Access::SparseCPU);
        return slie::Tokenizer(source.file());
    }
#endif
    return slie::Tokenizer(slie::MappedModel(path));
}

static void token_pieces(int argc,char** argv) {
    using namespace std;
    if (argc<4 || argc>4099) throw invalid_argument("expected 1 to 4096 token IDs");
    auto tokenizer=standalone_tokenizer(argv[2]);
    vector<uint32_t> ids;
    for (int i=3;i<argc;++i) {
        auto id=number(argv[i]);
        if (id>numeric_limits<uint32_t>::max()) throw out_of_range("token ID overflow");
        // Validate the entire batch, including stop IDs, before writing output.
        tokenizer.piece(uint32_t(id));
        ids.push_back(uint32_t(id));
    }
    constexpr string_view hex="0123456789abcdef";
    for (auto id:ids) {
        cout<<id<<'\t'<<tokenizer.stop(id)<<'\t';
        for (char c:tokenizer.piece(id)) {
            const auto byte=static_cast<unsigned char>(c);
            cout<<hex[byte>>4]<<hex[byte&15];
        }
        cout<<'\n';
    }
}

static void tokenize_batch(const char* path,bool special) {
    using namespace std;
    string input;
    char chunk[4096];
    while (cin.read(chunk,sizeof(chunk)) || cin.gcount()) {
        input.append(chunk,size_t(cin.gcount()));
        if (input.size()>(2U<<20)) throw length_error("tokenization input exceeds 2 MiB");
    }
    if (cin.bad() || input.empty()) throw invalid_argument("missing tokenization data");
    auto tokenizer=standalone_tokenizer(path);
    istringstream stream(input);
    string line;
    vector<vector<uint32_t>> rows;
    while (getline(stream,line)) {
        if (rows.size()>=4096) throw length_error("too many tokenization rows");
        if (!line.empty() && line.back()=='\r') line.pop_back();
        if (line.size()%2) throw invalid_argument("odd hex tokenization row");
        string text(line.size()/2,'\0');
        for (size_t i=0;i<text.size();++i) {
            unsigned value{};
            const auto* begin=line.data()+2*i;
            auto [end,ec]=from_chars(begin,begin+2,value,16);
            if (ec!=errc{} || end!=begin+2) throw invalid_argument("invalid hex tokenization row");
            text[i]=static_cast<char>(value);
        }
        rows.push_back(tokenizer.encode(text,special));
    }
    for (const auto& row:rows) {
        for (size_t i=0;i<row.size();++i) cout<<(i ? " " : "")<<row[i];
        cout<<'\n';
    }
}

static void trace_layers(int argc,char** argv) {
    using namespace std;
    if (argc<4) throw invalid_argument("expected one or more trace depths");
    slie::Qwen2 model(argv[2]);
    const auto& cfg=model.config();
    vector<uint32_t> depths;
    for (int i=3;i<argc;++i) {
        auto d=number(argv[i]);
        if (d>cfg.layers || (!depths.empty() && d<=depths.back()))
            throw invalid_argument("expected increasing trace depths in model range");
        depths.push_back(uint32_t(d));
    }
    string input;
    char chunk[4096];
    while (cin.read(chunk,sizeof(chunk)) || cin.gcount()) {
        input.append(chunk,size_t(cin.gcount()));
        if (input.size()>(1U<<20)) throw length_error("trace input exceeds 1 MiB");
    }
    if (cin.bad() || input.empty()) throw invalid_argument("missing trace rows");
    struct Record { size_t first; vector<uint32_t> ids; };
    vector<Record> rows;
    istringstream stream(input);
    string line,token;
    while (getline(stream,line)) {
        if (rows.size()>=4096) throw length_error("too many trace rows");
        istringstream parts(line);
        if (!(parts>>token)) throw invalid_argument("missing first position");
        auto first=number(token);
        auto& row=rows.emplace_back();
        while (parts>>token) {
            auto id=number(token);
            if (id>=cfg.vocab || row.ids.size()>=cfg.context)
                throw invalid_argument("invalid trace token or length");
            row.ids.push_back(uint32_t(id));
        }
        if (first>=row.ids.size() || row.ids.size()-first>64)
            throw invalid_argument("select 1 to 64 trailing positions");
        row.first=size_t(first);
    }
    slie::KVPool pool(model,uint64_t(cfg.context)+15,slie::Precision::Q8,1ULL<<30);
    cout<<setprecision(numeric_limits<float>::max_digits10)<<"row\tposition\tdepth\tvalues\n";
    for (size_t i=0;i<rows.size();++i) {
        const auto& [first,ids]=rows[i];
        slie::Sequence seq(pool);
        const size_t start=ids.size()>64 ? ids.size()-64 : 0;
        if (start) seq.prefill(span(ids).first(start),false);
        vector<slie::BatchItem> items;
        for (size_t j=start;j<ids.size();++j) items.push_back({seq,ids[j],j>=first});
        auto trace=slie::Sequence::trace_layers(items,depths);
        for (size_t d=0;d<=depths.size();++d) {
            const bool final=d==depths.size();
            auto values=final ? span(trace.normalized) : span(trace.residuals).subspan(d*trace.normalized.size(),trace.normalized.size());
            for (size_t j=first;j<ids.size();++j) {
                cout<<i<<'\t'<<j<<'\t'<<(final ? "norm" : to_string(depths[d]))<<'\t';
                auto row=values.subspan((j-first)*cfg.hidden,cfg.hidden);
                for (size_t k=0;k<row.size();++k) cout<<(k ? "," : "")<<row[k];
                cout<<'\n';
            }
        }
    }
    if (!cout) throw runtime_error("trace write failed");
}

static void branch_down_cli(int argc,char** argv) {
    using namespace std;
    if (argc<5) throw invalid_argument("expected token count and final FFN adapters");
    auto count=number(argv[3]);
    bool separate=string_view(argv[4])=="--separate";
    int begin=separate ? 5 : 4;
    if (!count || count>64 || argc<=begin || argc-begin>8)
        throw invalid_argument("expected 1..64 tokens and 1..8 adapters");
    slie::Qwen2 model(argv[2]);
    auto data=read_scoring_rows(model,false,true);
    if (data.records.size()*count*size_t(argc-begin+1)>65536)
        throw length_error("branch output exceeds 65536 tokens");
    slie::Tokenizer tokenizer(model.file());
    vector<slie::FinalDownAdapter::Ptr> adapters;
    vector<string> names{"base"};
    for (int i=begin;i<argc;++i) {
        auto candidate=slie::FinalDownAdapter::load(model,argv[i]);
        auto name=slie::hex_digest(candidate->id());
        if (find(names.begin(),names.end(),name)!=names.end())
            throw invalid_argument("duplicate branch adapter");
        names.push_back(name);
        adapters.push_back(std::move(candidate));
    }
    ostringstream out;
    out<<"row\tadapter\tgenerated_ids\n";
    uint64_t total=0,peak=0;
    for (size_t i=0;i<data.records.size();++i) {
        auto result=slie::diagnostics::branch_down(model,tokenizer,data.records[i],count,adapters,separate);
        total+=result.processed;
        peak=max(peak,result.peak_slots);
        for (size_t v=0;v<names.size();++v) {
            out<<i<<'\t'<<names[v]<<'\t';
            auto& tokens=result.tokens[v];
            for (size_t k=0;k<tokens.size();++k) out<<(k ? " " : "")<<tokens[k];
            out<<'\n';
        }
    }
    cout<<out.str();
    if (!cout) throw runtime_error("branch output failed");
    cerr<<"processed_tokens\t"<<total<<"\npeak_kv_slots\t"<<peak<<'\n';
}

static void compare_heads(int argc, char** argv) {
    using namespace std;
    const bool explain=string_view(argv[1])=="explain-sequences";
    const bool probe=string_view(argv[1])=="probe-sequences";
    bool metal_probe=false;
    const bool multi=explain || probe || string_view(argv[1])=="compare-sequences";
    bool activations=false, emit_features=false, float_body=false, float_output=false;
    vector<uint64_t> watched;
    int first_head=3;
    while ((explain || probe) && first_head<argc) {
        const string_view arg=argv[first_head];
        if (probe && arg=="--metal-bf16" && !metal_probe) metal_probe=true;
        else if (probe && arg!="--watch") {
            if (arg.starts_with("--")) throw invalid_argument("invalid probe option");
            break;
        }
        else if (arg=="--activations" && !activations) activations=true;
        else if (arg=="--features" && !emit_features) emit_features=true;
        else if (arg=="--float-body" && !float_body) float_body=true;
        else if (arg=="--float-output" && !float_output) float_output=true;
        else if (arg=="--watch" && first_head+1<argc) {
            auto id=number(argv[++first_head]);
            if (watched.size()>=32 || find(watched.begin(),watched.end(),id)!=watched.end())
                throw invalid_argument("watch at most 32 distinct token IDs");
            watched.push_back(id);
        } else if (arg.starts_with("--")) throw invalid_argument("invalid explanation option");
        else break;
        ++first_head;
    }
    if (argc<=first_head || argc>first_head+8) throw invalid_argument("expected 1 to 8 output adapters");
    slie::Qwen2 model(argv[2]);
    for (auto id:watched) if (id>=model.config().vocab) throw invalid_argument("watched token outside vocabulary");
    slie::Tokenizer tokenizer(model.file());
    vector<slie::OutputAdapter::Ptr> heads;
    for (int i=first_head;i<argc;++i) heads.push_back(slie::OutputAdapter::load(model,argv[i]));
    const auto& cfg=model.config();
    auto [records, starts]=read_scoring_rows(model,multi);
    if (probe) {
        if (watched.empty()) throw invalid_argument("probe needs at least one watched token");
        slie::diagnostics::Probe run{model,records,starts,heads,watched};
        if (metal_probe) {
#ifdef SLIE_METAL
            run.metal();
#else
            throw invalid_argument("Metal support is disabled");
#endif
        } else run.cpu();
        if (!cout) throw runtime_error("probe output failed");
        return;
    }
    const auto body=float_body ? slie::Precision::Float : slie::Precision::Q8;
    const auto output=float_output ? slie::Precision::Float : slie::Precision::Q8;
    slie::KVPool pool(model,uint64_t(cfg.context)+15,body,1ULL<<30);
    cout<<setprecision(15)<<"row\t"<<(multi ? "position\t" : "")<<"adapter\ttarget\tpredicted\tnll\tpiece_hex";
    if (explain) cout<<"\tbase_top\tbase_top_before\tbase_top_after\tpredicted_before\tpredicted_after"
                     <<"\ttarget_before\ttarget_after\tbase_top_terms\tpredicted_terms\ttarget_terms";
    if (activations) cout<<"\traw_projection\tactivation";
    for (auto id:watched) cout<<"\tscore_"<<id;
    if (emit_features) cout<<"\tfeatures";
    auto values=[](const auto& v) {
        for (size_t r=0;r<v.size();++r) cout<<(r ? "," : "")<<v[r];
    };
    cout<<'\n';
    for (size_t i=0;i<records.size();++i) {
        const auto& row=records[i];
        slie::Sequence seq(pool);
        // The prefix and known continuation can share a causal forward pass.
        // Bound peak vocabulary scratch, including both score copies.
        const size_t limit=clamp<size_t>((32U<<20)/sizeof(float)/cfg.vocab/2,1,16);
        for (size_t begin=starts[i];begin<row.size();) {
            const auto end=min(row.size(),begin+limit);
            const size_t prefix=begin==starts[i] ? begin-1 : 0;
            const auto together=min(prefix,64-(end-begin));
            if (prefix>together) seq.prefill(span(row).first(prefix-together),false);
            vector<slie::BatchItem> items;
            for (size_t pos=begin-together;pos<end;++pos)
                items.push_back({seq,row[pos-1],pos>=begin});
            // Keep normalized features fixed when comparing output precision.
            auto features=slie::Sequence::batch_features(items);
            auto logits=slie::output_logits(model,output,features);
            for (size_t pos=begin;pos<end;++pos) {
                const auto feature=span(features).subspan((pos-begin)*cfg.hidden,cfg.hidden);
                const auto frozen=span(logits).subspan((pos-begin)*cfg.vocab,cfg.vocab);
                const size_t top=explain ? size_t(max_element(frozen.begin(),frozen.end())-frozen.begin()) : 0;
                for (size_t h=0;h<=heads.size();++h) {
                    vector<float> scores(frozen.begin(),frozen.end());
                    if (h) heads[h-1]->head().add(feature,scores);
                    auto loss=slie::cross_entropy(scores,row[pos]);
                    cout<<i<<'\t';
                    if (multi) cout<<pos<<'\t';
                    cout<<(h ? slie::hex_digest(heads[h-1]->id()) : "base")
                        <<'\t'<<loss.target<<'\t'<<loss.predicted<<'\t'<<loss.nll<<'\t';
                    if (!tokenizer.stop(loss.predicted)) {
                        constexpr char hex[]="0123456789abcdef";
                        for (auto c : tokenizer.piece(loss.predicted)) {
                            auto b=static_cast<unsigned char>(c);
                            cout<<hex[b>>4]<<hex[b&15];
                        }
                    }
                    if (explain) {
                        cout<<'\t'<<top;
                        for (size_t id:{top,size_t(loss.predicted),size_t(loss.target)})
                            cout<<'\t'<<frozen[id]<<'\t'<<scores[id];
                        for (size_t id:{top,size_t(loss.predicted),size_t(loss.target)}) {
                            cout<<'\t';
                            if (!h) continue;
                            values(heads[h-1]->head().contributions(feature,id));
                        }
                        if (activations) {
                            cout<<'\t';
                            if (h) values(heads[h-1]->head().raw_projection(feature));
                            cout<<'\t';
                            if (h) values(heads[h-1]->head().project(feature));
                        }
                        for (auto id:watched) cout<<'\t'<<scores[id];
                        if (emit_features) {
                            cout<<'\t';
                            if (!h) values(feature);
                        }
                    }
                    cout<<'\n';
                }
            }
            begin=end;
        }
    }
}

// Offline only. Prompts contain no targets. Each continuation owns a fresh KV pool.
static void preview_ids(int argc, char** argv) {
    using namespace std;
    if (argc<4) throw invalid_argument("expected model and preview length");
    const auto count=number(argv[3]);
    if (!count || count>64) throw invalid_argument("expected 1..64 preview tokens");
    bool overlay=false, line=false, q8=false;
    for (int i=4;i<argc;++i) {
        string_view arg=argv[i];
        if (arg=="--preview-deltas" && !overlay) overlay=true;
        else if (arg=="--line" && !line) line=true;
        else if (arg=="--q8" && !q8) q8=true;
        else throw invalid_argument("unknown or repeated preview option");
    }
    slie::Qwen2 model(argv[2]);
    if (overlay) slie::ScorePreview::load(model,cin);
    const auto data=read_scoring_rows(model,false,true);
    size_t remaining=65536;
    if (data.records.size()*count>4096) throw length_error("too many preview outputs");
    for (const auto& ids:data.records) {
        const auto length=ids.size()+count-1;
        if (length>model.config().context || length>remaining)
            throw length_error("preview exceeds context or work limit");
        remaining-=length;
    }
    unique_ptr<slie::Tokenizer> tokenizer;
    if (line) tokenizer=make_unique<slie::Tokenizer>(model.file());
    ostringstream out;
    for (const auto& ids:data.records) {
        const auto limit=static_cast<uint32_t>(ids.size()+count-1);
        slie::KVPool pool(model,uint64_t(limit)+slie::KVPool::page_tokens-1,
                          q8 ? slie::Precision::Q8 : slie::Precision::Float);
        slie::Sequence sequence(pool,0,limit);
        auto logits=sequence.prefill(ids);
        for (size_t i=0;i<count;++i) {
            auto id=slie::Sampler::argmax(logits);
            out<<(i ? " " : "")<<id;
            if (tokenizer && (tokenizer->stop(id) || tokenizer->piece(id).find('\n')!=string_view::npos))
                break;
            if (i+1<count) logits=sequence.step(id);
        }
        out<<'\n';
    }
    cout<<out.str();
    if (!cout) throw runtime_error("preview output failed");
}

static void score_text(int argc, char** argv) {
    using namespace std;
    size_t first=1;
    bool margins=false, details=false, batch_ids=false, explicit_from=false, serial=false, preview=false;
    auto precision=slie::Precision::Float;
    auto format=slie::KVFormat::FP32;
    const char* adapter=nullptr;
    const char* down=nullptr;
    for (int i=3;i<argc;++i) {
        string_view arg=argv[i];
        if (arg=="--q8") precision=slie::Precision::Q8;
        else if (arg=="--adapter" && i+1<argc) adapter=argv[++i];
        else if (arg=="--final-down" && i+1<argc) down=argv[++i];
        else if (arg=="--details") details=true;
        else if (arg=="--margins") margins=true;
        else if (arg=="--batch-ids") batch_ids=true;
        else if (arg=="--preview-deltas") preview=true;
        else if (arg=="--serial") serial=true;
        else if (arg=="--from" && i+1<argc) {
            explicit_from=true;
            first=number(argv[++i]);
        }
        else if (arg=="--kv-format" && i+1<argc) format=slie::kv_format(argv[++i]);
        else throw invalid_argument("unknown or incomplete score option");
    }
    if (adapter && down) throw invalid_argument("choose one scoring adapter");
    if (margins && (!batch_ids || !details || adapter || down))
        throw invalid_argument("margins require unadapted batch details");
    if (preview && (!batch_ids || adapter || down))
        throw invalid_argument("projection preview requires unadapted batch IDs");
    const auto scorer=serial ? slie::score_serial : slie::score;
    if (batch_ids) {
        if (explicit_from) throw invalid_argument("batch rows supply their own positions");
#ifdef SLIE_OFFLINE_SPARSE
        slie::Qwen2 model(argv[2],slie::Qwen2::Access::SparseCPU);
        if (model.probe() && (adapter || down || preview))
            throw invalid_argument("sparse scoring does not support adapter composition");
#else
        slie::Qwen2 model(argv[2]);
#endif
        if (preview) slie::ScorePreview::load(model,cin);
        auto [records, starts]=read_scoring_rows(model,true);
        if (details) {
            size_t remaining=16384;
            for (size_t i=0;i<records.size();++i) {
                const size_t count=records[i].size()-starts[i];
                if (count>remaining) throw length_error("batch details exceed 16384 targets");
                remaining-=count;
            }
        }
        auto head=adapter ? slie::OutputAdapter::load(model,adapter) : nullptr;
        auto correction=down ? slie::FinalDownAdapter::load(model,down) : nullptr;
        ostringstream output;
        output<<setprecision(15)<<(margins ? "row\tposition\ttarget\tpredicted\tnll\tmargin\n" :
                                  details ? "row\tposition\ttarget\tpredicted\tnll\n" :
                                           "row\ttargets\tcorrect\tmean_nll\n");
        for (size_t i=0;i<records.size();++i) {
            vector<double> gaps;
            auto rows=margins ? slie::score_margins(model,records[i],starts[i],precision,format,serial,gaps)
                              : scorer(model,records[i],starts[i],precision,format,head,correction);
            if (details) {
                size_t position=starts[i];
                for (const auto& row:rows) {
                    output<<i<<'\t'<<position<<'\t'<<row.target<<'\t'<<row.predicted<<'\t'<<row.nll;
                    if (margins) output<<'\t'<<gaps.at(position-starts[i]);
                    output<<'\n';
                    ++position;
                }
                continue;
            }
            double sum=0;
            size_t correct=0;
            for (const auto& row:rows) {
                sum+=row.nll;
                correct+=row.target==row.predicted;
            }
            output<<i<<'\t'<<rows.size()<<'\t'<<correct<<'\t'<<sum/double(rows.size())<<'\n';
        }
        cout<<output.str();
        if (!cout) throw runtime_error("score output failed");
        return;
    }
    string text;
    char chunk[8192];
    while (cin.read(chunk,sizeof(chunk)) || cin.gcount()) {
        text.append(chunk,size_t(cin.gcount()));
        if (text.size()>8*1024*1024) throw length_error("score input exceeds 8 MiB");
    }
    if (cin.bad()) throw runtime_error("failed to read score input");
    slie::Qwen2 model(argv[2]);
    auto ids=slie::Tokenizer(model.file()).encode(text);
    auto rows=scorer(model,ids,first,precision,format,
                          adapter ? slie::OutputAdapter::load(model,adapter) : nullptr,
                          down ? slie::FinalDownAdapter::load(model,down) : nullptr);
    double sum=0;
    size_t correct=0;
    cout<<setprecision(15);
    if (details) cout<<"position\ttarget\tpredicted\tnll\n";
    for (const auto& row : rows) {
        if (details) cout<<first++<<'\t'<<row.target<<'\t'<<row.predicted<<'\t'<<row.nll<<'\n';
        sum+=row.nll;
        correct+=row.target==row.predicted;
    }
    double mean=sum/double(rows.size());
    cout<<"targets\t"<<rows.size()<<"\ncorrect\t"<<correct<<"\nmean_nll\t"<<mean
        <<"\nperplexity\t"<<exp(mean)<<'\n';
}

namespace slie {
class TextGenerator {
public:
    static void generate(int argc, char** argv);
};
}

void slie::TextGenerator::generate(int argc, char** argv) {
    using namespace std;
    uint64_t count=16, seed=42;
    double temperature=0;
    bool special=false;
    auto precision=slie::Precision::Float;
    string_view storage="fp32";
    const char* adapter=nullptr;
    const char* down=nullptr;
#ifdef SLIE_METAL
    bool metal=false;
#endif
#if defined(SLIE_CUDA) || defined(SLIE_HIP) || defined(SLIE_DISCRETE_TEST_CLI)
    bool discrete=false;
#endif
    for (int i=4; i<argc; ++i) {
        string_view arg=argv[i];
        if (arg=="--cuda" || arg=="--hip"
#ifdef SLIE_DISCRETE_TEST_CLI
            || arg=="--host-check"
#endif
        ) {
#if defined(SLIE_CUDA) || defined(SLIE_HIP) || defined(SLIE_DISCRETE_TEST_CLI)
            if (arg.substr(2)!=slie::DiscreteSequence::backend())
                throw invalid_argument("requested GPU backend not built");
            discrete=true;
#else
            throw invalid_argument("requested GPU backend not built");
#endif
        }
        else if (arg=="--special") special=true;
#ifdef SLIE_METAL
        else if (arg=="--metal") metal=true;
#endif
        else if (arg=="--q8") precision=slie::Precision::Q8;
        else if (i+1==argc) throw invalid_argument("missing option argument");
        else if (arg=="--kv-format") storage=argv[++i];
        else if (arg=="--adapter") adapter=argv[++i];
        else if (arg=="--final-down") down=argv[++i];
        else if (arg=="--max-tokens") count=number(argv[++i]);
        else if (arg=="--seed") seed=number(argv[++i]);
        else if (arg=="--temperature") {
            string text=argv[++i];
            size_t n=0;
            temperature=stod(text, &n);
            if (n!=text.size()) throw invalid_argument("invalid temperature");
        } else throw invalid_argument("unknown generation option");
    }
#if defined(SLIE_CUDA) || defined(SLIE_HIP) || defined(SLIE_DISCRETE_TEST_CLI)
    auto format=discrete ? slie::KVFormat::FP32 : slie::kv_format(storage);
#else
    auto format=slie::kv_format(storage);
#endif
    if (down && adapter) throw invalid_argument("choose one adapter target");
    slie::Sampler sampler(temperature,seed);
    const filesystem::path path(argv[2]);
#ifdef SLIE_OFFLINE_SPARSE
    auto model = (path.extension()==".sliesparse" || path.extension()==".sliepack")
        ? Qwen2(path) : Qwen2(path,Qwen2::TokenOnly{});
#else
    Qwen2 model(path,Qwen2::TokenOnly{});
#endif
    const bool llama = model.config().family == DenseFamily::Llama;
    if (llama) {
        if (precision!=Precision::Float || format!=KVFormat::FP32 || adapter || down)
            throw invalid_argument("Llama generation requires FP32 without adapters");
#if defined(SLIE_CUDA) || defined(SLIE_HIP) || defined(SLIE_DISCRETE_TEST_CLI)
        if (discrete) throw invalid_argument("Llama generation requires CPU or Metal");
#endif
    }
    Tokenizer tokenizer(model.file());
    auto ids=tokenizer.encode_prompt(argv[3],special);
    auto limit=model.config().context;
    if (ids.empty() || !count || ids.size()>limit || count-1>limit-ids.size())
        throw invalid_argument("expected nonempty prompt and positive generation within context");
    auto complete=[&](auto& sequence){
        auto scores=sequence.prefill(ids);
        for (uint64_t i=0; i<count; ++i) {
            auto token=sampler.sample(scores);
            if (tokenizer.stop(token)) break;
            cout << tokenizer.piece(token) << flush;
            if (i+1<count) scores=sequence.step(token);
        }
    };
#if defined(SLIE_CUDA) || defined(SLIE_HIP) || defined(SLIE_DISCRETE_TEST_CLI)
    if (discrete) {
        if (down) throw invalid_argument("final FFN requires CPU");
#ifdef SLIE_METAL
        if (metal) throw invalid_argument("choose one GPU backend");
#endif
        if (precision!=slie::Precision::Float) throw invalid_argument("CUDA/HIP requires FP32 activations");
        auto head=adapter ? slie::OutputAdapter::load(model,adapter) : nullptr;
        slie::DiscreteSequence sequence(model,uint32_t(ids.size()+count-1),head,slie::discrete_kv_format(storage));
        return complete(sequence);
    }
#endif
#ifdef SLIE_METAL
    if (metal) {
        if(model.config().sandwich()) throw invalid_argument("Gemma 3 requires CPU or CUDA");
        if (precision==slie::Precision::Q8) throw invalid_argument("--metal and --q8 are exclusive");
        slie::MetalModel gpu(model);
        slie::MetalAdapter::Ptr head;
        if (adapter) head=make_shared<slie::MetalAdapter>(gpu,*slie::OutputAdapter::load(model,adapter));
        if (down) head=make_shared<slie::MetalAdapter>(gpu,*slie::FinalDownAdapter::load(model,down));
        slie::MetalSequence sequence(gpu,uint32_t(ids.size()+count-1),format,head);
        return complete(sequence);
    }
#endif
    slie::KVPool pool(model,uint64_t(limit)+slie::KVPool::page_tokens-1,precision,UINT64_MAX,format,
                      adapter ? slie::OutputAdapter::load(model,adapter) : nullptr);
    if (down) pool=pool.with_final_down(slie::FinalDownAdapter::load(model,down));
    slie::Sequence sequence(pool);
    complete(sequence);
}
#endif

int main(int argc, char** argv) try {
    using namespace std;
    constexpr auto usage = "Usage: slie inspect FILE [--metadata | --tensors [NAME_SUBSTRING]]\n"
                           "       slie weights FILE NAME [START [COUNT]]\n"
                           "       slie validate FILE\n"
                           "       slie embed FILE TOKEN_ID [TOKEN_ID ...]\n"
                           "       slie score-choices FILE [--metal] < CHOICE_ROWS\n"
#ifdef SLIE_METAL
                           "       slie trace-choices FILE FORMAT SHARED [ADAPTER] < MARGIN_ROWS\n"
#endif
                           "       slie margins-down FILE cpu|metal FORMAT SHARED [ADAPTER ...] < MARGIN_ROWS\n"
                           "       slie compare-down FILE [--metal] [--choices] ADAPTER [ADAPTER ...] < TRAINING_ROWS\n"
#ifdef SLIE_TEXT
                           "       slie trace-layers FILE DEPTH [DEPTH ...] < TRACE_ROWS\n"
                           "       slie tokenize FILE TEXT [--special]\n"
                           "       slie token-pieces FILE TOKEN_ID [TOKEN_ID ...]\n"
                           "       slie tokenize-batch FILE [--special] < HEX_LINES\n"
                           "       slie gate-adapter FILE SOURCE OUTPUT TOKEN MINIMUM\n"
                           "       slie branch-down FILE COUNT [--separate] ADAPTER [ADAPTER ...] < PROMPT_IDS\n"
                           "       slie compare-heads FILE ADAPTER [ADAPTER ...] < TOKEN_ROWS\n"
                           "       slie compare-sequences FILE ADAPTER [ADAPTER ...] < TRAINING_ROWS\n"
                           "       slie probe-sequences FILE [--metal-bf16] --watch ID [--watch ID ...] ADAPTER [ADAPTER ...] < TRAINING_ROWS\n"
                           "       slie explain-sequences FILE [--float-body] [--float-output] [--activations] [--watch ID ...] [--features] ADAPTER [ADAPTER ...] < TRAINING_ROWS\n"
                           "       slie preview-ids FILE COUNT [--preview-deltas] [--line] [--q8] < PROMPT_IDS\n"
                           "       slie score FILE --batch-ids [--preview-deltas] [--serial] [--details [--margins]] [--q8] [--kv-format fp32|bf16|int8|int4|fp8_e4m3fn] [--adapter FILE | --final-down FILE] < ROWS\n"
                           "       slie score FILE [--from N] [--serial] [--details] [--q8] [--kv-format fp32|bf16|int8|int4|fp8_e4m3fn] [--adapter FILE | --final-down FILE] < TEXT\n"
                           "       slie generate FILE TEXT [--max-tokens N] [--temperature T] [--seed N] [--special] [--q8] [--kv-format fp32|fp16|bf16|int8|int4|fp8_e4m3fn] [--adapter FILE | --final-down FILE]"
#ifdef SLIE_METAL
                           " [--metal]"
#endif
#ifdef SLIE_CUDA
                           " [--cuda]"
#elif defined(SLIE_HIP)
                           " [--hip]"
#endif
                           "\n"
#endif
                           "       slie logits FILE TOKEN_ID [TOKEN_ID ...]\n"
                           "       slie generate-ids FILE [--metal] COUNT TOKEN_ID [TOKEN_ID ...]\n"
                           "       slie activations FILE TOKEN_ID [--full]\n";
    if (argc>=2 && string_view(argv[1])=="generate-ids") {
        const bool metal=argc>3 && string_view(argv[3])=="--metal";
        const int start=metal ? 4 : 3;
        if (argc<start+2) throw invalid_argument("expected model, output count and prompt IDs");
        const auto count=number(argv[start]);
        if (!count || count>UINT32_MAX) throw invalid_argument("invalid output count");
        vector<uint32_t> ids;
        for (int i=start+1; i<argc; ++i) {
            const auto id=number(argv[i]);
            if (id>UINT32_MAX) throw invalid_argument("token ID overflow");
            ids.push_back(static_cast<uint32_t>(id));
        }
        const auto length=ids.size()+count-1;
        auto generate=[&](auto&& sequence) {
            auto logits=sequence.prefill(ids);
            for (uint64_t i=0; i<count; ++i) {
                const auto next=static_cast<uint32_t>(max_element(logits.begin(),logits.end())-logits.begin());
                cout<<(i ? " " : "")<<next;
                if (i+1<count) logits=sequence.step(next);
            }
            cout<<'\n';
        };
        if (metal) {
#ifdef SLIE_METAL
            slie::MetalTokenModel model(argv[2]);
            if (length>model.config().context) throw length_error("requested tokens exceed context");
            generate(model.sequence(static_cast<uint32_t>(length)));
#else
            throw invalid_argument("Metal backend unavailable");
#endif
        } else {
            slie::TokenModel model(argv[2],length+slie::KVPool::page_tokens-1);
            if (length>model.config().context) throw length_error("requested tokens exceed context");
            generate(model.sequence());
        }
        return 0;
    }
#ifdef SLIE_METAL
    if (argc>=2 && string_view(argv[1])=="trace-choices") {
        if (argc!=5 && argc!=6) throw invalid_argument("expected model, KV format, shared length and optional adapter");
        const auto format=slie::kv_format(argv[3]);
        const auto shared=number(argv[4]);
        slie::Qwen2 model(argv[2]);
        auto [rows,prompts]=read_scoring_rows(model,true,false,true);
        slie::FinalDownAdapter::Ptr adapter;
        if (argc==6) adapter=slie::FinalDownAdapter::load(model,argv[5]);
        slie::diagnostics::metal_choice_trace(cout,model,format,shared,rows,prompts,adapter);
        return 0;
    }
#endif
    if (argc>=3 && string_view(argv[1])=="margins-down") {
        if (argc<6 || argc>14 || (string_view(argv[3])!="cpu" && string_view(argv[3])!="metal"))
            throw invalid_argument("expected backend, KV format, shared length and up to 8 adapters");
        const auto format=slie::kv_format(argv[4]);
        const auto shared=number(argv[5]);
        slie::Qwen2 model(argv[2]);
        auto [rows,prompts]=read_scoring_rows(model,true,false,true);
        vector<slie::FinalDownAdapter::Ptr> adapters;
        for (int i=6;i<argc;++i) adapters.push_back(slie::FinalDownAdapter::load(model,argv[i]));
        cout<<slie::diagnostics::margins(model,rows,prompts,shared,format,string_view(argv[3])=="metal",adapters);
        if (!cout) throw runtime_error("margin output failed");
        return 0;
    }
    if (argc>=3 && (string_view(argv[1])=="compare-down" || string_view(argv[1])=="score-choices")) {
        compare_down(argc,argv);
        return 0;
    }
#ifdef SLIE_TEXT
    if (argc>=3 && string_view(argv[1])=="trace-layers") {
        trace_layers(argc,argv);
        return 0;
    }
    if (argc==7 && string_view(argv[1])=="gate-adapter") {
        gate_adapter(argv);
        return 0;
    }
    if (argc>=3 && (string_view(argv[1])=="probe-sequences" || string_view(argv[1])=="compare-heads" || string_view(argv[1])=="compare-sequences" ||
                    string_view(argv[1])=="explain-sequences")) {
        compare_heads(argc,argv);
        return 0;
    }
    if (argc>=3 && string_view(argv[1])=="branch-down") {
        branch_down_cli(argc,argv);
        return 0;
    }
    if (argc>=2 && string_view(argv[1])=="preview-ids") {
        preview_ids(argc,argv);
        return 0;
    }
    if (argc>=3 && string_view(argv[1])=="score") {
        score_text(argc,argv);
        return 0;
    }
    if (argc>=4 && string_view(argv[1])=="generate") {
        slie::TextGenerator::generate(argc,argv);
        return 0;
    }
    if (argc>=3 && string_view(argv[1])=="token-pieces") {
        token_pieces(argc,argv);
        return 0;
    }
    if ((argc==3 || (argc==4 && string_view(argv[3])=="--special")) && string_view(argv[1])=="tokenize-batch") {
        tokenize_batch(argv[2],argc==4);
        return 0;
    }
    if ((argc==4 || (argc==5 && string_view(argv[4])=="--special")) && (string_view(argv[1])=="tokenize" || string_view(argv[1])=="tokenize-prompt")) {
        auto tokenizer=standalone_tokenizer(argv[2]);
        const auto tokens=string_view(argv[1])=="tokenize-prompt" ? tokenizer.encode_prompt(argv[3],argc==5) : tokenizer.encode(argv[3],argc==5);
        for (auto id : tokens) cout << id << '\n';
        return 0;
    }
#endif
    if (argc == 2 && string_view(argv[1]) == "--help") {
        cout << usage;
        return 0;
    }
    if ((argc == 4 || (argc == 5 && string_view(argv[4]) == "--full")) &&
        string_view(argv[1]) == "activations") {
        activations(argv[2], number(argv[3]), argc == 5);
        return 0;
    }
    if (argc == 3 && string_view(argv[1]) == "validate") {
        slie::Qwen2 model(argv[2]);
        const auto& c = model.config();
        cout << "Valid dense Qwen2 layout\nLayers: " << c.layers
             << "\nTensors: " << model.file().model().tensors.size()
             << "\nContext: " << c.context << "\nVocabulary: " << c.vocab
             << "\nEmbedding width: " << c.hidden << "\nFFN width: " << c.intermediate
             << "\nQuery heads: " << c.heads << "\nKV heads: " << c.kv_heads
             << "\nHead width: " << c.head_width() << "\nKV width: " << c.kv_width()
             << "\nOutput weights: " << (c.tied_output ? "tied" : "separate")
             << "\nEmbedding format: " << model.file().tensor("token_embd.weight").type << '\n';
        return 0;
    }
    if (argc >= 4 && (string_view(argv[1]) == "embed" || string_view(argv[1]) == "logits")) {
        slie::Qwen2 model(argv[2]);
        vector<uint32_t> ids;
        for (int i = 3; i < argc; ++i) {
            auto id = number(argv[i]);
            if (id >= model.config().vocab) throw out_of_range("token ID outside vocabulary: " + string(argv[i]));
            ids.push_back(static_cast<uint32_t>(id));
        }
        if (string_view(argv[1]) == "logits") {
            slie::Sequence sequence(model);
            if (ids.size() > sequence.limit()) throw length_error("prompt exceeds context");
            auto logits=sequence.prefill(ids);
            cout << "token_id\tlogit\n" << setprecision(numeric_limits<float>::max_digits10);
            for (size_t i = 0; i < logits.size(); ++i) cout << i << '\t' << logits[i] << '\n';
            return 0;
        }
        auto width = model.config().hidden;
        if (ids.size() > 16777216 / width) throw length_error("CLI batch exceeds 16M values");
        vector<float> rows(ids.size() * width);
        model.embed(ids, rows);
        cout << setprecision(numeric_limits<float>::max_digits10);
        size_t i = 0;
        for (auto id : ids) {
            cout << id;
            for (uint32_t j = 0; j < width; ++j) cout << '\t' << rows[i++];
            cout << '\n';
        }
        return 0;
    }
    if (argc >= 4 && argc <= 6 && string_view(argv[1]) == "weights") {
        slie::MappedModel model(argv[2]);
        auto start = argc >= 5 ? number(argv[4]) : 0;
        auto size = model.tensor(argv[3]).elements;
        if (start >= size) throw out_of_range("start outside tensor");
        auto count = argc == 6 ? number(argv[5]) : min<uint64_t>(16, size-start);
        if (!count || count > 65536) throw invalid_argument("count must be 1 to 65536");
        vector<float> values(count);
        model.decode(argv[3], start, values);
        cout << "index\tvalue\n" << setprecision(numeric_limits<float>::max_digits10);
        for (float value : values) cout << start++ << '\t' << value << '\n';
        return 0;
    }
    string_view mode = argc > 3 ? argv[3] : "";
    if (argc < 3 || string_view(argv[1]) != "inspect" ||
        !(argc == 3 || (mode == "--metadata" && argc == 4) ||
          (mode == "--tensors" && argc <= 5))) {
        cerr << usage;
        return 2;
    }
    auto m = slie::inspect(argv[2]);
    if (mode == "--tensors") {
        cout << "name\ttype\tshape\telements\toffset\tbytes\n";
        for (const auto& t : m.tensors) {
            if (argc == 5 && t.name.find(argv[4]) == string::npos) continue;
            cout << t.name << '\t' << t.type << '\t';
            for (size_t i = 0; i < t.shape.size(); ++i)
                cout << (i ? "x" : "") << t.shape[i];
            cout << '\t' << t.elements << '\t' << t.offset << '\t' << t.bytes << '\n';
        }
    } else if (mode == "--metadata") {
        for (const auto& [key, value] : m.metadata) cout << key << '\t' << value << '\n';
    } else {
        cout << "GGUF v" << m.version << "\nFile bytes: " << m.file_bytes
             << "\nMetadata entries: " << m.metadata.size()
             << "\nAlignment: " << m.alignment << "\nData offset: " << m.data_offset
             << "\nTensors: " << m.tensors.size() << "\nStored elements: " << m.elements
             << "\nTensor bytes: " << m.tensor_bytes << "\n\n";
        for (const auto& [key, val] : m.metadata)
            if (!key.starts_with("tokenizer.")) cout << key << ": " << val << '\n';
        map<string, size_t> counts;
        for (const auto& t : m.tensors) ++counts[t.type];
        cout << "\nTensor counts\n";
        for (const auto& [name, count] : counts) cout << name << ": " << count << '\n';
    }
} catch (const std::exception& e) {
    std::cerr << "slie: " << e.what() << '\n';
    return 1;
}
