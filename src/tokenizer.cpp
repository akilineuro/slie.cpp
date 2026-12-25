#include "slie/tokenizer.hpp"
#include "llama_spm.hpp"
#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <unordered_map>

namespace slie {
using namespace std;
namespace {
using Id = uint32_t;
uint64_t pair_key(Id a, Id b) { return (uint64_t(a)<<32) | b; }

vector<string_view> strings(const MappedModel& file, const string& key) {
    const auto& info = get<ArrayInfo>(file.model().fields.at(key));
    if (info.element_type != 8 || info.count > 2000000) throw runtime_error("invalid tokenizer array: "+key);
    auto raw = file.array_bytes(key);
    vector<string_view> values;
    values.reserve(info.count);
    for (size_t i = 0; i < info.count; ++i) {
        uint64_t n;
        if (raw.size() < sizeof(n)) throw runtime_error("truncated string array");
        memcpy(&n, raw.data(), sizeof(n));
        raw = raw.subspan(sizeof(n));
        if (n == 0 || n > raw.size()) throw runtime_error("invalid BPE string");
        values.emplace_back(reinterpret_cast<const char*>(raw.data()), n);
        raw = raw.subspan(n);
    }
    return values;
}

// Inverse GPT-2 byte alphabet. Nonprinting bytes occupy code points from U+0100.
string bytes_for(string_view text) {
    static const auto inverse = [] {
        array<int, 512> table;
        table.fill(-1);
        size_t next = 256;
        for (size_t i = 0; i < 256; ++i) {
            bool keep = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
            table[keep ? i : next++] = int(i);
        }
        return table;
    }();
    string out;
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned cp = uint8_t(text[i]);
        if (cp >= 128) {
            if (cp < 194 || cp > 199 || ++i == text.size() || (text[i] & 192) != 128)
                throw runtime_error("unsupported BPE alphabet");
            cp = ((cp & 31)<<6) | (text[i] & 63);
        }
        if (inverse[cp] < 0) throw runtime_error("invalid BPE byte");
        out.push_back(char(inverse[cp]));
    }
    return out;
}

pcre2_code* split_pattern() {
    static constexpr auto pattern = R"q((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)q";
    int error;
    PCRE2_SIZE offset;
    auto code = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern), PCRE2_ZERO_TERMINATED,
                              PCRE2_UTF|PCRE2_UCP, &error, &offset, nullptr);
    if (!code) throw runtime_error("cannot compile Qwen2 tokenizer pattern");
    return code;
}
}

struct Tokenizer::Impl {
    struct Merge { Id rank, result; };
    unordered_map<uint64_t, Merge> merges;
    vector<string> pieces;
    vector<Id> specials, user_defined;
    unique_ptr<detail::LlamaSpm> spm;
    string public_text;
    size_t stable_bytes=0;
    bool stable_special=false,gemma=false;
    vector<Id> stable_ids;
    array<Id, 256> singles;
    Id eos, end_text, bos=UINT32_MAX;
    unique_ptr<pcre2_code, decltype(&pcre2_code_free)> pattern{split_pattern(),pcre2_code_free};

    explicit Impl(const MappedModel& file) {
        const auto& meta = file.model().metadata;
        gemma=meta.at("general.architecture")=="gemma3";
        if (gemma || meta.at("general.architecture") == "llama") {
            if (meta.at("tokenizer.ggml.model") != "llama")
                throw runtime_error("unsupported Llama tokenizer model");
            spm = make_unique<detail::LlamaSpm>(file, strings(file,"tokenizer.ggml.tokens"), pieces, specials);
            bos = get<Id>(file.model().fields.at("tokenizer.ggml.bos_token_id"));
            end_text = eos = get<Id>(file.model().fields.at("tokenizer.ggml.eos_token_id"));
            if(gemma) {
                auto types=file.array_bytes("tokenizer.ggml.token_type");
                for(auto id:specials) {
                    if(pieces[id]=="<end_of_turn>") end_text=id;
                    if(int(types[id*4])==4) user_defined.push_back(id);
                }
            }
            return;
        }
        if (meta.at("tokenizer.ggml.model") != "gpt2" || meta.at("tokenizer.ggml.pre") != "qwen2")
            throw runtime_error("expected Qwen2 byte-level BPE");
        auto vocab = strings(file,"tokenizer.ggml.tokens");
        auto types = file.array_bytes("tokenizer.ggml.token_type");
        if (types.size()!=4*vocab.size() ||
            get<ArrayInfo>(file.model().fields.at("tokenizer.ggml.token_type")).element_type!=5)
            throw runtime_error("invalid token types");
        unordered_map<string_view, Id> ids;
        pieces.resize(vocab.size());
        singles.fill(UINT32_MAX);
        eos = get<Id>(file.model().fields.at("tokenizer.ggml.eos_token_id"));
        end_text = eos;
        for (Id i=0; i<vocab.size(); ++i) {
            int32_t type;
            memcpy(&type, types.data()+4*i, 4);
            if (type == 1) {
                pieces[i] = bytes_for(vocab[i]);
                if (!ids.emplace(vocab[i],i).second) throw runtime_error("duplicate token");
                if (pieces[i].size()==1) singles[uint8_t(pieces[i][0])] = i;
            } else {
                pieces[i] = vocab[i];
                if (type == 3 || type == 4) specials.push_back(i);
                if (type == 4) user_defined.push_back(i);
                if (vocab[i]=="<|endoftext|>") end_text=i;
            }
        }
        if (ranges::find(singles, UINT32_MAX)!=singles.end() || eos>=vocab.size())
            throw runtime_error("incomplete byte alphabet or invalid EOS");
        auto rules = strings(file,"tokenizer.ggml.merges");
        merges.reserve(rules.size());
        for (Id i=0; i<rules.size(); ++i) {
            auto rule=rules[i];
            auto sep=rule.find(' ');
            if (sep==string_view::npos) throw runtime_error("malformed BPE merge");
            auto a=rule.substr(0,sep), b=rule.substr(sep+1);
            auto result = ids.at(string(a)+string(b));
            merges.emplace(pair_key(ids.at(a),ids.at(b)),Merge{i,result});
        }
    }

    // Choose the earliest marker, preferring the longest at a tie.
    pair<size_t,Id> next_marker(string_view input,bool special) const {
        size_t end=input.size();
        Id found=UINT32_MAX;
        for (auto id : (special ? specials : user_defined)) {
            auto pos=input.find(pieces[id]);
            if (pos<end || (pos==end && found!=UINT32_MAX && pieces[id].size()>pieces[found].size())) {
                found=id;
                end=pos;
            }
        }
        return {end,found};
    }

    void merge_piece(string_view word, vector<Id>& out) const {
        struct Node { Id id; size_t prev, next; };
        struct Candidate {
            Id rank;
            size_t left, right;
            Id result;
            auto operator<=>(const Candidate&) const = default;
        };
        const size_t n=word.size();
        if (n==1) { out.push_back(singles[uint8_t(word[0])]); return; }
        vector<Node> nodes;
        nodes.reserve(n);
        for (size_t i=0; i<n; ++i) nodes.push_back({singles[uint8_t(word[i])], i ? i-1 : n,i+1});
        priority_queue<Candidate,vector<Candidate>,greater<>> queue;
        auto add = [&](size_t i) {
            if (i==n || nodes[i].next==n) return;
            size_t j=nodes[i].next;
            auto m=merges.find(pair_key(nodes[i].id,nodes[j].id));
            if (m!=merges.end()) queue.push({m->second.rank,i,j,m->second.result});
        };
        for (size_t i=0; i<n; ++i) add(i);
        while (!queue.empty()) {
            auto [rank,i,j,result] = queue.top();
            queue.pop();
            if (nodes[i].next!=j) continue;
            auto m=merges.find(pair_key(nodes[i].id,nodes[j].id));
            if (m==merges.end() || m->second.rank!=rank) continue;
            auto next=nodes[j].next;
            nodes[i].id=result;
            nodes[i].next=next;
            nodes[j].next=n;
            if (next!=n) nodes[next].prev=i;
            add(nodes[i].prev);
            add(i);
        }
        for (size_t i=0; i<n; i=nodes[i].next) out.push_back(nodes[i].id);
    }
};

Tokenizer::Tokenizer(const MappedModel& f) : impl_(make_unique<Impl>(f)) {}
Tokenizer::Tokenizer(const MappedModel& f,string_view text) : Tokenizer(f,text,false) {}
Tokenizer::Tokenizer(const MappedModel& f,string_view text,bool special) : Tokenizer(f) {
    if (impl_->spm) return; // Recompute across the text boundary for score-based merges.
    if (special) {
        // A completed marker ends a BPE segment. A suffix can only change a
        // prior match if it completes a marker that began in public text.
        // Never cut past the earliest such potential start.
        size_t safe=text.size();
        for (auto id:impl_->specials) {
            auto marker=piece(id);
            for (size_t n=min(text.size(),marker.size()-1);n;--n) {
                if (text.ends_with(marker.substr(0,n))) {
                    safe=min(safe,text.size()-n);
                    break;
                }
            }
        }
        size_t cut=0;
        while (cut<safe) {
            auto [offset,id]=impl_->next_marker(text.substr(cut),true);
            if (id==UINT32_MAX) break;
            size_t end=cut+offset+piece(id).size();
            if (end>safe) break;
            cut=end;
        }
        if (cut) {
            impl_->stable_ids=encode(text.substr(0,cut),true);
            impl_->stable_special=true;
            impl_->public_text=text;
            impl_->stable_bytes=cut;
        }
        return;
    }
    // Qwen2 splits each digit individually. It also splits "a b" before
    // the space. Neither boundary can change when more text follows.
    // Keep enough original bytes after the cut that an appended suffix
    // cannot complete a user-defined marker starting before the cut.
    size_t guard=2;
    for (auto id:impl_->user_defined) {
        auto marker=piece(id);
        if (text.find(marker)!=string_view::npos) return;
        guard=max(guard,marker.size());
    }
    if (text.size()<=guard) return;
    auto letter=[](char c){ return ('a'<=c && c<='z') || ('A'<=c && c<='Z'); };
    for (size_t cut=text.size()-guard;cut;--cut) {
        char prev=text[cut-1];
        if (('0'<=prev && prev<='9') ||
            (letter(prev) && text[cut]==' ' && letter(text[cut+1]))) {
            impl_->stable_ids=encode(text.substr(0,cut));
            impl_->stable_bytes=cut;
            impl_->public_text=text;
            break;
        }
    }
}
size_t Tokenizer::cached_prefix_bytes() const noexcept { return impl_->stable_bytes; }
Tokenizer::~Tokenizer() = default;
string_view Tokenizer::piece(Id id) const { return impl_->pieces.at(id); }
bool Tokenizer::stop(Id id) const { return id==impl_->eos || id==impl_->end_text; }

string Tokenizer::decode(span<const Id> ids) const {
    string text;
    for (size_t i=0; i<ids.size(); ++i) {
        auto bytes = piece(ids[i]);
        if (impl_->spm && !impl_->gemma && i==0 && bytes.starts_with(' ')) bytes.remove_prefix(1);
        text.append(bytes);
    }
    return text;
}

Tokenizer::Encoding Tokenizer::encode_prompt_split(string_view input, bool special) const {
    auto parts = encode_split(input,special);
    if (impl_->spm && !input.empty()) {
        // The score-based path re-encodes the whole string across prefix boundaries.
        if (!parts.shared.empty()) throw logic_error("unexpected split SentencePiece input");
        auto& ids = parts.suffix;
        if (!ids.empty() && ids.front()!=impl_->bos) ids.insert(ids.begin(),impl_->bos);
    }
    return parts;
}

vector<Id> Tokenizer::encode_prompt(string_view input, bool special) const {
    auto parts=encode_prompt_split(input,special);
    if (!parts.shared.empty())
        parts.suffix.insert(parts.suffix.begin(),parts.shared.begin(),parts.shared.end());
    return std::move(parts.suffix);
}

vector<Id> Tokenizer::encode(string_view input, bool special) const {
    auto parts=encode_split(input,special);
    if (!parts.shared.empty())
        parts.suffix.insert(parts.suffix.begin(),parts.shared.begin(),parts.shared.end());
    return std::move(parts.suffix);
}

Tokenizer::Encoding Tokenizer::encode_split(string_view input, bool special) const {
    Encoding result;
    // Match the complete operator text, then encode the unstable tail together
    // with the private bytes. Do not reuse cached IDs across marker modes.
    if (impl_->stable_bytes && special==impl_->stable_special && input.starts_with(impl_->public_text)) {
        result.shared=impl_->stable_ids;
        input.remove_prefix(impl_->stable_bytes);
    }
    auto& ids=result.suffix;
    if (input.empty()) return result;
    if (impl_->spm) {
        while (!input.empty()) {
            auto [end,found] = impl_->next_marker(input,special);
            impl_->spm->encode(input.substr(0,end),ids);
            if (found==UINT32_MAX) break;
            ids.push_back(found);
            input.remove_prefix(end+piece(found).size());
        }
        return result;
    }
    auto code = impl_->pattern.get();
    unique_ptr<pcre2_match_data,decltype(&pcre2_match_data_free)> match(
        pcre2_match_data_create_from_pattern(code,nullptr), pcre2_match_data_free);
    if (!match) throw bad_alloc();
    while (!input.empty()) {
        const auto [end,found]=impl_->next_marker(input,special);
        for (size_t pos=0; pos<end;) {
            // PCRE2 validates the entire chunk at position zero.
            int rc=pcre2_match(code,reinterpret_cast<PCRE2_SPTR>(input.data()),end,pos,
                               PCRE2_ANCHORED | (pos ? PCRE2_NO_UTF_CHECK : 0),match.get(),nullptr);
            if (rc<0) throw invalid_argument("invalid UTF-8 or tokenizer match failure");
            auto next=pcre2_get_ovector_pointer(match.get())[1];
            if (next<=pos) throw runtime_error("empty tokenizer match");
            impl_->merge_piece(input.substr(pos,next-pos),ids);
            pos=next;
        }
        input.remove_prefix(end);
        if (found!=UINT32_MAX) {
            ids.push_back(found);
            input.remove_prefix(piece(found).size());
        }
    }
    return result;
}
}
