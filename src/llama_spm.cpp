#include "llama_spm.hpp"
#include "slie/qwen2.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <queue>
#include <stdexcept>

namespace slie::detail {
using namespace std;
namespace {
using Id = uint32_t;
constexpr string_view space = "\xe2\x96\x81";

// Reject broken sequences, overlong forms, surrogates and values above U+10FFFF.
size_t width(string_view s) {
    const auto a = uint8_t(s[0]);
    if (a < 0x80) return 1;
    const size_t n = a < 0xe0 ? 2 : a < 0xf0 ? 3 : 4;
    if (a < 0xc2 || a > 0xf4 || s.size() < n) throw invalid_argument("invalid UTF-8");
    const auto b = uint8_t(s[1]);
    if ((a == 0xe0 && b < 0xa0) || (a == 0xed && b >= 0xa0) ||
        (a == 0xf0 && b < 0x90) || (a == 0xf4 && b >= 0x90))
        throw invalid_argument("invalid UTF-8");
    for (size_t i=1; i<n; ++i)
        if ((s[i] & 0xc0) != 0x80) throw invalid_argument("invalid UTF-8");
    return n;
}

string unescape(string_view s) {
    string result;
    result.reserve(s.size());
    while (!s.empty()) {
        const size_t n = width(s);
        if (s.starts_with(space)) result.push_back(' ');
        else result.append(s.substr(0,n));
        s.remove_prefix(n);
    }
    return result;
}

unsigned digit(char c) {
    constexpr string_view hex = "0123456789ABCDEF";
    const auto i = hex.find(c);
    if (i == string_view::npos) throw runtime_error("invalid Llama byte token");
    return unsigned(i);
}
}

LlamaSpm::LlamaSpm(const MappedModel& file, span<const string_view> vocabulary,
                   vector<string>& pieces, vector<Id>& specials) {
    const auto& model = file.model();
    const bool gemma=validate_dense_analysis(model).sandwich();
    prefix_=!gemma;
    for (const auto& [key, value] : model.metadata) {
        if (!key.starts_with("tokenizer.")) continue;
        const string_view name = string_view(key).substr(10);
        if (gemma && (name=="chat_template" || (name=="ggml.pre" && value=="default") ||
            (name=="ggml.add_bos_token" && value=="true") ||
            (name=="ggml.add_eos_token" && value=="false") ||
            (name=="ggml.add_space_prefix" && value=="false"))) continue;
        if (name=="ggml.model" || name=="ggml.tokens" || name=="ggml.scores" ||
            name=="ggml.token_type" || name=="ggml.unknown_token_id" ||
            name=="ggml.bos_token_id" || name=="ggml.eos_token_id" ||
            name=="ggml.padding_token_id" || name=="ggml.seperator_token_id" ||
            (!gemma && name=="ggml.add_space_prefix" && value=="true")) continue;
        throw runtime_error("unsupported Llama tokenizer field: " + key);
    }
    const auto& fields = model.fields;
    const auto count = vocabulary.size();
    const auto scores = get<ArrayInfo>(fields.at("tokenizer.ggml.scores"));
    if (scores.count != count || scores.element_type != 6 ||
        get<ArrayInfo>(fields.at("tokenizer.ggml.token_type")).element_type != 5)
        throw runtime_error("invalid Llama tokenizer arrays");
    const auto bos = get<Id>(fields.at("tokenizer.ggml.bos_token_id"));
    const auto eos = get<Id>(fields.at("tokenizer.ggml.eos_token_id"));
    const auto unk = get<Id>(fields.at("tokenizer.ggml.unknown_token_id"));
    if (bos == eos || unk == bos || unk == eos || unk >= count)
        throw runtime_error("invalid Llama control IDs");
    auto types = file.array_bytes("tokenizer.ggml.token_type");
    scores_.resize(count);
    memcpy(scores_.data(), file.array_bytes("tokenizer.ggml.scores").data(), count*sizeof(float));
    pieces.resize(count);
    bytes_.fill(UINT32_MAX);
    for (Id i=0; i<count; ++i) {
        int32_t type;
        memcpy(&type, types.data()+4*i, 4);
        const auto token = vocabulary[i];
        if (!isfinite(scores_[i]) || token.size()>4096)
            throw runtime_error("invalid Llama token or score");
        if (gemma && (type==3 || type==4)) {
            if(token.empty()) throw runtime_error("empty special token");
            pieces[i]=token;
            specials.push_back(i);
        } else if (i == bos || i == eos || i == unk) {
            if (type != (i==unk ? 2 : 3) || token != (i==unk ? "<unk>" : i==bos ? "<s>" : "</s>"))
                throw runtime_error("unsupported Llama control");
            pieces[i] = token;
            specials.push_back(i);
        } else if (type == 6) {
            if (token.size()!=6 || !token.starts_with("<0x") || token.back()!='>')
                throw runtime_error("invalid Llama byte token");
            const unsigned b = digit(token[3])*16 + digit(token[4]);
            if (bytes_[b]!=UINT32_MAX) throw runtime_error("duplicate Llama byte");
            bytes_[b]=i;
            pieces[i].assign(1,char(b));
        } else if (type == 1 && token.find(' ')==string_view::npos) {
            pieces[i] = unescape(token);
            if (!normal_.emplace(pieces[i],i).second) throw runtime_error("duplicate Llama token");
            longest_ = max(longest_, pieces[i].size());
        } else throw runtime_error("unsupported Llama token type or whitespace");
    }
    if (ranges::find(bytes_,UINT32_MAX)!=bytes_.end() || !normal_.contains(" "))
        throw runtime_error("incomplete Llama tokenizer");
}

void LlamaSpm::encode(string_view text, vector<Id>& out) const {
    if (text.empty()) return;
    string buffer = prefix_ ? " " : "";
    buffer += unescape(text);
    string_view s(buffer);
    // Nodes are byte ranges linked in source order. A queued pair goes stale
    // if either boundary has moved since its score was read.
    struct Node { size_t start, end, prev, next; };
    struct Pair {
        float score;
        size_t left, right, end;
        bool operator<(const Pair& other) const {
            return score == other.score ? left > other.left : score < other.score;
        }
    };
    vector<Node> nodes;
    nodes.reserve(s.size());
    for (size_t i=0; i<s.size();) {
        const auto end = i + width(s.substr(i));
        const size_t k = nodes.size();
        nodes.push_back({i,end,k ? k-1 : SIZE_MAX,k+1});
        i = end;
    }
    priority_queue<Pair> queue;
    auto offer = [&](size_t i) {
        if (i>=nodes.size()) return;
        const auto j = nodes[i].next;
        if (j>=nodes.size()) return;
        const auto length = nodes[j].end - nodes[i].start;
        if (length > longest_) return;
        auto it = normal_.find(s.substr(nodes[i].start,length));
        if (it!=normal_.end()) queue.push({scores_[it->second],i,j,nodes[j].end});
    };
    for (size_t i=0;i<nodes.size();++i) offer(i);
    while (!queue.empty()) {
        const auto [score,i,j,end] = queue.top();
        queue.pop();
        if (nodes[i].next!=j || nodes[j].end!=end) continue;
        const auto next = nodes[j].next;
        nodes[i].end = end;
        nodes[i].next = next;
        nodes[j].next = SIZE_MAX;
        if (next<nodes.size()) nodes[next].prev=i;
        offer(nodes[i].prev);
        offer(i);
    }
    for (size_t i=0;i<nodes.size();i=nodes[i].next) {
        auto piece = s.substr(nodes[i].start,nodes[i].end-nodes[i].start);
        auto it = normal_.find(piece);
        if (it!=normal_.end()) out.push_back(it->second);
        else for (char c : piece) out.push_back(bytes_[uint8_t(c)]);
    }
}
}
