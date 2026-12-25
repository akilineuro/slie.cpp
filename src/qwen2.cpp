#include "slie/qwen2.hpp"
#include "slie/cpu.hpp"
#ifdef SLIE_OFFLINE_SPARSE
#include "sparse_probe.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slie {
namespace {
using namespace std;
template<class T> T field(const Model& m, const string& key) {
    auto it = m.fields.find(key);
    if (it == m.fields.end()) throw runtime_error("missing field: " + key);
    if (auto p = get_if<T>(&it->second)) return *p;
    throw runtime_error("wrong metadata type: " + key);
}

string dimensions(const vector<uint64_t>& shape) {
    string text;
    for (auto d : shape) text += (text.empty() ? "" : "x") + to_string(d);
    return text;
}
}

Qwen2Config validate_qwen2(const Model& m) {
    auto arch = m.metadata.find("general.architecture");
    if (arch == m.metadata.end() || arch->second != "qwen2")
        throw runtime_error("expected general.architecture = qwen2");
    return validate_dense_analysis(m);
}

Qwen2Config validate_dense_analysis(const Model& m) {
    auto arch = m.metadata.find("general.architecture");
    if (arch == m.metadata.end() || (arch->second != "qwen2" && arch->second != "llama" && arch->second != "gemma3"))
        throw runtime_error("unsupported analysis architecture");
    const bool gemma=arch->second=="gemma3";
    const bool llama = arch->second == "llama";
    const auto prefix = arch->second + ".";
    if (llama) {
        // Only dense, bias-free, full-width, unscaled interleaved RoPE.
        for (const auto& [name, value] : m.metadata) {
            if (!name.starts_with(prefix)) continue;
            const auto key = name.substr(prefix.size());
            if (key == "block_count" || key == "context_length" || key == "embedding_length" ||
                key == "feed_forward_length" || key == "attention.head_count" ||
                key == "attention.head_count_kv" || key == "attention.layer_norm_rms_epsilon" ||
                key == "attention.key_length" || key == "attention.value_length" ||
                key == "rope.dimension_count" || key == "rope.freq_base" ||
                key == "vocab_size" || (key == "rope.scaling.type" && value == "none")) continue;
            throw runtime_error("unsupported Llama metadata: " + name);
        }
    }
    auto positive = [&](const string& key) {
        auto v = field<uint32_t>(m, prefix + key);
        if (!v) throw runtime_error("zero " + prefix + key);
        return v;
    };
    auto tokens = field<ArrayInfo>(m, "tokenizer.ggml.tokens");
    if (tokens.element_type != 8 || !tokens.count || tokens.count > numeric_limits<uint32_t>::max())
        throw runtime_error("expected nonempty tokenizer.ggml.tokens string array");
    const auto heads = positive("attention.head_count");
    // Legacy dense Llama exports may omit the KV count for ordinary MHA.
    // The full-width K and V tensors are still validated below.
    const auto kv_heads = llama && !m.metadata.contains(prefix + "attention.head_count_kv")
        ? heads : positive("attention.head_count_kv");
    Qwen2Config c{
        positive("block_count"), positive("context_length"), positive("embedding_length"),
        positive("feed_forward_length"), heads, kv_heads, static_cast<uint32_t>(tokens.count),
        field<float>(m, prefix + "attention.layer_norm_rms_epsilon"),
        m.fields.contains(prefix + "rope.freq_base") ? field<float>(m,prefix + "rope.freq_base") : 10000.f,
        false, gemma ? DenseFamily::Gemma3 : llama ? DenseFamily::Llama : DenseFamily::Qwen2
    };
    if (gemma) {
        c.key_width=positive("attention.key_length");
        c.window=positive("attention.sliding_window");
        // Original Gemma 3 exports omit the family defaults for local RoPE
        // and the period of full attention. Never infer them from model size.
        c.global_period=m.fields.contains(prefix+"attention.sliding_window_pattern")
            ? positive("attention.sliding_window_pattern") : 6;
        if(m.fields.contains(prefix+"rope.freq_base_swa"))
            c.local_base=field<float>(m,prefix+"rope.freq_base_swa");
        if(m.fields.contains(prefix+"rope.scaling.type")) {
            auto type=m.metadata.at(prefix+"rope.scaling.type");
            if(type=="linear") c.global_scale=1.f/field<float>(m,prefix+"rope.scaling.factor");
            else if(type!="none") throw runtime_error("unsupported Gemma rotary scaling");
        }
        if(!isfinite(c.global_scale) || c.global_scale<=0 || !isfinite(c.local_base) ||
           c.local_base<=0 || c.key_width>c.hidden/c.heads || c.window>c.context ||
           m.fields.contains(prefix+"final_logit_softcapping"))
            throw runtime_error("unsupported Gemma attention layout");
    }
    if (!isfinite(c.rms_epsilon) || c.rms_epsilon <= 0 || !isfinite(c.rope_base) || c.rope_base <= 0)
        throw runtime_error("invalid RMS epsilon or RoPE base");
    if ((!gemma && c.hidden % c.heads) || c.heads % c.kv_heads || c.head_width() % 2)
        throw runtime_error("incompatible attention head dimensions");
    if (llama && m.fields.contains("llama.vocab_size") &&
        field<uint32_t>(m,"llama.vocab_size") != c.vocab)
        throw runtime_error("inconsistent Llama vocabulary size");
    for (const auto& key : {prefix + "attention.key_length", prefix + "attention.value_length",
                            prefix + "rope.dimension_count"}) {
        if (m.fields.contains(key) && field<uint32_t>(m, key) != c.head_width())
            throw runtime_error(string("unsupported head width: ") + key);
    }
    for (auto key : {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
                     "tokenizer.ggml.padding_token_id"}) {
        if (!m.fields.contains(key)) continue;
        const auto id = field<uint32_t>(m, key);
        // Older Llama GGUFs use unsigned -1 for absent padding. Analysis
        // consumes explicit token IDs and never inserts padding.
        if (llama && string_view(key) == "tokenizer.ggml.padding_token_id" &&
            id == numeric_limits<uint32_t>::max()) continue;
        if (id >= c.vocab) throw runtime_error(string("out-of-range ") + key);
    }
    if (m.fields.contains("tokenizer.ggml.token_type") &&
        field<ArrayInfo>(m, "tokenizer.ggml.token_type").count != c.vocab)
        throw runtime_error("token_type count differs from vocabulary size");

    map<string, const Tensor*> remaining;
    for (const auto& t : m.tensors) remaining.emplace(t.name, &t);
    auto expect = [&](const string& name, vector<uint64_t> shape) {
        auto it = remaining.find(name);
        if (it == remaining.end()) throw runtime_error("missing tensor: " + name);
        const auto& t = *it->second;
        if (!t.fits_rank(shape.size()) || !std::equal(shape.begin(),shape.end(),t.shape.begin()))
            throw runtime_error(name + ": expected " + dimensions(shape) + ", got " + dimensions(t.shape));
        remaining.erase(it);
    };
    auto h = c.hidden, k = c.kv_width(), f = c.intermediate;
    expect("token_embd.weight", {h, c.vocab});
    expect("output_norm.weight", {h});
    c.tied_output = !remaining.contains("output.weight");
    if (!c.tied_output) expect("output.weight", {h, c.vocab});
    if (c.qkv_bias() && remaining.contains("output.bias")) expect("output.bias", {c.vocab});
    for (uint32_t i = 0; i < c.layers; ++i) {
        const auto b = "blk." + to_string(i) + ".";
        expect(b+"attn_norm.weight", {h});
        expect(b+"attn_q.weight", {h,c.query_width()});
        if (c.qkv_bias()) expect(b+"attn_q.bias", {h});
        expect(b+"attn_k.weight", {h,k});
        if (c.qkv_bias()) expect(b+"attn_k.bias", {k});
        expect(b+"attn_v.weight", {h,k});
        if (c.qkv_bias()) expect(b+"attn_v.bias", {k});
        expect(b+"attn_output.weight", {c.query_width(),h});
        if (gemma) {
            expect(b+"attn_q_norm.weight",{c.head_width()});
            expect(b+"attn_k_norm.weight",{c.head_width()});
            expect(b+"post_attention_norm.weight",{h});
            expect(b+"post_ffw_norm.weight",{h});
        }
        expect(b+"ffn_norm.weight", {h});
        expect(b+"ffn_gate.weight", {h,f});
        expect(b+"ffn_up.weight", {h,f});
        expect(b+"ffn_down.weight", {f,h});
    }
    if (!remaining.empty()) throw runtime_error("unexpected tensor: " + remaining.begin()->first);
    return c;
}

static Qwen2Config executable_layout(const Model& m) {
    const auto arch=m.metadata.find("general.architecture");
    if (arch!=m.metadata.end() && arch->second=="gemma3") return validate_dense_analysis(m);
    return validate_qwen2(m);
}

Qwen2::Qwen2(const filesystem::path& path, TokenOnly)
    : file_(path), config_(validate_dense_analysis(file_.model())) {}

Qwen2::Qwen2(const filesystem::path& path)
#ifdef SLIE_OFFLINE_SPARSE
    : Qwen2(path,Access::Standard) {}

Qwen2::Qwen2(const filesystem::path& path, Access access)
    : file_(path.extension()==".sliesparse" ? path.parent_path()/"model.gguf" : path,
            access==Access::SparseCPU && path.extension()==".sliepack"),
      config_(executable_layout(file_.model())) {
    if (path.extension()==".sliesparse") probe_=make_shared<SparseProbe>(file_,path);
    if (path.extension()==".sliepack") {
        if (access!=Access::SparseCPU) throw invalid_argument("unsupported sparse checkpoint path");
        probe_=make_shared<SparseProbe>(file_,file_.packed_probe());
    }
}
#else
    : file_(path), config_(executable_layout(file_.model())) {}
#endif

void Qwen2::embed(span<const uint32_t> ids, span<float> output) const {
    auto h = config_.hidden;
    if (output.size() % h || output.size() / h != ids.size())
        throw invalid_argument("embedding buffer must contain hidden width floats per token");
    for (auto id : ids)
        if (id >= config_.vocab) throw out_of_range("token ID outside vocabulary: " + to_string(id));
    for (auto id : ids) {
        file_.decode("token_embd.weight", uint64_t(id)*h, output.first(h));
        if(config_.sandwich()) for(float& x:output.first(h)) x*=sqrtf(float(h));
        output = output.subspan(h);
    }
}

AttentionInputs Qwen2::project_qkv(uint32_t layer, span<const float> hidden) const {
    if (layer >= config_.layers) throw out_of_range("invalid Qwen2 layer");
    if (hidden.size() != config_.hidden) throw invalid_argument("invalid hidden state width");

    const auto prefix = "blk." + to_string(layer) + ".attn_";
    vector<float> scale(config_.hidden);
    file_.decode(prefix + "norm.weight", 0, scale);
    AttentionInputs result;
    result.normalized = cpu::rms_norm(hidden, scale, config_.rms_epsilon);
    auto project = [&](const string& name, uint32_t width) {
        vector<float> bias(config_.qkv_bias() ? width : 0);
        if (config_.qkv_bias()) file_.decode(prefix + name + ".bias", 0, bias);
        return cpu::matvec(file_, prefix + name + ".weight", result.normalized, bias);
    };
    result.query = project("q", config_.hidden);
    result.key = project("k", config_.kv_width());
    result.value = project("v", config_.kv_width());
    return result;
}
}
