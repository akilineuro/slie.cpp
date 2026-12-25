// Experimental greedy decode with a learned prompt-span copy bias.
// The numerical pointer is selected before generation, without an answer key.
#include "slie/metal.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv) try {
    using namespace slie;
    if (argc!=2) throw std::invalid_argument("usage: slie-quantity-copy MODEL");
    Qwen2 model(argv[1]);
    Tokenizer tok(model.file());
    MetalModel gpu(model);
    std::string header;
    if (!(std::cin>>std::quoted(header))) throw std::invalid_argument("missing prefix");
    auto shared=tok.encode(header);
    if (shared.size()%64 || shared.size()+256>model.config().context)
        throw std::invalid_argument("bad prefix");
    MetalKVPool pool(gpu,shared.size()+256,1ULL<<30,shared,kv_format("int4"));
    std::vector<uint32_t> digits;
    for (char c='0';c<='9';++c) {
        auto ids=tok.encode(std::string(1,c));
        if (ids.size()!=1) throw std::invalid_argument("single-token digits required");
        digits.push_back(ids[0]);
    }
    while (std::cin>>std::ws && !std::cin.eof()) {
        std::string path;
        size_t rank,n;
        if (!(std::cin>>std::quoted(path)>>rank>>n) || !rank || rank>32 || rank%2 || n>4096)
            throw std::invalid_argument("invalid batch");
        MetalAdapter::ActivationGate gate;
        for (auto* v:{&gate.minimum,&gate.paired_maximum}) {
            v->resize(rank);
            for (auto& x:*v) if (!(std::cin>>x) || !std::isfinite(x))
                throw std::invalid_argument("invalid gate");
        }
        auto source=FinalDownAdapter::load(model,path);
        auto adapter=std::make_shared<MetalAdapter>(gpu,*source,gate);
        for (size_t row=0;row<n;++row) {
            std::string text;
            int offset;
            if (!(std::cin>>offset>>std::quoted(text)) || offset < -1)
                throw std::invalid_argument("invalid prompt");
            auto ids=tok.encode(header+text);
            if (ids.size()<=shared.size() || ids.size()>shared.size()+224 ||
                !std::equal(shared.begin(),shared.end(),ids.begin()))
                throw std::invalid_argument("bad prompt boundary");
            std::string value;
            if (offset>=0) {
                const auto pos=size_t(offset);
                if (pos>=text.size() || (pos && std::isdigit(static_cast<unsigned char>(text[pos-1]))))
                    throw std::invalid_argument("invalid span start");
                value=text.substr(pos,text.find_first_not_of("0123456789",pos)-pos);
                if (value.empty() || value.size()>3 || value.front()=='0')
                    throw std::invalid_argument("invalid decimal span");
            }
            MetalSequence seq(pool,shared.size()+256,adapter);
            if (!shared.empty()) seq.attach_public_prefix(false);
            auto logits=seq.prefill(std::span<const uint32_t>(ids).subspan(shared.size()));
            size_t copied=0;
            bool done=value.empty();
            for (int i=0;i<32;++i) {
                auto winner=[&] { return uint32_t(std::max_element(logits.begin(),logits.end())-logits.begin()); };
                auto id=winner();
                if (!done && (copied || std::find(digits.begin(),digits.end(),id)!=digits.end())) {
                    if (copied<value.size()) {
                        auto next=digits[value[copied]-'0'];
                        logits[next]+=10.f;
                        id=winner();
                        if (id!=next) done=true;
                        ++copied;
                    } else {
                        for (auto d:digits) logits[d]-=10.f;
                        id=winner();
                        done=true;
                    }
                }
                std::cout<<id<<' ';
                if (tok.stop(id) || tok.piece(id).find('\n')!=std::string_view::npos) break;
                if (i!=31) logits=seq.step(id);
            }
            std::cout<<'\n';
        }
    }
    if (!std::cin.eof()) throw std::runtime_error("input failure");
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
