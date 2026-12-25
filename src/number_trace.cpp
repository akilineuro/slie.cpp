// Inspect a fixed digit decision after an aligned continuation, with or without shared KV.
#include "slie/metal.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
    using namespace slie;
    const bool ablate=argc==3 && std::string_view(argv[2])=="--ablate";
    const bool heads=argc==3 && std::string_view(argv[2])=="--heads";
    if (argc!=2 && !ablate && !heads) throw std::invalid_argument("usage: slie-number-trace MODEL [--ablate|--heads]");
    Qwen2 model(argv[1]);
    if (heads && model.config().layers<21) throw std::invalid_argument("expected at least 21 blocks");
    Tokenizer tok(model.file());
    MetalModel gpu(model);
    std::string header, question, lead;
    bool cached;
    unsigned left,right;
    while (std::cin >> std::ws && !std::cin.eof()) {
        if (!(std::cin >> cached >> left >> right >> std::quoted(header)
                       >> std::quoted(question) >> std::quoted(lead)) ||
            left >= model.config().vocab || right >= model.config().vocab || left == right)
            throw std::invalid_argument("invalid probe");
        auto shared=tok.encode(header), ids=tok.encode(header+question), tail=tok.encode(lead);
        if (tail.empty() || ids.size()<=shared.size() || ids.size()+tail.size()>model.config().context ||
            shared.size()%64 || !std::equal(shared.begin(),shared.end(),ids.begin()))
            throw std::invalid_argument("unaligned prompt or continuation");
        std::cout << shared.size();
        if (!cached) shared.clear();
        MetalKVPool pool(gpu,ids.size()+tail.size()+64,1ULL<<30,shared,kv_format("int4"));
        auto replay=[&](MetalSequence::Probe* change) {
            MetalSequence seq(pool,ids.size()+tail.size());
            if (!shared.empty()) seq.attach_public_prefix(false);
            auto input=std::span<const uint32_t>(ids).subspan(shared.size());
            while (!input.empty()) {
                auto n=std::min<size_t>(64,input.size());
                seq.prefill(input.first(n),false);
                input=input.subspan(n);
            }
            for (size_t i=0;i+1<tail.size();++i) seq.prefill({&tail[i],1},false);
            if (change) {
                auto logits=seq.probe({&tail.back(),1},*change);
                std::cout << ' ' << std::setprecision(9) << logits[left]-logits[right];
                return;
            }
            auto scores=seq.trace_choices(tail.back(),left,right);
            for (const auto& s : scores) std::cout << ' ' << std::setprecision(9) << s.left-s.right;
        };
        if (ablate || heads) {
            // Remove one residual branch only at the aligned digit decision.
            const size_t h=model.config().hidden;
            std::vector<float> trace(3ULL*model.config().layers*h),delta(h);
            MetalSequence::Probe baseline{trace};
            replay(&baseline);
            if (heads) {
                const auto width=model.config().head_width();
                for (size_t block=17;block<=20;++block) {
                    for (size_t head=0;head<model.config().heads;++head) {
                        std::fill(delta.begin(),delta.end(),0.f);
                        for (size_t j=head*width;j<(head+1)*width;++j)
                            delta[j]=-trace[3*block*h+j];
                        MetalSequence::Probe change{{},delta,3*block};
                        replay(&change);
                    }
                }
            } else for (size_t block=1;block<model.config().layers;++block) {
                for (size_t part=1;part<=2;++part) {
                    size_t site=3*block+part;
                    size_t before=part==1 ? site-2 : site-1;
                    for (size_t j=0;j<h;++j)
                        delta[j]=trace[before*h+j]-trace[site*h+j];
                    MetalSequence::Probe change{{},delta,site};
                    replay(&change);
                }
            }
        } else replay(nullptr);
        std::cout << std::endl;
    }
    if (!std::cin.eof()) throw std::runtime_error("bad input");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
