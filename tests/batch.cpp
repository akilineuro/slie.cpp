#include "slie/sequence.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace slie;
using Vec=std::vector<float>;
void compare(const Vec& a,const Vec& b) {
    if (a.empty() || a.size()!=b.size()) throw std::runtime_error("logit extent");
    double sum=0;
    for (size_t j=0; j<a.size(); ++j) sum+=std::pow(double(a[j])-b[j],2);
    auto rmse=std::sqrt(sum/a.size());
    std::cout << "Batch vs sequential RMSE " << rmse << '\n';
    if (!(rmse<0.002) || (std::max_element(a.begin(),a.end())-a.begin())!=
                         (std::max_element(b.begin(),b.end())-b.begin()))
        throw std::runtime_error("batch differs from sequential");
}

int main(int argc,char** argv) {
    if (argc!=2 && argc!=3) return 2;
    auto mode=argc==2 ? Precision::Float : Precision::Q8;
    Qwen2 model(argv[1]);
    Sequence a(model,4,mode), b(model,3,mode), one(model,0,mode), two(model,0,mode);
    Sequence opposite(model,0,mode==Precision::Q8 ? Precision::Float : Precision::Q8);
    const BatchItem mixed[]{{a,1},{opposite,2}};
    try { Sequence::batch(mixed); return 1; } catch (const std::invalid_argument&) {}
    if (a.size() || opposite.size()) return 1;
    const BatchItem items[]{{a,9707},{b,42,false},{a,11},{b,100},{a,1879}};
    auto outputs=Sequence::batch(items);
    if (a.size()!=3 || b.size()!=2 || !outputs[1].empty()) return 1;
    compare(outputs[0],one.step(9707));
    compare(outputs[2],one.step(11));
    compare(outputs[4],one.step(1879));
    two.step(42,false);
    compare(outputs[3],two.step(100));
    const BatchItem invalid[]{{b,3},{a,5},{a,6}};
    try { Sequence::batch(invalid); return 1; } catch (const std::length_error&) {}
    if (a.size()!=3 || b.size()!=2) return 1;
    compare(a.step(0),one.step(0));
    compare(b.step(9),two.step(9));
    a.reset();
    const std::array<std::uint32_t,3> prompt{9707,11,1879};
    compare(a.prefill(prompt),outputs[4]);
    Sequence rollback(model,66,mode);
    std::vector<std::uint32_t> bad(65,42);
    bad.back()=model.config().vocab;
    try { rollback.prefill(bad); return 1; } catch (const std::out_of_range&) {}
    if (rollback.size()) return 1;
    compare(rollback.step(9707),outputs[0]);
    // Future KV rows are populated before parallel attention. A changed
    // suffix in either session must not influence any earlier logits.
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        KVPool pool(model,64,mode,UINT64_MAX,format);
        Sequence left(pool),right(pool);
        std::vector<BatchItem> interleaved;
        for (uint32_t j=0;j<18;++j) {
            interleaved.push_back({left,42+j,j==0 || j>=15});
            interleaved.push_back({right,(j<17 ? 42U : 99U)+j,j==0 || j>=15});
        }
        auto scores=Sequence::batch(interleaved);
        for (size_t j:{0U,15U,16U}) {
            if (scores[2*j].empty() || scores[2*j]!=scores[2*j+1])
                throw std::runtime_error("noncausal parallel attention");
        }
        if (scores[34]==scores[35]) throw std::runtime_error("missing divergent suffix");
        left.reset();
        right.reset();
        for (uint32_t j=0;j<=16;++j) {
            const bool emit=j==0 || j>=15;
            if (mode==Precision::Float && format!=KVFormat::FP32) {
                // Keep the BLAS projection path while advancing one position
                // at a time. Single-vector FP64 accumulation can change the
                // cache rounding boundary before a later query reads it.
                const BatchItem pair[]{{left,42+j,emit},{right,42+j,emit}};
                auto rows=Sequence::batch(pair);
                if (emit) compare(rows[0],scores[2*j]);
            } else {
                auto row=left.step(42+j,emit);
                if (emit) compare(row,scores[2*j]);
            }
        }
    }
}
