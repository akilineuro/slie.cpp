#include "slie/metal.hpp"
#include "slie/cpu.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace slie;
using IDs=std::vector<uint32_t>;
using Vec=std::vector<float>;
namespace fs=std::filesystem;

static void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Test nonzero changes across the vocabulary, including the final row.
static LoRA factors(const Qwen2Config& c,size_t rank,float alpha) {
    LoRA head(c.hidden,c.vocab,rank,alpha,17+rank);
    auto data=head.weights();
    for (size_t i=0;i<data.b.size();++i)
        data.b[i]=float(int(i%29)-14)/48.f;
    return LoRA(c.hidden,c.vocab,rank,alpha,std::move(data));
}

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model);
    auto tmp=(fs::temp_directory_path()/"slie-head-XXXXXX").string();
    check(mkdtemp(tmp.data()),"temporary directory");
    struct Cleanup {
        fs::path path;
        ~Cleanup(){ std::error_code ec; fs::remove_all(path,ec); }
    } dir{tmp};
    auto upload=[&](const LoRA& layer) {
        auto path=dir.path/"fixture.slie";
        OutputAdapter::save(model,path,layer,{});
        auto local=OutputAdapter::load(model,path);
        fs::remove(path);
        return std::make_shared<const MetalAdapter>(gpu,*local);
    };
    auto a=factors(model.config(),3,1.5f),b=factors(model.config(),5,8.f);
    auto first=upload(a),second=upload(b);
    {
        MetalModel other(model);
        try {
            MetalSequence bad(other,64,KVFormat::FP32,first);
            throw std::runtime_error("foreign GPU factors accepted");
        } catch (const std::invalid_argument&) {}
    }
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        MetalKVPool pool(gpu,256,1ULL<<30,{},format);
        MetalSequence left(pool,64),right(pool,64),solo(pool,64);
        const size_t width=model.config().intermediate;
        IDs x{42,71,92,33,1,987,17,65},y{49,17,71,31,23};
        std::vector<MetalPrompt> batch{{left,x},{right,y}};
        Vec features(2*width),single(width);
        try {
            MetalSequence::capture_down_batch(batch,single);
            throw std::runtime_error("accepted truncated down features");
        } catch (const std::invalid_argument&) {}
        check(!left.size() && !right.size() && !pool.stats().used_tokens,"capture mutated KV");
        MetalSequence::capture_down_batch(batch,features);
        check(left.size()==x.size() && right.size()==y.size(),"wrong down capture length");
        left.reset();
        right.reset();
        const auto rows=MetalSequence::capture_final_down(batch);
        check(rows.size()==2,"missing Metal training row");
        left.reset();
        right.reset();
        Vec normalized(2*model.config().hidden),scale(model.config().hidden);
        model.file().decode("output_norm.weight",0,scale);
        MetalSequence::capture_batch(batch,normalized);
        for (size_t i=0;i<2;++i) {
            const auto& row=rows[i];
            check(row.activation.size()==width && row.residual.size()==scale.size(),"training dimensions");
            check(std::equal(row.activation.begin(),row.activation.end(),features.begin()+std::ptrdiff_t(i*width)),
                  "changed activation");
            auto actual=cpu::rms_norm(row.residual,scale,model.config().rms_epsilon);
            for (size_t j=0;j<scale.size();++j)
                check(std::abs(actual[j]-normalized[i*scale.size()+j])<.001f,"training residual");
            solo.reset();
            auto ids=batch[i].tokens;
            MetalPrompt item{solo,ids};
            MetalSequence::capture_down_batch({&item,1},single);
            auto compare=[&](const Vec& expected,double tolerance) {
                double diff=0,scale=0;
                for (size_t j=0;j<width;++j) {
                    const double d=double(features[i*width+j])-expected[j];
                    diff+=d*d;
                    scale+=double(expected[j])*expected[j];
                }
                std::cout<<"down activation relative L2 "<<std::sqrt(diff/scale)<<'\n';
                check(scale>0 && diff<scale*tolerance*tolerance,"down activation mismatch");
            };
            compare(single,1e-4);
            if (format==KVFormat::FP32) {
                Sequence cpu(model);
                std::vector<BatchItem> inputs;
                for (size_t j=0;j<ids.size();++j)
                    inputs.push_back({cpu,ids[j],j+1==ids.size()});
                compare(Sequence::capture_final_down(inputs).at(0).activation,1e-3);
            }
        }
    }
    const IDs prompt{42,71,92,33,1,987,17,65};
    {
        MetalKVPool pool(gpu,256,1ULL<<30,{},KVFormat::BF16);
        MetalSequence left(pool,64),right(pool,64),edited(pool,64,first),other(pool,64,second);
        const size_t h=model.config().hidden;
        for (size_t length:{1u,8u,54u}) {
            IDs x(length,17),y(length,49);
            std::vector<MetalPrompt> batch{{left,x},{right,y},{edited,x},{other,y}};
            Vec hidden(4*h);
            try {
                MetalSequence::capture_batch(batch,std::span(hidden).first(4*h-1));
                throw std::runtime_error("accepted partial feature buffer");
            } catch (const std::invalid_argument&) {}
            check(pool.stats().used_tokens==0,"invalid capture committed KV");
            auto rows=MetalSequence::capture_batch(batch,hidden);
            check(std::equal(hidden.begin(),hidden.begin()+2*h,hidden.begin()+2*h),
                  "adapter changed frozen features");
            check(!std::equal(hidden.begin(),hidden.begin()+h,hidden.begin()+h),"lost feature row");
            for (size_t i=0;i<2;++i) {
                auto scores=rows[i];
                (i==0 ? a : b).add(std::span(hidden).subspan(i*h,h),scores);
                for (size_t j=0;j<scores.size();++j)
                    check(std::abs(scores[j]-rows[i+2][j])<0.0001f,"feature projection mismatch");
            }
            for (auto& item:batch) item.session.reset();
            check(MetalSequence::prefill_batch(batch)==rows,"capture altered logits");
            for (auto& item:batch) item.session.reset();
        }
    }
    Sequence cpu(model,64);
    std::vector<BatchItem> items;
    for (auto token:prompt) items.push_back({cpu,token,false});
    items.back().logits=true;
    Vec features;
    auto base=Sequence::batch(items,&features).back();
    MetalSequence frozen(gpu,64);
    auto reference=frozen.prefill(prompt);
    for (float sign:{-1.f,1.f}) {
        auto direction=features;
        double norm=0;
        for (float x:direction) norm+=double(x)*x;
        for (float& x:direction) x=float(x*sign/norm);
        Vec target(model.config().vocab,0);
        target.back()=1;
        LoRA edit(direction.size(),target.size(),1,1,LoRA::Factors{direction,target},LoRA::Mode::PositiveMargin);
        MetalSequence adapted(gpu,64,KVFormat::FP32,upload(edit));
        auto actual=adapted.prefill(prompt);
        for (size_t i=0;i<actual.size();++i) {
            auto expected=(sign>0 && i==actual.size()-1) ? 1.f : 0.f;
            check(std::abs(actual[i]-reference[i]-expected)<.001f,"incorrect rectified Metal delta");
        }
        Vec pair=direction,outputs(2*target.size());
        for (float x:direction) pair.push_back(-2*x);
        outputs[0]=outputs.back()=1;
        LoRA multi(direction.size(),target.size(),2,2,LoRA::Factors{pair,outputs},LoRA::Mode::PositiveMargin);
        MetalSequence together(gpu,64,KVFormat::FP32,upload(multi));
        auto observed=together.prefill(prompt);
        auto expected=base;
        multi.add(features,expected);
        for (size_t i=0;i<observed.size();++i)
            check(std::abs((observed[i]-reference[i])-(expected[i]-base[i]))<.002f,"multi-token Metal delta");
        outputs.back()=-1;
        LoRA signed_pair(direction.size(),target.size(),2,2,LoRA::Factors{pair,outputs},LoRA::Mode::SignedMargin);
        MetalSequence lowered(gpu,64,KVFormat::FP32,upload(signed_pair));
        observed=lowered.prefill(prompt);
        expected=base;
        signed_pair.add(features,expected);
        for (size_t i=0;i<observed.size();++i)
            check(std::abs((observed[i]-reference[i])-(expected[i]-base[i]))<.002f,"signed Metal delta");
        for (float threshold:{.75f,1.25f}) {
            LoRA gated(direction.size(),target.size(),2,2,LoRA::Factors{pair,outputs},
                       LoRA::Mode::SignedMargin,LoRA::Gate{0,threshold});
            MetalSequence filtered(gpu,64,KVFormat::FP32,upload(gated));
            observed=filtered.prefill(prompt);
            expected=base;
            gated.add(features,expected);
            for (size_t i=0;i<observed.size();++i)
                check(std::abs((observed[i]-reference[i])-(expected[i]-base[i]))<.002f,"gated Metal delta");
        }
    }
    for (const auto& head : {first,second}) {
        const auto& layer=head==first ? a : b;
        MetalSequence adapted(gpu,64,KVFormat::FP32,head);
        auto actual=adapted.prefill(prompt);
        auto expected=base;
        layer.add(features,expected);
        double error=0,norm=0;
        for (size_t i=0;i<base.size();++i) {
            double delta=expected[i]-base[i];
            norm+=delta*delta;
            error+=std::pow((actual[i]-reference[i])-delta,2);
        }
        double rmse=std::sqrt(error/base.size());
        std::cout<<"rank="<<layer.rank()<<" CPU vs Metal adapter delta RMSE="<<rmse<<std::endl;
        check(norm>1 && rmse<0.001 && error<norm*0.001,"wrong adapter projection");
    }
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        IDs prefix(64,42);
        MetalKVPool pool(gpu,384,UINT64_MAX,prefix,format);
        {
            std::vector<MetalAdapter::Ptr> heads{second,{},first,second,first};
            std::vector<std::unique_ptr<MetalSequence>> live,standalone;
            std::vector<IDs> ids(heads.size(),prefix);
            std::vector<MetalPrompt> prompts;
            std::vector<MetalDecode> steps;
            for (size_t i=0;i<heads.size();++i) {
                live.push_back(std::make_unique<MetalSequence>(pool,128,heads[i]));
                standalone.push_back(std::make_unique<MetalSequence>(gpu,128,format,heads[i]));
                ids[i].insert(ids[i].end(),4+i,uint32_t(61+i));
                prompts.push_back({*live[i],ids[i]});
                steps.push_back({*live[i],uint32_t(i+78)});
            }
            auto scores=MetalSequence::prefill_batch(prompts);
            for (size_t i=0;i<heads.size();++i)
                check(scores[i]==standalone[i]->prefill(ids[i]),"mixed prefill mismatch");
            auto next=MetalSequence::decode(steps);
            for (size_t i=0;i<heads.size();++i)
                check(next[i]==standalone[i]->step(steps[i].token),"mixed decode mismatch");
            check(pool.stats().hits==320 && pool.stats().used_tokens==384,"prefix duplication");
            for (auto& seq:live) seq->reset();
            IDs watch{uint32_t(model.config().vocab-1),0,17};
            Vec observed(watch.size()*heads.size());
            auto verify_scores=[&](const std::vector<Vec>& expected) {
                for (size_t i=0;i<heads.size();++i)
                    for (size_t j=0;j<watch.size();++j)
                        check(observed[i*watch.size()+j]==expected[i][watch[j]],
                              "watched adapter scores differ from full logits");
            };
            auto winners=MetalSequence::greedy_batch(prompts,heads.size(),watch,observed);
            verify_scores(scores);
            for (size_t i=0;i<heads.size();++i) {
                check(winners.at(i)==std::max_element(scores[i].begin(),scores[i].end())-scores[i].begin(),
                      "greedy adapter result differs from logits");
                prompts[i].tokens={&steps[i].token,1};
            }
            winners=MetalSequence::greedy_batch(prompts,heads.size(),watch,observed);
            verify_scores(next);
            for (size_t i=0;i<heads.size();++i)
                check(winners.at(i)==std::max_element(next[i].begin(),next[i].end())-next[i].begin(),
                      "greedy adapter continuation differs from logits");
        }
        check(pool.stats().used_tokens==64,"private pages leaked");
        {
            MetalSequence a(pool,128,first),b(pool,128),c(pool,128,second);
            IDs one(31,13),two(33,27),page(64,38);
            std::vector<MetalPrompt> partial{{a,one},{c,two},{b,page}};
            auto selected=MetalSequence::greedy_batch(partial,2);
            auto next=b.step(71);
            a.reset(); b.reset(); c.reset();
            auto left=a.prefill(one),right=c.prefill(two);
            check(selected.size()==2 &&
                  selected[0]==std::max_element(left.begin(),left.end())-left.begin() &&
                  selected[1]==std::max_element(right.begin(),right.end())-right.begin(),
                  "partial outputs used wrong pinned heads");
            b.prefill(page,false);
            check(b.step(71)==next,"unfinished row lost its KV history");
            a.reset(); b.reset(); c.reset();
#ifdef SLIE_METAL_DECODE_PAGE
            IDs p{17},q{29},watch{3,11,13};
            Vec seen(2*watch.size());
            a.prefill(one,false);
            c.prefill(two,false);
            // Reverse adapter order and append an unrelated page with no logits.
            auto mixed=MetalSequence::greedy_batch(
                std::vector<MetalPrompt>{{c,q},{a,p},{b,page}},2,watch,seen);
            auto page_logits=b.step(57);
            a.reset(); b.reset(); c.reset();
            a.prefill(one,false);
            c.prefill(two,false);
            auto sa=a.step(p[0]),sc=c.step(q[0]);
            for (size_t k=0;k<watch.size();++k)
                check(seen[k]==sc[watch[k]] && seen[watch.size()+k]==sa[watch[k]],
                      "decode-page adapter scores differ");
            check(mixed.size()==2 && mixed[0]==std::max_element(sc.begin(),sc.end())-sc.begin()
                  && mixed[1]==std::max_element(sa.begin(),sa.end())-sa.begin(),
                  "decode-page adapter order changed");
            b.prefill(page,false);
            check(page_logits==b.step(57),"decode-page adapter affected base session");
            a.reset(); b.reset(); c.reset();
#endif
            IDs x{11,12,13},y{24},z(13,39);
            auto joined=MetalSequence::prefill_batch(std::vector<MetalPrompt>{{a,x},{b,y},{c,z}});
            a.reset(); b.reset(); c.reset();
            check(joined[0]==a.prefill(x) && joined[1]==b.prefill(y) && joined[2]==c.prefill(z),
                  "joined prompt adapter isolation");
        }
    }
    std::cout<<"Two output adapters and base matched all private logits with all four KV formats\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
