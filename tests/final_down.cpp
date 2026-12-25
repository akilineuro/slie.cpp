#include "slie/final_down.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace slie;
using namespace std;

static void require(bool ok,const char* message) {
    if (!ok) throw runtime_error(message);
}
template<class F> static void rejects(F f) {
    try { f(); } catch (const invalid_argument&) { return; }
    throw runtime_error("invalid input accepted");
}

int main(int argc,char** argv) {
    bool compare=argc==3 && string(argv[2])=="--compare";
    bool check_cycle=argc==3 && string(argv[2])=="--check-cycle";
    bool cycle=check_cycle || (argc==3 && string(argv[2])=="--cycle");
    bool early=cycle || (argc==3 && string(argv[2])=="--early");
    bool broad=early || (argc==3 && string(argv[2])=="--broad");
    if (argc!=2 && !compare && !broad) return 2;
    Qwen2 model(argv[1]);
    const auto& cfg=model.config();
    Tokenizer tok(model.file());
    const string prompt="def mask_quail(incoming_mask, outgoing_mask):\n"
        "    \"\"\"Return an integer representing the non-overlapping parts of the two bit sets.\"\"\"\n"
        "    return incoming_mask";
    auto ids=tok.encode(prompt);
    auto full=tok.encode(prompt+" ^ outgoing_mask\n");
    require(full.size()>ids.size() && equal(ids.begin(),ids.end(),full.begin()),"token boundary");
    auto targets=span(full).subspan(ids.size());
    Sequence seq(model);
    vector<BatchItem> batch;
    for (size_t i=0;i+1<full.size();++i)
        batch.push_back({seq,full[i],i+1>=ids.size()});
    auto base=Sequence::batch(batch);
    seq.reset();
    auto rows=Sequence::capture_final_down(batch);
    require(rows.size()==targets.size(),"selected row count");
    LoRA zero(cfg.intermediate,cfg.hidden,4,4,42);
    seq.reset();
    require(Sequence::batch_final_down(batch,zero)==base,"initial adapter changed logits");
    auto score_batch=[&](const auto& scores) {
        double total=0;
        for (size_t i=0;i<targets.size();++i)
            total+=cross_entropy(scores[ids.size()-1+i],targets[i]).nll;
        return total/double(targets.size());
    };
    auto grad=zero.zero_grad();
    const double initial=final_down_loss(model,rows,targets,zero,&grad);
    require(abs(initial-score_batch(base))<1e-6,"capture loss mismatch");
    require(ranges::all_of(grad.a,[](float x){return x==0;}),"unexpected initial A gradient");
    auto candidate=zero.updated(grad,0.02,1);
    double loss=final_down_loss(model,rows,targets,candidate,&grad);
    cout<<"initial "<<initial<<" first step "<<loss<<" rows "<<rows.size()<<endl;
    for (bool a:{true,false}) {
        const auto& g=a ? grad.a : grad.b;
        double norm=0;
        for (float x:g) norm+=double(x)*x;
        norm=sqrt(norm);
        require(isfinite(norm) && norm>0,"empty gradient");
        constexpr double eps=0.01;
        auto perturb=[&](double step) {
            auto f=candidate.weights();
            auto& part=a ? f.a : f.b;
            for (size_t i=0;i<g.size();++i) part[i]+=float(step*g[i]/norm);
            LoRA shifted(cfg.intermediate,cfg.hidden,4,4,std::move(f));
            return final_down_loss(model,rows,targets,shifted);
        };
        double numerical=(perturb(eps)-perturb(-eps))/(2*eps);
        cout<<(a?"A":"B")<<" analytic "<<norm<<" numerical "<<numerical
            <<" relative error "<<abs(norm-numerical)/norm<<endl;
        require(abs(norm-numerical)<0.02*norm,"directional derivative mismatch");
    }
    for (int step=0;step<12 && loss>0.05;++step) {
        auto trial=candidate.updated(grad,0.2,1);
        double next=final_down_loss(model,rows,targets,trial);
        if (next>=loss) break;
        candidate=std::move(trial);
        loss=final_down_loss(model,rows,targets,candidate,&grad);
    }
    require(loss<initial,"training did not improve loss");
    seq.reset();
    auto adapted=Sequence::batch_final_down(batch,candidate);
    require(abs(loss-score_batch(adapted))<1e-6,"full forward loss mismatch");
    // Independently reconstruct the penalty from full-forward logits, using
    // three distinct positions to exercise the coupling between gradients.
    {
        const vector<uint32_t> choices={6306,609,760};
        auto triple=span(rows).first(3);
        auto cg=zero.zero_grad();
        double regularized=centered_triple_loss(model,triple,choices,candidate,&cg);
        double raw=final_down_loss(model,triple,choices,candidate);
        double mean=0,change[3]{};
        for (size_t k=0;k<3;++k) {
            for (size_t i=0;i<3;++i) {
                size_t pos=ids.size()-1+i;
                change[k]+=(double(adapted[pos][choices[k]])-base[pos][choices[k]])/3.;
            }
            mean+=change[k]/3.;
        }
        double penalty=0;
        for (double d:change) penalty+=0.5*(d-mean)*(d-mean);
        cout<<"triple penalty "<<regularized-raw<<" independent "<<penalty<<endl;
        require(penalty>1e-6 && abs(regularized-raw-penalty)<1e-4*(1+penalty),"incorrect penalty");
        require(centered_triple_loss(model,triple,choices,zero)==final_down_loss(model,triple,choices,zero),
                "zero adapter has nonzero penalty");
        auto check_gradient=[&](const char* label,auto evaluate_loss) {
            for (bool a:{true,false}) {
                const auto& g=a ? cg.a : cg.b;
                double norm=0;
                for (auto v:g) norm+=double(v)*v;
                norm=sqrt(norm);
                require(isfinite(norm) && norm>0,"empty triple gradient");
                auto evaluate=[&](double step) {
                    auto f=candidate.weights();
                    auto& part=a ? f.a : f.b;
                    for (size_t i=0;i<g.size();++i) part[i]+=float(step*g[i]/norm);
                    LoRA shifted(cfg.intermediate,cfg.hidden,4,4,std::move(f));
                    return evaluate_loss(model,triple,choices,shifted,nullptr);
                };
                double estimate=(evaluate(0.001)-evaluate(-0.001))/0.002;
                cout<<label<<(a?"A":"B")<<" relative error "<<abs(norm-estimate)/norm<<endl;
                require(abs(norm-estimate)<0.02*norm,"triple derivative mismatch");
            }
        };
        check_gradient("triple ",centered_triple_loss);
        // Two windows of lengths 2 and 1. Recompute the auxiliary terms
        // from ordinary full-sequence inference, independent of the trainer.
        const vector<size_t> starts={0,2};
        const auto offset=ids.size()-1;
        auto gap=[&](size_t row) {
            return double(adapted[offset+row][choices[0]])-adapted[offset+row][choices[2]];
        };
        const double average=(gap(0)+gap(2))*.5,contrast=(gap(0)-gap(2))*.5;
        const double pair_expected=raw+(2*log1p(exp(2-contrast))+.5*(sqrt(1+average*average)-1))/3;
        auto paired=[&](const Qwen2& m,auto batch,auto labels,const LoRA& l,LoRA::Factors* g) {
            return paired_window_loss(m,batch,labels,l,starts,g);
        };
        auto actual=paired(model,triple,choices,candidate,&cg);
        require(abs(actual-pair_expected)<1e-5,"paired term mismatch");
        check_gradient("paired ",paired);
        for (const vector<size_t>& bad:vector<vector<size_t>>{{},{0},{1,2},{0,0},{0,3},{0,2,1,2}})
            rejects([&]{paired_window_loss(model,triple,choices,candidate,bad);});
        rejects([&]{paired_window_loss(model,triple,vector<uint32_t>{1,2,1},candidate,starts);});
        rejects([&]{extend_final_down(model,nullptr,triple,choices,{},0,42,true,TripleFit::None,false,starts);});
        // 21 repeated pairs occupy 63 rows. A different 3-row pair must
        // remain intact, and must contribute only 3/66 to the aggregate.
        {
            vector<Sequence::FinalDownRow> many;
            vector<uint32_t> labels;
            vector<size_t> offsets;
            const vector<uint32_t> alt={760,609,6306};
            for (size_t i=0;i<22;++i) {
                offsets.push_back(many.size());
                offsets.push_back(many.size()+2);
                many.insert(many.end(),triple.begin(),triple.end());
                const auto& list=i==21 ? alt : choices;
                labels.insert(labels.end(),list.begin(),list.end());
            }
            auto first=candidate.zero_grad(),last=first,combined=first;
            auto left=paired(model,triple,choices,candidate,&first);
            auto right=paired(model,triple,alt,candidate,&last);
            auto loss=paired_window_loss(model,many,labels,candidate,offsets,&combined);
            require(abs(loss-(21*left+right)/22)<1e-4,"weighted paired loss");
            auto compare=[](const auto& a,const auto& b,const auto& result) {
                double err=0,norm=0;
                for (size_t i=0;i<a.size();++i) {
                    double expected=(21.*a[i]+b[i])/22.;
                    err+=pow(result[i]-expected,2);
                    norm+=expected*expected;
                }
                require(norm>0 && err<1e-8*norm,"weighted paired gradient");
            };
            compare(first.a,last.a,combined.a);
            compare(first.b,last.b,combined.b);
            auto saved=combined;
            rejects([&]{paired_window_loss(model,many,labels,candidate,starts,&combined);});
            rejects([&]{final_down_loss(model,many,labels,candidate,&combined);});
            many.resize(final_down_pair_limit+1,many.front());
            labels.resize(many.size(),1);
            rejects([&]{paired_window_loss(model,many,labels,candidate,offsets,&combined);});
            require(saved.a==combined.a && saved.b==combined.b,"published partial gradient");
        }
        auto assigned=assignment_triple_loss(model,triple,choices,candidate,&cg);
        vector<size_t> order{0,1,2};
        double total=0,identity=0;
        do {
            double p=1;
            for (size_t i=0;i<3;++i)
                p*=exp(-cross_entropy(adapted[ids.size()-1+i],choices[order[i]]).nll);
            if (is_sorted(order.begin(),order.end())) identity=p;
            total+=p;
        } while (next_permutation(order.begin(),order.end()));
        double reference=raw-4.*log(identity/total)/3.;
        cout<<"assignment loss "<<assigned<<" independent "<<reference<<endl;
        require(abs(assigned-reference)<1e-4,"assignment loss mismatch");
        check_gradient("assignment ",assignment_triple_loss);
        const auto margin=margin_triple_loss(model,triple,choices,candidate,&cg);
        double expected=raw;
        for (size_t i=0;i<3;++i) {
            const auto& row=adapted[ids.size()-1+i];
            auto nll=[&](size_t j){return cross_entropy(row,choices[j%3]).nll;};
            expected+=4./9.*log1p(exp(1.+nll(i)-min(nll(i+1),nll(i+2))));
        }
        cout<<"margin loss "<<margin<<" independent "<<expected<<endl;
        require(abs(margin-expected)<1e-4,"margin loss mismatch");
        check_gradient("margin ",margin_triple_loss);
        rejects([&]{margin_triple_loss(model,triple,vector<uint32_t>{1,2,1},zero);});
        rejects([&]{margin_triple_loss(model,triple.first(2),span(choices).first(2),zero);});
        rejects([&]{assignment_triple_loss(model,triple.first(2),span(choices).first(2),zero);});
        rejects([&]{assignment_triple_loss(model,triple,vector<uint32_t>{1,2,1},zero);});
        rejects([&]{extend_final_down(model,&candidate,triple,choices,{},0.1,42,false,TripleFit::Assignment);});
        rejects([&]{extend_final_down(model,nullptr,triple,choices,{},0.1,42,true,TripleFit::Plain);});
        rejects([&]{centered_triple_loss(model,triple.first(2),span(choices).first(2),zero);});
        rejects([&]{centered_triple_loss(model,triple,vector<uint32_t>{1,2,1},zero);});
        rejects([&]{extend_final_down(model,&candidate,triple,choices,{},0.1,42,true);});
    }
    auto prediction=[&](const auto& scores) {
        const auto& logits=scores[ids.size()-1];
        return tok.piece(uint32_t(max_element(logits.begin(),logits.end())-logits.begin()));
    };
    cout<<"final "<<loss<<" operator before ["<<prediction(base)<<"] after ["
        <<prediction(adapted)<<"] target ["<<tok.piece(targets[0])<<"]"<<endl;
    auto generate=[&](const string& text,const LoRA& adapter) {
        Sequence stream(model);
        auto input=tok.encode(text);
        vector<BatchItem> tokens;
        for (size_t i=0;i<input.size();++i)
            tokens.push_back({stream,input[i],i+1==input.size()});
        string answer;
        for (int i=0;i<16;++i) {
            auto scores=Sequence::batch_final_down(tokens,adapter);
            const auto& logits=scores.back();
            auto next=uint32_t(max_element(logits.begin(),logits.end())-logits.begin());
            if (tok.stop(next)) break;
            answer+=tok.piece(next);
            auto end=answer.find('\n');
            if (end!=string::npos) return answer.substr(0,end);
            tokens.clear();
            tokens.push_back({stream,next});
        }
        return string("<unfinished>");
    };
    string original=prompt.substr(0,prompt.rfind(" incoming_mask"));
    string renamed=original;
    renamed.replace(4,10,"combine_flags");
    string control=original;
    control.replace(control.find("the non-overlapping parts"),string("the non-overlapping parts").size(),"only the overlap");
    for (const auto& text:{original,renamed,control}) {
        auto before=generate(text,zero);
        auto after=generate(text,candidate);
        cout<<text<<" base ["<<before<<"] adapted ["<<after<<"]"<<endl;
    }
    // Protect the first operand and every decision on the overlap example.
    vector<Sequence::FinalDownRow> replay;
    for (const auto& text:{original,control}) {
        Sequence stream(model);
        auto prefix=tok.encode(text);
        auto tokens=tok.encode(text+" incoming_mask & outgoing_mask\n");
        require(equal(prefix.begin(),prefix.end(),tokens.begin()),"replay boundary");
        vector<BatchItem> items;
        size_t end=text==original ? ids.size()-1 : tokens.size()-1;
        for (size_t i=0;i<end;++i)
            items.push_back({stream,tokens[i],i+1>=prefix.size()});
        for (auto& row:Sequence::capture_final_down(items)) replay.push_back(std::move(row));
    }
    auto train_operator=[&](bool constrained,double stop_loss=0.05) {
        auto fit=extend_final_down(model,nullptr,span(rows).first(1),targets.first(1),
                                  span(replay).first(constrained ? replay.size() : 0),stop_loss);
        cout<<(constrained?"guarded":"plain")<<" operator loss "<<fit.initial_loss
            <<" to "<<fit.loss<<" steps "<<fit.steps<<" max delta "<<fit.max_replay_change<<endl;
        return std::move(fit.adapter);
    };
    {
        auto target=span(rows).first(1);
        auto label=targets.first(1);
        rejects([&]{extend_final_down(model,nullptr,target,label,target,0,42,false,
                                      TripleFit::None,false,{},true);});
        auto aligned=extend_final_down(model,nullptr,target,label,replay,0.05,42,false,
                                       TripleFit::None,false,{},true);
        require(aligned.initial_loss==final_down_loss(model,target,label,zero),"target init moved logits");
        require(aligned.loss<aligned.initial_loss && aligned.max_replay_change<1e-4,
                "target init failed to improve under replay");
        cout<<"target initialization "<<aligned.initial_loss<<" to "<<aligned.loss
            <<" replay "<<aligned.max_replay_change<<endl;
    }
    auto guarded=train_operator(true);
    auto correction=generate(original,guarded);
    auto retained=generate(control,guarded);
    cout<<"guarded ["<<correction<<"] control ["<<retained<<"] renamed ["<<generate(renamed,guarded)<<"]"<<endl;
    require(correction==" incoming_mask ^ outgoing_mask","correction failed");
    require(retained==" incoming_mask & outgoing_mask","control failed");
    if (compare || broad) {
        auto expand_replay=[&]() {
            // Guard the next-token decision after the first operand only.
            struct Example { string signature, description, operand; };
            for (const auto& ex:vector<Example>{
                {"retain_access(read, write)", "Keep flags shared by both permission masks.", "read"},
                {"common_bits(x, y)", "Return the bitwise AND of x and y.", "x"},
                {"agreement(early, late)", "Keep only positions that are one in both samples.", "early"},
                {"shared_tags(old_tags, new_tags)", "Find the intersection of two sets of flags.", "old_tags"},
                {"overlap_bits(p, q)", "Return the overlapping bits of p and q.", "p"},
                {"mutual(first, second)", "Select the bits enabled in both integers.", "first"}
            }) {
                string prefix="def "+ex.signature+":\n    \"\"\""+ex.description+"\"\"\"\n    return "+ex.operand;
                auto input=tok.encode(prefix);
                Sequence stream(model);
                vector<BatchItem> items;
                for (size_t i=0;i<input.size();++i)
                    items.push_back({stream,input[i],i+1==input.size()});
                auto extra=Sequence::capture_final_down(items);
                require(extra.size()==1,"additional replay row count");
                replay.push_back(std::move(extra.front()));
            }
            auto wider=train_operator(true,early ? log(2.0) : 0.05);
            cout<<"wide original ["<<generate(original,wider)<<"] control ["<<generate(control,wider)<<"]"<<endl;
            return wider;
        };
        auto other=broad ? expand_replay() : train_operator(false);
        vector<const LoRA*> variants{&zero,&other,&guarded};
        if (broad) swap(variants[1],variants[2]);
        optional<FinalDownFit> child;
        if (cycle) {
            const string second="def active_lines(rx, tx):\n"
                "    \"\"\"Include every line active in at least one direction.\"\"\"\n    return";
            const string expected=" incoming_mask ^ outgoing_mask";
            require(generate(original,other)==expected,"missing parent correction");
            require(generate(second,other)==" rx & tx","second failure not reproduced");
            // All original XOR answer positions, including the learned nonzero update.
            replay.insert(replay.end(),rows.begin(),rows.end());
            auto prefix=tok.encode(second);
            auto fixed=tok.encode(second+" rx | tx\n");
            auto operand=tok.encode(second+" rx");
            require(operand.size()>prefix.size() && fixed.size()>operand.size()
                    && equal(operand.begin(),operand.end(),fixed.begin())
                    && tok.piece(fixed[operand.size()])==" |","second operator boundary");
            Sequence stream(model);
            vector<BatchItem> input;
            for (size_t i=0;i<operand.size();++i)
                input.push_back({stream,operand[i],i+1>=prefix.size()});
            auto next=Sequence::capture_final_down(input);
            require(next.size()>=2,"second capture missing");
            replay.insert(replay.end(),next.begin(),next.end()-1);
            auto new_target=span(fixed).subspan(operand.size(),1);
            child=extend_final_down(model,&other,span(next).last(1),new_target,replay,log(2.0),43);
            require(child->adapter.rank()==8,"child rank mismatch");
            require(equal(other.weights().a.begin(),other.weights().a.end(),
                          child->adapter.weights().a.begin()),"changed inherited input factors");
            for (size_t i=0;i<other.output();++i)
                for (size_t j=0;j<other.rank();++j)
                    require(other.weights().b[i*other.rank()+j]==
                            child->adapter.weights().b[i*child->adapter.rank()+j],
                            "changed inherited output factors");
            stream.reset();
            auto parent_logits=Sequence::batch_final_down(input,other);
            require(abs(cross_entropy(parent_logits.back(),new_target.front()).nll-child->initial_loss)<1e-6,
                    "parent loss mismatch");
            stream.reset();
            auto logits=Sequence::batch_final_down(input,child->adapter);
            require(abs(cross_entropy(logits.back(),new_target.front()).nll-child->loss)<1e-6,
                    "second full-forward mismatch");
            require(generate(original,child->adapter)==expected,"forgot original correction");
            require(generate(control,child->adapter)==" incoming_mask & outgoing_mask","forgot control");
            require(generate(second,other)==" rx & tx","parent changed");
            auto answer=generate(second,child->adapter);
            cout<<"second loss "<<child->initial_loss<<" to "<<child->loss<<" steps "<<child->steps
                <<" replay "<<replay.size()<<" drift "<<child->max_replay_change
                <<" answer ["<<answer<<"]"<<endl;
            require(answer==" rx | tx","second free generation failed");
            variants={&zero,&other,&child->adapter};
        }
        for (string signature,description;!check_cycle && getline(cin,signature);) {
            require(bool(getline(cin,description)),"missing task description");
            string text=signature+"\n    \"\"\""+description+"\"\"\"\n    return";
            // Hex framing keeps generated whitespace and control bytes out of the protocol.
            cout<<"PRED";
            for (const auto* adapter:variants) {
                cout<<" ";
                for (unsigned char c:generate(text,*adapter))
                    cout<<"0123456789abcdef"[c>>4]<<"0123456789abcdef"[c&15];
            }
            cout<<endl;
        }
    }
    seq.reset();
    require(Sequence::batch(batch)==base,"original model changed");
    seq.reset();
    LoRA wrong(cfg.hidden,cfg.hidden,4,4,42);
    rejects([&]{ Sequence::batch_final_down(batch,wrong); });
    require(seq.size()==0,"invalid adapter advanced sequence");
    auto invalid_update=[&](const LoRA* parent,span<const Sequence::FinalDownRow> guards) {
        rejects([&]{ extend_final_down(model,parent,rows,targets,guards,0.1); });
    };
    invalid_update(&wrong,replay);
    LoRA scaled(cfg.intermediate,cfg.hidden,4,2,42);
    invalid_update(&scaled,replay);
    LoRA large(cfg.intermediate,cfg.hidden,32,32,42);
    invalid_update(&large,replay);
    vector<Sequence::FinalDownRow> excess(final_down_replay_limit+1,replay.front());
    invalid_update(nullptr,excess);
    auto corrupt=replay;
    corrupt.front().activation[0]=NAN;
    invalid_update(nullptr,corrupt);
    corrupt.front().activation.pop_back();
    invalid_update(nullptr,corrupt);
    rejects([&]{ extend_final_down(model,nullptr,rows,targets,replay,NAN); });
    auto saved=grad;
    rejects([&]{ final_down_loss(model,rows,targets.first(1),candidate,&grad); });
    auto bad=rows;
    bad.back().activation.pop_back();
    rejects([&]{ final_down_loss(model,bad,targets,candidate,&grad); });
    require(saved.a==grad.a && saved.b==grad.b,"failed call changed gradient");
    Sequence q8(model,0,Precision::Q8);
    vector<BatchItem> invalid{{q8,ids.front()}};
    rejects([&]{ Sequence::capture_final_down(invalid); });
    require(q8.size()==0,"invalid capture advanced sequence");
}
