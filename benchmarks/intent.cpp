// Local synthetic mask experiment. The input never includes task labels.
#include "slie/metal.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace slie;
using Clock=chrono::steady_clock;

namespace {
constexpr array<string_view,3> blocks{
    "# Keep bits present in both masks.\nresult = x & y\n",
    "# Keep bits present in either mask, including both.\nresult = x | y\n",
    "# Keep bits present in one mask but not both.\nresult = x ^ y\n"
};
constexpr array<string_view,3> names{"AND","OR","exclusive OR"};
constexpr string_view ops="&|^";
constexpr array<string_view,5> modes{"direct","base","fit","stable_base","stable_fit"};

struct Request { string name,a,b,description; };
struct Answer {
    string decisions,raw;
    vector<uint32_t> generated;
    size_t positions=0;
    double first=0,elapsed=0;
};

double millis(Clock::time_point start) {
    return chrono::duration<double,milli>(Clock::now()-start).count();
}

struct Trial {
    const Tokenizer& tok;
    MetalSequence base,adapted,writer;
    array<uint32_t,3> choices{};
    Trial(const Tokenizer& tokenizer,const MetalModel& gpu,MetalAdapter::Ptr adapter)
        : tok(tokenizer),base(gpu,256),adapted(gpu,256,KVFormat::FP32,adapter),writer(gpu,256) {
        for (size_t i=0;i<ops.size();++i) {
            string piece=string(" ")+ops[i];
            auto ids=tok.encode(piece);
            if (ids.size()!=1 || tok.piece(ids[0])!=piece) throw invalid_argument("operator tokenization");
            choices[i]=ids[0];
        }
    }

    Answer run(const Request& request,size_t mode) {
        auto start=Clock::now();
        Answer answer;
        auto& seq=mode==2 || mode==4 ? adapted : base;
        auto description=request.description;
        if (mode) {
            array<int,3> order{0,1,2};
            do {
                string query="# Select a bitwise operator for two integer masks.\n";
                for (int i:order) query+=blocks[i];
                query+="# "+request.description+"\nresult = x";
                const auto ids=tok.encode(query);
                seq.reset();
                auto logits=seq.prefill(ids);
                answer.positions+=ids.size();
                auto best=max_element(choices.begin(),choices.end(),[&](auto a,auto b){
                    return logits.at(a)<logits.at(b);
                });
                if (count_if(choices.begin(),choices.end(),[&](auto k){return logits[k]==logits[*best];})!=1)
                    throw runtime_error("ambiguous selector");
                answer.decisions+=ops[best-choices.begin()];
                // No later choice can restore unanimity.
                if (answer.decisions.front()!=answer.decisions.back()) break;
            } while (mode>=3 && next_permutation(order.begin(),order.end()));
            if (mode<3 || answer.decisions.front()==answer.decisions.back())
                description="Return the bitwise "+string(names[ops.find(answer.decisions.front())])+
                            " of these two integers.";
        }
        auto text="def "+request.name+"("+request.a+", "+request.b+"):\n    \"\"\""+description+"\"\"\"\n    return";
        writer.reset();
        auto prompt=tok.encode(text);
        auto scores=writer.prefill(prompt);
        answer.positions+=prompt.size();
        for (int i=0;i<16;++i) {
            auto id=uint32_t(max_element(scores.begin(),scores.end())-scores.begin());
            answer.generated.push_back(id);
            if (!tok.stop(id)) answer.raw+=tok.piece(id);
            if (!i) answer.first=millis(start);
            if (i==15 || tok.stop(id) || answer.raw.find('\n')!=string::npos) break;
            scores=writer.step(id);
            ++answer.positions;
        }
        answer.elapsed=millis(start);
        return answer;
    }
};
}

int main(int argc,char** argv) try {
    if (argc!=3) throw invalid_argument("usage: slie-intent-bench MODEL SELECTOR < TASKS");
    vector<Request> tasks;
    for (string line;getline(cin,line);) {
        if (line.size()>1024 || tasks.size()>=256) throw length_error("oversized benchmark");
        Request r;
        istringstream in(line);
        if (!getline(in,r.name,'\t') || !getline(in,r.a,'\t') || !getline(in,r.b,'\t') ||
            !getline(in,r.description) || r.description.find('\t')!=string::npos ||
            r.name.empty() || r.a.empty() || r.b.empty() || r.a==r.b || r.description.empty())
            throw invalid_argument("expected name, two arguments and description");
        tasks.push_back(std::move(r));
    }
    if (!cin.eof() || tasks.empty()) throw invalid_argument("incomplete benchmark");
    Qwen2 model(argv[1]);
    Tokenizer tok(model.file());
    MetalModel gpu(model);
    auto edit=FinalDownAdapter::load(model,argv[2]);
    Trial trial(tok,gpu,make_shared<MetalAdapter>(gpu,*edit));
    for (size_t mode=0;mode<modes.size();++mode)
        trial.run({"warmup","p","q","Select bits set in both integer inputs."},mode);
    cout<<hex_digest(edit->id())<<'\n'<<setprecision(12);
    for (size_t pass=0;pass<2;++pass) {
        for (size_t i=0;i<tasks.size();++i) {
            size_t index=pass ? tasks.size()-1-i : i;
            for (size_t j=0;j<modes.size();++j) {
                size_t mode=(index+(pass ? modes.size()-1-j : j))%modes.size();
                auto a=trial.run(tasks[index],mode);
                cout<<pass<<'\t'<<index<<'\t'<<modes[mode]<<'\t'<<a.decisions<<'\t'<<a.positions
                    <<'\t'<<a.first<<'\t'<<a.elapsed<<'\t';
                for (auto id:a.generated) cout<<id<<' ';
                cout<<'\t'<<hex<<setfill('0');
                for (unsigned char c:a.raw) cout<<setw(2)<<unsigned(c);
                cout<<dec<<'\n';
            }
            cout.flush();
        }
    }
    if (!cout) throw runtime_error("benchmark write failed");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
