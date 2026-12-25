#include "../src/sparse_probe.hpp"
#include "../src/public_prefix.hpp"
#include <chrono>
#include <cstring>
#include "slie/adapter.hpp"
#include "slie/cpu.hpp"
#include "slie/sequence.hpp"
#include <array>
#include <bit>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace std;
using namespace slie;
void require(bool ok) { if (!ok) throw runtime_error("sparse probe check failed"); }
template<class Run>
void rejected(Run run) {
    try { run(); } catch (const invalid_argument&) { return; }
    throw runtime_error("invalid sparse data accepted");
}
struct Scratch {
    filesystem::path root;
    ~Scratch() { error_code ec; filesystem::remove_all(root,ec); }
};
}

int main(int argc,char** argv) try {
    require(argc==2);
    Qwen2 original(argv[1]);
    const auto& file=original.file();
    auto hash=hex_digest(sha256(file.bytes()));
    auto root=filesystem::temp_directory_path()/("slie-probe-"+to_string(chrono::steady_clock::now().time_since_epoch().count()));
    require(filesystem::create_directory(root));
    Scratch cleanup{root};
    filesystem::create_symlink(filesystem::absolute(argv[1]),root/"model.gguf");
    const auto path=root/"test.sliesparse";
    auto write=[&](const string& body) {
        ofstream out(path);
        out<<"SLIE_SPARSE_V1 "<<hash<<" "<<body;
        out.close();
        require(bool(out));
    };
    vector<string> names;
    for (const auto* role:{"attn_q","attn_k","attn_v","attn_output","ffn_up","ffn_gate","ffn_down"})
        names.push_back(string("blk.0.")+role+".weight");
    const array<uint32_t,4> tokens={10,20,32,42};
    Sequence reference(original,64,Precision::Q8);
    const auto expected=reference.prefill(tokens);
    string zero=to_string(names.size())+"\n";
    for (auto& key:names) zero+=key+" 0\n";
    write(zero);
    Qwen2 unmodified(path);
    Sequence unchanged(unmodified,64,Precision::Q8);
    array<uint32_t,KVPool::page_tokens> page{};
    const auto snapshot=root/"probe.kv";
    rejected([&]{PublicPrefix::snapshot(unchanged,page,snapshot.c_str());});
    require(!filesystem::exists(snapshot));
    const auto output=unchanged.prefill(tokens);
    require(output.size()==expected.size() && memcmp(output.data(),expected.data(),output.size()*sizeof(float))==0);
    reference.reset();
    unchanged.reset();
    array<BatchItem,2> mixed={BatchItem{reference,1},BatchItem{unchanged,2}};
    rejected([&] { Sequence::batch(mixed); });
    require(reference.size()==0 && unchanged.size()==0);
    for (auto& key:names) {
        const auto& tensor=file.tensor(key);
        const size_t width=tensor.shape[0], rows=tensor.shape[1];
        const array<size_t,4> positions={0,width-1,width+1,rows*width-1};
        const array<float,4> values={0.125f,-0.5f,0.25f,0.0625f};
        string text="1 "+key+" 4\n";
        vector<float> dense(rows*width);
        for (size_t j=0;j<positions.size();++j) {
            dense[positions[j]]=values[j];
            text+=to_string(positions[j])+" "+to_string(bit_cast<uint32_t>(values[j]))+"\n";
        }
        write(text);
        Qwen2 candidate(path);
        Sequence seq(candidate,64,Precision::Q8);
        require(seq.prefill(tokens)!=expected);
        vector<float> input(3*width);
        for (size_t i=0;i<input.size();++i) input[i]=float(int(i%53)-17)/19;
        auto base=cpu::q8_matmul(file,key,input);
        auto got=base;
        candidate.probe()->add(key,input,got);
        for (size_t b=0;b<3;++b) for (size_t i=0;i<rows;++i) {
            double correction=0;
            for (size_t j=0;j<width;++j) correction+=double(input[b*width+j])*dense[i*width+j];
            require(got[b*rows+i]==float(double(base[b*rows+i])+correction));
        }
        require(got!=base);
        rejected([&]{candidate.probe()->add(key,input,span(got).first(1));});
        // Two independent outer products, with factors exactly representable in FP32.
        string body="SLIE_FACTORS_V1 "+hash+" 1\n"+key+" 2\n";
        auto append=[&](float x){
            auto bits=bit_cast<uint32_t>(x);
            for (int n=0;n<4;++n) body.push_back(char(bits>>(n*8)));
        };
        for (size_t r=0;r<2;++r) {
            for (size_t j=0;j<width;++j) append(j==r ? 1.f : 0.f);
            for (size_t j=0;j<rows;++j) append(j==r ? 0.25f : -0.125f);
        }
        auto load=[&](const string& bytes) {
            return SparseProbe(file,span(reinterpret_cast<const uint8_t*>(bytes.data()),bytes.size()));
        };
        rejected([&]{load(body);});
        body+="\n";
        auto factors=load(body);
        got=base;
        factors.add(key,input,got);
        for (size_t b=0;b<3;++b) for (size_t row=0;row<rows;++row) {
            const double correction=double(input[b*width])*(row==0 ? .25 : -.125)
                +double(input[b*width+1])*(row==1 ? .25 : -.125);
            require(got[b*rows+row]==float(double(base[b*rows+row])+correction));
        }
        rejected([&]{load(body+"x");});
        rejected([&]{load("SLIE_FACTORS_V1 "+hash+" 1\n"+key+" 0\n");});
        rejected([&]{load("SLIE_FACTORS_V1 "+hash+" 1\n"+key+" 131072\n");});
        body.resize(body.size()-5);
        append(numeric_limits<float>::infinity());
        rejected([&]{load(body+"\n");});
        cout<<key<<" dense reference matched and reached logits\n";
    }
    const string prefix="1 "+names.front()+" ";
    for (auto& body:vector<string>{
        prefix+"1 0 0", prefix+"1 0 2139095040",prefix+"1 999999999 1",prefix+"1 0",
        prefix+"2 0 1 0 1",prefix+"2 2 1 1 1",prefix+"0 extra",
        "1 token_embd.weight 0", "2 "+names.front()+" 0 "+names.front()+" 0"}) {
        write(body);
        rejected([&]{Qwen2 bad(path);});
    }
    hash=string(64,'0');
    write(zero);
    rejected([&]{Qwen2 bad(path);});
    cout<<"zero delta, mixed versions, invalid probes and wrong parent checked\n";
} catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
