#include "slie/tokenizer.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace slie;
using namespace std;

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    MappedModel model(argv[1]);
    Tokenizer plain(model);
    vector<string> prefixes{
        "a",string(129,' '),"word word word word word word word word",
        "42\n  5789\r\n \t", "12\n中文🧩  43\n# done",
        "we'll stay here until you're done", "abc 12 <|im_st",
        "number42 <tool_call> some extra padded tokens go here",
        "a 000 "+string(40,' ')+string("foo\0bar",7), "99\n"+string(256,'z')};
    vector<string> tails{"","42","\n"," \n\r\n  b","ed","\t1","'re","art|>","<|im_end|>",
                         " <tool_call>",string("\0x",2),"🐉\nαβ","!!","   a"};
    mt19937 gen(241);
    for (int i=0;i<50;++i) {
        string text;
        for (int j=0;j<80;++j) text+=char(9+gen()%118);
        tails.push_back(text);
    }
    size_t checks=0;
    for (const auto& prefix:prefixes) {
        Tokenizer cached(model,prefix);
        for (bool special:{false,true}) for (const auto& tail:tails) {
            for (const auto& input:{prefix+tail,prefix.substr(1)+tail,tail}) {
                if (cached.encode(input,special)!=plain.encode(input,special))
                    throw runtime_error("cached prefix changed tokenization");
                ++checks;
            }
        }
        try { cached.encode(prefix+"\xff"); return 1; } catch (const invalid_argument&) {}
    }
    const string chat="<|im_start|>system\n中文\n<|im_end|>\n";
    for (const auto& prefix:vector<string>{chat,chat+"<|im_st",chat+"<tool_call>",
                                          chat+"abc",chat+"<", "no marker", "<|im_st"}) {
        Tokenizer cached_chat(model,prefix,true);
        if (prefix.starts_with(chat) && !cached_chat.cached_prefix_bytes()) return 1;
        for (bool special:{false,true}) for (const auto& tail:tails) {
            for (const auto& input:{prefix+tail,prefix.substr(1)+tail,tail}) {
                auto [shared,suffix]=cached_chat.encode_split(input,special);
                if (!shared.empty() && (!special || !input.starts_with(prefix))) return 1;
                suffix.insert(suffix.begin(),shared.begin(),shared.end());
                if (suffix!=plain.encode(input,special)) throw runtime_error("chat split mismatch");
                ++checks;
            }
        }
        try { cached_chat.encode(prefix+"\xff",true); return 1; } catch (const invalid_argument&) {}
    }
    string text;
    for (int i=0;i<2600;++i) text+="item_"+to_string(1000+i)+" = 123\n";
    Tokenizer cached(model,text);
    if (cached.cached_prefix_bytes()<text.size()-128 || plain.cached_prefix_bytes()) return 1;
    vector<string> batch;
    for (int i=0;i<24;++i) batch.push_back(text+"assert item_"+to_string(i)+" == ");
    auto run=[&](const Tokenizer& t) {
        auto start=chrono::steady_clock::now();
        vector<vector<uint32_t>> outputs;
        for (const auto& input:batch) outputs.push_back(t.encode(input));
        double ms=chrono::duration<double,milli>(chrono::steady_clock::now()-start).count();
        return pair{ms,std::move(outputs)};
    };
    for (int i=0;i<4;++i) {
        auto a=run(i%2 ? cached : plain);
        auto b=run(i%2 ? plain : cached);
        if (a.second!=b.second) return 1;
        cout<<"24 x "<<a.second[0].size()<<" tokens, full ms "<<(i%2 ? b.first : a.first)
            <<" cached ms "<<(i%2 ? a.first : b.first)<<'\n';
    }
    cout<<checks<<" boundary checks passed, cached "<<cached.cached_prefix_bytes()<<" bytes\n";
}
