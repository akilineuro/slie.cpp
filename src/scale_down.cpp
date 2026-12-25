// Offline attenuation of a base-relative or appended final feed-forward update.
#include "down_variant.hpp"
#include <charconv>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <vector>
#include <stdexcept>
#include <string_view>

using namespace slie;

static unsigned strength(std::string_view text) {
    unsigned amount=0;
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),amount);
    if (error!=std::errc{} || end!=text.data()+text.size() || !amount || amount>=1000)
        throw std::invalid_argument("expected an integer strength from 1 to 999 per mille");
    return amount;
}

int main(int argc,char** argv) try {
    const bool grid=argc>=5 && std::string_view(argv[4])=="--grid";
    const int required=grid ? 6 : 5;
    const bool appended=argc==required+2 && std::string_view(argv[required])=="--parent";
    if (argc!=required && !appended)
        throw std::invalid_argument("usage: slie-scale-down MODEL SOURCE OUTPUT (PER_MILLE | --grid N,N,...) [--parent FILE]");
    std::vector<unsigned> amounts;
    std::string_view list(argv[required-1]);
    for (;;) {
        const auto sep=grid ? list.find(',') : std::string_view::npos;
        const auto amount=strength(list.substr(0,sep));
        if (!amounts.empty() && amounts.back()>=amount)
            throw std::invalid_argument("grid strengths must be strictly increasing");
        amounts.push_back(amount);
        if (sep==std::string_view::npos) break;
        list.remove_prefix(sep+1);
    }
    Qwen2 model(argv[1]);
    const auto source=FinalDownAdapter::load(model,argv[2]);
    const auto& original=source->down();
    const auto& initial=original.weights();
    std::size_t inherited=0;
    if (appended) {
        const auto parent=FinalDownAdapter::load(model,argv[required+1]);
        const auto& p=parent->down();
        inherited=p.rank();
        if (source->parent()!=parent->id() || inherited>=original.rank())
            throw std::invalid_argument("expected a direct rank-extending child");
        // A is rank-major. Each output row of B has its own inherited prefix.
        if (std::memcmp(p.weights().a.data(),initial.a.data(),p.weights().a.size()*sizeof(float)))
            throw std::invalid_argument("inherited A changed");
        for (std::size_t i=0;i<p.output();++i)
            if (std::memcmp(p.weights().b.data()+i*inherited,
                            initial.b.data()+i*original.rank(),inherited*sizeof(float)))
                throw std::invalid_argument("inherited B changed");
    } else if (source->parent()!=Digest{}) {
        throw std::invalid_argument("cumulative scaling requires --parent FILE");
    }
    const std::filesystem::path output(argv[3]);
    if (grid && !std::filesystem::create_directory(output))
        throw std::invalid_argument("grid output directory already exists");
    std::ostringstream report;
    for (unsigned amount : amounts) {
        const auto path=grid ? output/(std::to_string(amount)+".slie") : output;
        auto factors=initial;
        // Unit-scale wire format. Round only the newly appended B columns.
        for (std::size_t i=0;i<original.output();++i)
            for (std::size_t j=inherited;j<original.rank();++j) {
                auto& value=factors.b[i*original.rank()+j];
                value=static_cast<float>(static_cast<double>(value)*amount/1000.0);
            }
        LoRA scaled(original.input(),original.output(),original.rank(),original.alpha(),std::move(factors));
        const auto prefix=inherited ? "scale-down-delta-v1/"+hex_digest(source->parent())+"/" : "scale-down-v1/";
        const auto description=prefix+hex_digest(source->id())+"/"+std::to_string(amount)+"\n";
        auto recipe=sha256({reinterpret_cast<const std::uint8_t*>(description.data()),description.size()});
        const auto id=grid ? offline::write_variant(*source,path,scaled,recipe)
                           : FinalDownAdapter::save(model,path,scaled,recipe,source->parent());
        // Every grid artifact is byte-checked on disk. Load the final one
        // through the standard loader to revalidate the checkpoint as well.
        if (!grid || amount==amounts.back()) {
            const auto saved=FinalDownAdapter::load(model,path);
            if (saved->id()!=id || saved->recipe()!=recipe || saved->parent()!=source->parent() ||
                saved->down().weights().a!=original.weights().a || saved->down().weights().b!=scaled.weights().b)
                throw std::runtime_error("scaled adapter did not round trip");
        }
        if (inherited) report<<"parent_id\t"<<hex_digest(source->parent())<<'\n';
        report<<"source_id\t"<<hex_digest(source->id())<<"\nstrength\t"<<amount
                 <<"\nadapter_id\t"<<hex_digest(id)<<"\nrecipe_id\t"<<hex_digest(recipe)<<'\n';
    }
    std::cout<<report.str();
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
