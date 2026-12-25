#pragma once
#include "projection_edit.hpp"
#include <bit>
#include <charconv>
#include <cmath>
#include <istream>
#include <set>
#include <stdexcept>

namespace slie {
// CLI only. The local model is never shared with a server, adapter or GPU.
struct ScorePreview {
    static void load(Qwen2& model, std::istream& in) {
        auto field=[&](char separator) {
            char buf[128];
            if (!in.getline(buf,sizeof buf,separator) || in.eof() || in.gcount()<2)
                throw std::invalid_argument("truncated projection preview");
            return std::string(buf,static_cast<std::size_t>(in.gcount()-1));
        };
        auto number=[&](char separator) {
            const auto token=field(separator);
            std::uint64_t value{};
            auto end=token.data()+token.size();
            auto [pos,err]=std::from_chars(token.data(),end,value);
            if (pos!=end || err!=std::errc{}) throw std::invalid_argument("invalid preview number");
            return value;
        };
        const auto count=number('\n');
        if (!count || count>model.config().layers*7ULL)
            throw std::invalid_argument("invalid projection count");
        std::set<std::string> seen;
        for (std::uint64_t j=0;j<count;++j) {
            const auto name=field(' ');
            const auto n=number('\n');
            const auto size=model.file().tensor(name).elements;
            if (!seen.insert(name).second || size>32000000 || n>size)
                throw std::invalid_argument("invalid preview projection");
            std::vector<float> delta(size), matrix;
            std::uint64_t next=0;
            for (std::uint64_t i=0;i<n;++i) {
                const auto index=number(' ');
                const auto bits=number('\n');
                if (index<next || index>=size || bits>UINT32_MAX)
                    throw std::invalid_argument("invalid preview coordinate");
                delta[index]=std::bit_cast<float>(static_cast<std::uint32_t>(bits));
                if (!std::isfinite(delta[index])) throw std::invalid_argument("nonfinite preview");
                next=index+1;
            }
            materialize_projection(model,name,delta,matrix);
            model.file_.preview_projection(name,std::move(matrix));
        }
    }
};
}
