#include "sparse_probe.hpp"
#include "slie/adapter.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace slie {
using namespace std;

SparseProbe::SparseProbe(const MappedModel& file, const filesystem::path& path) {
    if (filesystem::file_size(path)>64*1024*1024) throw length_error("oversized sparse probe");
    ifstream in(path,ios::binary);
    read(file,in);
}

SparseProbe::SparseProbe(const MappedModel& file, span<const uint8_t> data) {
    istringstream in(string(reinterpret_cast<const char*>(data.data()),data.size()));
    read(file,in);
}

void SparseProbe::read(const MappedModel& file, istream& in) {
    string magic, parent;
    size_t count;
    if (!(in>>magic>>parent>>count) || (magic!="SLIE_SPARSE_V1" && magic!="SLIE_FACTORS_V1") || !count ||
        count>file.model().tensors.size() || parent!=hex_digest(sha256(file.bytes())))
        throw invalid_argument("invalid sparse probe or parent");
    const bool factored=magic=="SLIE_FACTORS_V1";
    size_t remaining=factored ? 131072 : 1<<20;
    for (size_t i=0;i<count;++i) {
        string name;
        size_t n;
        if (!(in>>name>>n) || n>remaining || matrices_.contains(name) || !name.starts_with("blk."))
            throw invalid_argument("invalid sparse matrix");
        const auto& t=file.tensor(name);
        auto end=name.find('.',4);
        const auto role=end==string::npos ? string() : name.substr(end+1);
        if (!t.fits_rank(2) || n>t.elements ||
            (role!="attn_q.weight" && role!="attn_k.weight" && role!="attn_v.weight" &&
             role!="attn_output.weight" && role!="ffn_up.weight" && role!="ffn_gate.weight" &&
             role!="ffn_down.weight"))
            throw invalid_argument("unsupported sparse projection");
        Matrix m{size_t(t.shape.at(0)),size_t(t.shape.at(1)),{},{}};
        if (factored) {
            if (!n || n>min(m.width,m.rows) || m.width>remaining || m.rows>remaining ||
                n>remaining/(m.width+m.rows) || in.get()!='\n')
                throw invalid_argument("invalid projection factor dimensions");
            m.factors.resize(n*(m.width+m.rows));
            remaining-=m.factors.size();
            for (auto& value:m.factors) {
                unsigned char b[4];
                if (!in.read(reinterpret_cast<char*>(b),4)) throw invalid_argument("short factor data");
                value=bit_cast<float>(uint32_t(b[0])|(uint32_t(b[1])<<8)|
                                      (uint32_t(b[2])<<16)|(uint32_t(b[3])<<24));
                if (!isfinite(value)) throw invalid_argument("nonfinite projection factor");
            }
            if (in.get()!='\n') throw invalid_argument("invalid projection factor boundary");
            matrices_.emplace(name,std::move(m));
            continue;
        }
        remaining-=n;
        for (size_t j=0;j<n;++j) {
            size_t index;
            uint32_t bits;
            if (!(in>>index>>bits) || index>=t.elements || (j && index<=m.entries.back().index))
                throw invalid_argument("invalid sparse index");
            float delta=bit_cast<float>(bits);
            if (!isfinite(delta) || delta==0) throw invalid_argument("invalid sparse value");
            m.entries.push_back({index,delta});
        }
        matrices_.emplace(name,std::move(m));
    }
    in>>ws;
    if (!in.eof() || in.bad()) throw invalid_argument("trailing sparse data");
}

void SparseProbe::add(string_view name,span<const float> input,span<float> output) const {
    auto it=matrices_.find(name);
    if (it==matrices_.end()) return;
    const auto& m=it->second;
    if (input.empty() || input.size()%m.width || output.size()!=input.size()/m.width*m.rows)
        throw invalid_argument("sparse projection shape mismatch");
    if (!m.factors.empty()) {
        const auto stride=m.width+m.rows, rank=m.factors.size()/stride;
        vector<double> hidden(rank);
        for (size_t b=0;b<input.size()/m.width;++b) {
            for (size_t r=0;r<rank;++r) {
                double sum=0;
                for (size_t j=0;j<m.width;++j)
                    sum+=double(input[b*m.width+j])*m.factors[r*stride+j];
                hidden[r]=sum;
            }
            for (size_t i=0;i<m.rows;++i) {
                double sum=0;
                for (size_t r=0;r<rank;++r)
                    sum+=hidden[r]*m.factors[r*stride+m.width+i];
                float& value=output[b*m.rows+i];
                value=float(double(value)+sum);
                if (!isfinite(value)) throw domain_error("nonfinite projection result");
            }
        }
        return;
    }
    if (m.entries.empty()) return;
    for (size_t b=0;b<input.size()/m.width;++b) {
        size_t j=0;
        while (j<m.entries.size()) {
            const size_t row=m.entries[j].index/m.width;
            double correction=0;
            do {
                const auto& e=m.entries[j++];
                correction+=double(e.delta)*input[b*m.width+e.index%m.width];
            } while (j<m.entries.size() && m.entries[j].index/m.width==row);
            float& value=output[b*m.rows+row];
            value=float(double(value)+correction);
            if (!isfinite(value)) throw domain_error("nonfinite sparse result");
        }
    }
}
}
