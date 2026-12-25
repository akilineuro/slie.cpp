#include "public_prefix.hpp"
#include "pages.hpp"
#include "parallel.hpp"
#include "snapshot.hpp"
#include <cstdlib>
#include <sys/utsname.h>

namespace slie {
using namespace std;
namespace {
Digest identity(const Qwen2& model,span<const uint32_t> ids,Precision precision,KVFormat format) {
    utsname host{};
    if (uname(&host)!=0) throw runtime_error("cannot identify CPU snapshot platform");
    // Bump the ABI tag when the CPU page representation or prefill math changes.
    string key=string("slie-cpu-kv-v1/")+host.sysname+"/"+host.machine+"/"+host.release+
        "/"+__VERSION__+"/"+to_string(KVPool::page_tokens)+"/"+to_string(Sequence::prefill_block)+
        "/"+to_string(int(precision))+"/"+to_string(int(format))+"/"+to_string(cpu::thread_count())+
        "/"+to_string(getenv("SLIE_DISABLE_NEON")!=nullptr)+"/";
#ifdef SLIE_BLAS
    key+="blas/";
#endif
    key+=hex_digest(sha256(model.file().bytes()));
    key+=hex_digest(sha256({reinterpret_cast<const uint8_t*>(ids.data()),ids.size_bytes()}));
    return sha256({reinterpret_cast<const uint8_t*>(key.data()),key.size()});
}

void check(const Sequence& warm,span<const uint32_t> ids) {
    if (warm.size() || ids.empty() || ids.size()%KVPool::page_tokens || ids.size()>=warm.limit())
        throw invalid_argument("expected complete public pages in an empty CPU session");
}
}

bool PublicPrefix::snapshot(Sequence& warm,span<const uint32_t> ids,const char* path) {
    check(warm,ids);
    auto& pool=*warm.pool_.impl_;
#ifdef SLIE_OFFLINE_SPARSE
    if (warm.model_.probe()) throw invalid_argument("sparse probes cannot use persistent KV snapshots");
#endif
    auto key=identity(warm.model_,ids,warm.precision_,pool.layout.format);
    snapshot_detail::Snapshot file(path);
    file.header(key,ids.size()*pool.rows*pool.layout.row_bytes);
    if (!file.reading()) warm.prefill(ids,false);
    // Stream each page directly. No slack pages or unfilled token rows.
    for (size_t i=0;i<ids.size()/KVPool::page_tokens;++i) {
        if (file.reading()) warm.pages_.push_back(pool.allocate());
        auto& page=*warm.pages_.at(i);
        auto chunk=[&](auto& values) {
            if (!values.empty())
                file.chunk({reinterpret_cast<uint8_t*>(values.data()),span(values).size_bytes()});
        };
        chunk(page.fp);
        chunk(page.bf);
        chunk(page.quant);
        chunk(page.packed);
        chunk(page.scales);
    }
    file.finish();
    if (file.reading()) {
        pool.prefix(warm.scope_,ids,warm.pages_,true);
        warm.position_=uint32_t(ids.size());
    }
    return file.reading();
}

uint32_t PublicPrefix::shared(const Sequence& a,const Sequence& b) {
    return a.pages_==b.pages_ ? a.size() : 0;
}

void PublicPrefix::replicate(Sequence& warm,span<const uint32_t> ids,const Sequence& source) {
    check(warm,ids);
    auto& pool=*warm.pool_.impl_;
    if (&warm.model_!=&source.model_ || warm.precision_!=source.precision_ ||
        source.pool_.impl_->layout.format!=pool.layout.format || source.size()!=ids.size())
        throw logic_error("incompatible public prefix replica");
    // Borrow only immutable complete pages. The destination owns a new
    // index and accounting, with no dependency on the source engine lifetime.
    if (pool.resident() || source.pages_.size()>=pool.capacity ||
        source.pages_.size()!=ids.size()/KVPool::page_tokens)
        throw logic_error("invalid CPU replica page budget");
    warm.pages_=source.pages_;
    pool.borrowed=warm.pages_.size();
    pool.prefix(warm.scope_,ids,warm.pages_,true);
    warm.position_=uint32_t(ids.size());
}
}
