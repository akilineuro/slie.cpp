#include "slie/metal.hpp"
#include "../src/snapshot.hpp"
#include <algorithm>
#include <fstream>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace slie;
namespace fs=std::filesystem;
using IDs=std::vector<uint32_t>;
using Bytes=std::vector<uint8_t>;

static void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F> static void reject(F fn) {
    try { fn(); }
    catch (const std::runtime_error&) { return; }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid snapshot accepted");
}
static Bytes read_all(const fs::path& path) {
    std::ifstream in(path,std::ios::binary);
    in.exceptions(std::ios::failbit|std::ios::badbit);
    Bytes data(fs::file_size(path));
    in.read(reinterpret_cast<char*>(data.data()),data.size());
    return data;
}
static void replace_for_test(const fs::path& path,const Bytes& data) {
    std::ofstream out(path,std::ios::binary|std::ios::trunc);
    out.exceptions(std::ios::failbit|std::ios::badbit);
    out.write(reinterpret_cast<const char*>(data.data()),data.size());
}

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model,MetalModel::AttentionMode::Grouped);
    auto pattern=(fs::temp_directory_path()/"slie-kv-XXXXXX").string();
    check(mkdtemp(pattern.data()),"temp directory");
    struct Temp {
        fs::path root;
        ~Temp(){std::error_code ec; fs::remove_all(root,ec);}
    } tmp{pattern};
    auto path=tmp.root/"public.kv";
    // Concurrent creation cannot replace the winner or leave temporary names.
    {
        snapshot_detail::Snapshot first(path.c_str()),second(path.c_str()),same(path.c_str());
        first.header({},0); second.header(Digest{1},0); same.header({},0);
        first.finish();
        auto before=read_all(path);
        same.finish();
        reject([&]{second.finish();});
        check(read_all(path)==before,"overwrote concurrent result");
    }
    fs::remove(path);
    IDs prefix;
    for (unsigned i=0;i<576;++i) prefix.push_back(13+i);
    auto text=prefix;
    text.insert(text.end(),70,333);
    auto other=prefix;
    ++other.back();
    bool restored=false;
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4,KVFormat::FP8E4M3FN}) {
        MetalSequence reference(gpu,704,format);
        auto logits=reference.prefill(text);
        auto next=reference.step(32);
        Bytes original;
        for (unsigned slots:{704,1024}) {
            MetalKVPool pool(gpu,slots,UINT64_MAX,prefix,format,path,restored);
            check(restored==(slots==1024),"wrong restore status");
            auto initial=pool.stats();
            check(initial.used_tokens==576 && initial.hits==0,"initial public accounting");
            check(fs::file_size(path)==72+576*initial.bytes_per_token,"unexpected file length");
            if (!restored) {
                if (format==KVFormat::FP32) {
                    MetalModel flash(model,MetalModel::AttentionMode::Flash);
                    bool loaded=false;
                    reject([&]{MetalKVPool other_mode(flash,slots,UINT64_MAX,prefix,format,path,loaded);});
                    const auto* value=std::getenv("SLIE_METAL_COMPUTE");
                    const std::string saved=value ? value : "";
                    check(!setenv("SLIE_METAL_COMPUTE",saved=="fp16" ? "fp32" : "fp16",1),"set precision");
                    MetalModel mixed(model,MetalModel::AttentionMode::Grouped);
                    if (saved.empty()) unsetenv("SLIE_METAL_COMPUTE");
                    else setenv("SLIE_METAL_COMPUTE",saved.c_str(),1);
                    reject([&]{MetalKVPool other_precision(mixed,slots,UINT64_MAX,prefix,format,path,loaded);});
                }
                original=read_all(path);
                auto hash=sha256(std::span(original).first(original.size()-32));
                check(std::equal(hash.begin(),hash.end(),original.end()-32),"checksum");
            }
            MetalSequence test(pool,704);
            check(test.prefill(text)==logits && test.step(32)==next,"changed logits");
            check(pool.stats().hits==576 && pool.stats().used_tokens==704,"private accounting");
            test.reset();
            test.prefill(IDs(65,44),false);
            check(pool.stats().hits==576,"private prefix reused");
            test.reset();
            check(pool.stats().used_tokens==576 && read_all(path)==original,"snapshot changed after serving");
        }
        auto open=[&]{MetalKVPool pool(gpu,704,UINT64_MAX,prefix,format,path,restored);};
        reject([&]{MetalKVPool pool(gpu,704,UINT64_MAX,other,format,path,restored);});
        reject([&]{MetalKVPool pool(gpu,704,UINT64_MAX,prefix,
            format==KVFormat::FP32 ? KVFormat::BF16 : KVFormat::FP32,path,restored);});
        if (format==KVFormat::FP32) {
            for (size_t offset:{size_t(0),size_t(9),size_t(40),original.size()/2,original.size()-1}) {
                auto bad=original;
                bad[offset]^=1;
                replace_for_test(path,bad);
                reject(open);
                check(read_all(path)==bad,"modified invalid cache");
            }
            auto bad=original;
            bad.push_back(0);
            replace_for_test(path,bad);
            reject(open);
            fs::resize_file(path,original.size()-1);
            reject(open);
            replace_for_test(path,original);
            fs::permissions(path,fs::perms::group_read,fs::perm_options::add);
            reject(open);
            fs::permissions(path,fs::perms::group_read,fs::perm_options::remove);
            auto link=tmp.root/"link";
            fs::create_symlink(path,link);
            reject([&]{MetalKVPool pool(gpu,704,UINT64_MAX,prefix,format,link,restored);});
            fs::remove(link);
            open();
        }
        fs::remove(path);
        std::cout<<"Snapshot parity and rejection passed KV "<<int(format)<<std::endl;
    }
    check(fs::is_empty(tmp.root),"left temporary files");
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
