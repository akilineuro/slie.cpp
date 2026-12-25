#include "../src/snapshot.hpp"
#include <filesystem>
#include <iostream>

using slie::snapshot_detail::Snapshot;
namespace fs=std::filesystem;

int main() try {
    auto path=fs::temp_directory_path()/("slie-snapshot-"+std::to_string(getpid()));
    if (!fs::create_directory(path)) throw std::runtime_error("temporary directory unavailable");
    struct Cleanup { fs::path dir; ~Cleanup(){ fs::remove_all(dir); } } cleanup{path};
    auto file=path/"public";
    slie::Digest key{},other{};
    other[0]=1;
    std::vector<uint8_t> bytes(131073,17);
    {
        // All handles observe absence before the first atomic publication.
        Snapshot first(file.c_str()),same(file.c_str()),different(file.c_str()),
                 changed(file.c_str()),unsafe(file.c_str()),damaged(file.c_str());
        for (auto* writer:{&first,&same,&different,&changed,&unsafe,&damaged}) {
            writer->header(writer==&different ? other : key,bytes.size());
            bytes.back()=writer==&changed ? 18 : 17;
            writer->chunk(bytes);
        }
        first.finish();
        same.finish();
        auto reject=[](Snapshot& writer) {
            try { writer.finish(); }
            catch (const std::runtime_error&) { return; }
            throw std::runtime_error("accepted conflicting snapshot");
        };
        reject(different);
        reject(changed);
        fs::permissions(file,fs::perms::group_read,fs::perm_options::add);
        reject(unsafe);
        fs::permissions(file,fs::perms::group_read,fs::perm_options::remove);
        Snapshot reader(file.c_str());
        reader.header(key,bytes.size());
        std::vector<uint8_t> restored(bytes.size());
        reader.chunk(restored);
        reader.finish();
        if (restored!=bytes) throw std::runtime_error("winner changed");
        fs::resize_file(file,72);
        reject(damaged);
        if (fs::file_size(file)!=72) throw std::runtime_error("replaced damaged winner");
    }
    for (const auto& entry:fs::directory_iterator(path))
        if (entry.path()!=file) throw std::runtime_error("left temporary file");
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
