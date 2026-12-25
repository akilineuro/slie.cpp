#pragma once
#include "slie/adapter.hpp"
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#else
#include <openssl/evp.h>
#endif
#include <memory>
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace slie::snapshot_detail {

// Local, trusted files only. The checksum detects corruption, not authorship.
class Snapshot {
    int fd_=-1;
    std::string target_,temporary_;
    Digest identity_{};
    uint64_t payload_=0;
#ifdef __APPLE__
    CC_SHA256_CTX hash_{};
#else
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> hash_{EVP_MD_CTX_new(),EVP_MD_CTX_free};
#endif

    void transfer(std::span<uint8_t> bytes) {
        while (!bytes.empty()) {
            auto n=reading() ? ::read(fd_,bytes.data(),bytes.size())
                             : ::write(fd_,bytes.data(),bytes.size());
            if (n<0 && errno==EINTR) continue;
            if (n<=0) throw std::runtime_error("incomplete public KV snapshot");
            bytes=bytes.subspan(size_t(n));
        }
    }
public:
    Snapshot(const Snapshot&)=delete;
    Snapshot& operator=(const Snapshot&)=delete;
    explicit Snapshot(const char* path) : target_(path) {
        if (target_.empty()) throw std::invalid_argument("empty snapshot path");
#ifdef __APPLE__
        const bool ready=CC_SHA256_Init(&hash_)!=0;
#else
        const bool ready=hash_ && EVP_DigestInit_ex(hash_.get(),EVP_sha256(),nullptr)==1;
#endif
        if (!ready) throw std::runtime_error("snapshot hash initialization failed");
        fd_=::open(path,O_RDONLY|O_NOFOLLOW|O_CLOEXEC|O_NONBLOCK);
        if (fd_>=0) return;
        if (errno!=ENOENT) throw std::runtime_error("cannot open public KV snapshot");
        temporary_=target_+".tmp.XXXXXX";
        fd_=::mkstemp(temporary_.data());
        if (fd_<0) throw std::runtime_error("cannot create public KV snapshot");
        ::fcntl(fd_,F_SETFD,FD_CLOEXEC);
    }
    ~Snapshot() {
        if (fd_>=0) ::close(fd_);
        if (!temporary_.empty()) ::unlink(temporary_.c_str());
    }
    bool reading() const { return temporary_.empty(); }
    void header(Digest identity,uint64_t payload) {
        std::array<uint8_t,8> magic{'S','L','I','E','K','V','0','1'};
        if (reading()) {
            struct stat st{};
            if (::fstat(fd_,&st) || !S_ISREG(st.st_mode) || st.st_uid!=::geteuid() ||
                (st.st_mode&077) || st.st_size<0 ||
                uint64_t(st.st_size)!=payload+magic.size()+2*identity.size())
                throw std::runtime_error("invalid public KV snapshot size, type or permissions");
        }
        identity_=identity;
        payload_=payload;
        auto version=magic;
        auto key=identity;
        chunk(version);
        chunk(key);
        if (version!=magic || key!=identity)
            throw std::runtime_error("public KV snapshot identity mismatch");
    }
    void chunk(std::span<uint8_t> bytes) {
        transfer(bytes);
#ifdef __APPLE__
        if (bytes.size()>UINT32_MAX || !CC_SHA256_Update(&hash_,bytes.data(),CC_LONG(bytes.size())))
#else
        if (EVP_DigestUpdate(hash_.get(),bytes.data(),bytes.size())!=1)
#endif
            throw std::runtime_error("snapshot hash update failed");
    }
    Digest finish() {
        Digest digest;
#ifdef __APPLE__
        if (!CC_SHA256_Final(digest.data(),&hash_))
#else
        if (EVP_DigestFinal_ex(hash_.get(),digest.data(),nullptr)!=1)
#endif
            throw std::runtime_error("snapshot hash failed");
        auto stored=digest;
        transfer(stored);
        if (reading()) {
            uint8_t extra;
            if (stored!=digest || ::read(fd_,&extra,1)!=0)
                throw std::runtime_error("public KV snapshot checksum mismatch");
        } else {
            if (::fsync(fd_)) throw std::runtime_error("public KV snapshot sync failed");
            int file=fd_;
            fd_=-1;
            if (::close(file)) throw std::runtime_error("cannot close public KV snapshot");
            if (::link(temporary_.c_str(),target_.c_str())) {
                if (errno!=EEXIST) throw std::runtime_error("cannot install new public KV snapshot");
                // A concurrent publisher won. Validate its complete file without
                // replacing it or importing any pages into this warm worker.
                Snapshot winner(target_.c_str());
                if (!winner.reading()) throw std::runtime_error("public KV snapshot disappeared");
                winner.header(identity_,payload_);
                std::array<uint8_t,32768> buffer;
                for (uint64_t remaining=payload_;remaining;) {
                    auto count=std::min<uint64_t>(remaining,buffer.size());
                    winner.chunk(std::span(buffer).first(size_t(count)));
                    remaining-=count;
                }
                if (winner.finish()!=digest)
                    throw std::runtime_error("conflicting public KV snapshot payload");
            }
        }
        return digest;
    }
};
}
