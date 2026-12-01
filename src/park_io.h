// park_io.h - parked sequences streamed between the GPUs and a file (the SSD tier of the prompt cache).
//
// The engines' park / unpark code addresses a parked record as one host buffer (base + offset). While a ParkIO is open,
// the engine uses `base` (a virtual address, never dereferenced) as that buffer and routes its copies through copy():
// a copy into [base, base + size) goes device -> pinned staging -> pwrite at the offset; a copy out of it goes
// pread -> staging -> device. Other copies are plain cudaMemcpyAsync, so the same code serves the pinned pool.
#pragma once
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace duet {

class ParkIO {
public:
    char* const base = reinterpret_cast<char*>(uintptr_t(1) << 46);
    ~ParkIO() { if (fd_ >= 0) ::close(fd_); if (stage_) cudaFreeHost(stage_); }
    // write: create / truncate `path` for a record of `bytes`; read: `path` must hold exactly `bytes`
    void open(const std::string& path, size_t bytes, bool write) {
        if (!stage_ && cudaHostAlloc(&stage_, kStage, cudaHostAllocPortable) != cudaSuccess) {
            stage_ = nullptr; (void) cudaGetLastError();
            throw std::runtime_error("park io: no pinned staging memory");
        }
        fd_ = ::open(path.c_str(), write ? (O_WRONLY | O_CREAT | O_TRUNC) : O_RDONLY, 0644);
        if (fd_ < 0) throw std::runtime_error("park io: cannot open " + path);
        if (!write) {
            struct stat st{};
            if (::fstat(fd_, &st) != 0 || (size_t) st.st_size != bytes) { close(); throw std::runtime_error("park io: " + path + " has the wrong size"); }
        }
        size_ = bytes;
    }
    void close() { if (fd_ >= 0) ::close(fd_); fd_ = -1; size_ = 0; }
    bool active() const { return fd_ >= 0; }
    cudaError_t copy(void* dst, const void* src, size_t n, cudaStream_t st) {
        if (in(dst)) {   // device -> file
            const size_t off = (size_t) ((char*) dst - base);
            for (size_t d = 0; d < n; d += kStage) {
                const size_t c = std::min(kStage, n - d);
                cudaError_t e = cudaMemcpyAsync(stage_, (const char*) src + d, c, cudaMemcpyDeviceToHost, st);
                if (e == cudaSuccess) e = cudaStreamSynchronize(st);
                if (e != cudaSuccess) return e;
                xfer(true, c, off + d);
            }
            return cudaSuccess;
        }
        if (in(src)) {   // file -> device
            const size_t off = (size_t) ((const char*) src - base);
            for (size_t d = 0; d < n; d += kStage) {
                const size_t c = std::min(kStage, n - d);
                xfer(false, c, off + d);
                cudaError_t e = cudaMemcpyAsync((char*) dst + d, stage_, c, cudaMemcpyHostToDevice, st);
                if (e == cudaSuccess) e = cudaStreamSynchronize(st);
                if (e != cudaSuccess) return e;
            }
            return cudaSuccess;
        }
        return cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, st);
    }

private:
    static constexpr size_t kStage = (size_t) 32 << 20;
    int fd_ = -1;
    size_t size_ = 0;
    void* stage_ = nullptr;
    bool in(const void* p) const { return fd_ >= 0 && (const char*) p >= base && (const char*) p < base + size_; }
    void xfer(bool write, size_t n, size_t off) {
        size_t done = 0;
        while (done < n) {
            const ssize_t r = write ? ::pwrite(fd_, (const char*) stage_ + done, n - done, (off_t) (off + done))
                                    : ::pread(fd_, (char*) stage_ + done, n - done, (off_t) (off + done));
            if (r <= 0) throw std::runtime_error(write ? "park io: write failed (disk full?)" : "park io: read failed");
            done += (size_t) r;
        }
    }
};

}  // namespace duet
