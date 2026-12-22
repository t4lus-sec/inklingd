#pragma once
// Zero-dependency mmap Safetensors loader for Inkling-2-Small (dense, EXL3 experts, MTP, vision).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace inkd {

struct TensorInfo {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    size_t data_begin = 0;  // relative to start of binary payload
    size_t data_end = 0;
    int file_idx = -1;

    size_t nbytes() const { return data_end - data_begin; }
    int64_t numel() const {
        int64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
};

struct MappedSafetensors {
    std::string path;
    int fd = -1;
    void* map_ptr = nullptr;
    size_t file_size = 0;
    size_t payload_offset = 0;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::unordered_map<std::string, std::string> metadata;

    MappedSafetensors() = default;
    MappedSafetensors(const MappedSafetensors&) = delete;
    MappedSafetensors& operator=(const MappedSafetensors&) = delete;
    MappedSafetensors(MappedSafetensors&& o) noexcept
        : path(std::move(o.path)), fd(o.fd), map_ptr(o.map_ptr),
          file_size(o.file_size), payload_offset(o.payload_offset),
          tensors(std::move(o.tensors)), metadata(std::move(o.metadata)) {
        o.fd = -1;
        o.map_ptr = nullptr;
        o.file_size = 0;
    }
    ~MappedSafetensors() { close_map(); }

    void close_map() {
        if (map_ptr && map_ptr != MAP_FAILED) munmap(map_ptr, file_size);
        if (fd >= 0) close(fd);
        map_ptr = nullptr;
        fd = -1;
        file_size = 0;
    }

    // Unmap, evict OS page cache for this shard, and close fd (reclaims dead page cache immediately!).
    void close_and_drop() {
        if (map_ptr && map_ptr != MAP_FAILED) {
            munmap(map_ptr, file_size);
            map_ptr = nullptr;
        }
        if (fd >= 0) {
#ifdef __linux__
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
            close(fd);
            fd = -1;
        }
        file_size = 0;
    }

    const uint8_t* data_ptr(const TensorInfo& t) const {
        return static_cast<const uint8_t*>(map_ptr) + payload_offset + t.data_begin;
    }

    void pread_tensor(const TensorInfo& t, void* dst) const {
        size_t off = payload_offset + t.data_begin;
        size_t rem = t.nbytes();
        uint8_t* p = static_cast<uint8_t*>(dst);
        while (rem > 0) {
            ssize_t r = pread(fd, p, rem, static_cast<off_t>(off));
            if (r <= 0) throw std::runtime_error("pread failed on " + path);
            p += r;
            off += static_cast<size_t>(r);
            rem -= static_cast<size_t>(r);
        }
    }

    static void skip_ws(const char* s, size_t n, size_t& i) {
        while (i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }

    static std::string parse_string(const char* s, size_t n, size_t& i) {
        skip_ws(s, n, i);
        if (i >= n || s[i] != '"') throw std::runtime_error("JSON expected '\"'");
        ++i;
        std::string out;
        while (i < n && s[i] != '"') {
            if (s[i] == '\\' && i + 1 < n) {
                ++i;
                char c = s[i++];
                if (c == 'n') out.push_back('\n');
                else if (c == 't') out.push_back('\t');
                else if (c == 'r') out.push_back('\r');
                else out.push_back(c);
            } else {
                out.push_back(s[i++]);
            }
        }
        if (i >= n || s[i] != '"') throw std::runtime_error("JSON unterminated string");
        ++i;
        return out;
    }

    static int64_t parse_int(const char* s, size_t n, size_t& i) {
        skip_ws(s, n, i);
        bool neg = false;
        if (i < n && s[i] == '-') { neg = true; ++i; }
        int64_t v = 0;
        while (i < n && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i++] - '0');
        }
        return neg ? -v : v;
    }

    static void skip_value(const char* s, size_t n, size_t& i) {
        skip_ws(s, n, i);
        if (i >= n) return;
        char c = s[i];
        if (c == '"') { (void)parse_string(s, n, i); return; }
        if (c == '{') {
            ++i;
            while (i < n) {
                skip_ws(s, n, i);
                if (s[i] == '}') { ++i; return; }
                (void)parse_string(s, n, i);
                skip_ws(s, n, i);
                if (i < n && s[i] == ':') ++i;
                skip_value(s, n, i);
                skip_ws(s, n, i);
                if (i < n && s[i] == ',') ++i;
            }
            return;
        }
        if (c == '[') {
            ++i;
            while (i < n) {
                skip_ws(s, n, i);
                if (s[i] == ']') { ++i; return; }
                skip_value(s, n, i);
                skip_ws(s, n, i);
                if (i < n && s[i] == ',') ++i;
            }
            return;
        }
        while (i < n && s[i] != ',' && s[i] != '}' && s[i] != ']' && s[i] != ' ' && s[i] != '\n' && s[i] != '\r') ++i;
    }

    void open_file(const std::string& p, int fidx = 0, bool do_mmap = true) {
        path = p;
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open safetensors: " + p);
        struct stat st {};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + p);
        file_size = static_cast<size_t>(st.st_size);

        uint64_t hdr_len = 0;
        if (pread(fd, &hdr_len, 8, 0) != 8) throw std::runtime_error("Cannot read header len: " + p);
        payload_offset = 8 + static_cast<size_t>(hdr_len);
        std::string hdr(hdr_len, '\0');
        size_t got = 0;
        while (got < hdr_len) {
            ssize_t r = pread(fd, &hdr[got], hdr_len - got, 8 + got);
            if (r <= 0) throw std::runtime_error("Cannot read header: " + p);
            got += static_cast<size_t>(r);
        }

        if (do_mmap) {
            map_ptr = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
            if (map_ptr == MAP_FAILED) {
                map_ptr = nullptr;
                throw std::runtime_error("mmap failed: " + p);
            }
        }

        // Parse top-level JSON object
        const char* s = hdr.data();
        size_t n = hdr.size(), i = 0;
        skip_ws(s, n, i);
        if (i >= n || s[i] != '{') throw std::runtime_error("Invalid safetensors header: " + p);
        ++i;
        while (i < n) {
            skip_ws(s, n, i);
            if (i < n && s[i] == '}') break;
            std::string key = parse_string(s, n, i);
            skip_ws(s, n, i);
            if (i < n && s[i] == ':') ++i;
            skip_ws(s, n, i);
            if (key == "__metadata__") {
                if (i < n && s[i] == '{') {
                    ++i;
                    while (i < n) {
                        skip_ws(s, n, i);
                        if (i < n && s[i] == '}') { ++i; break; }
                        std::string mk = parse_string(s, n, i);
                        skip_ws(s, n, i);
                        if (i < n && s[i] == ':') ++i;
                        skip_ws(s, n, i);
                        if (i < n && s[i] == '"') {
                            metadata.emplace(std::move(mk), parse_string(s, n, i));
                        } else {
                            // Capture bare scalar tokens (numbers/bools) or skip nested structures
                            size_t v0 = i;
                            skip_value(s, n, i);
                            if (v0 < i && s[v0] != '{' && s[v0] != '[') {
                                metadata.emplace(std::move(mk), std::string(s + v0, i - v0));
                            }
                        }
                        skip_ws(s, n, i);
                        if (i < n && s[i] == ',') ++i;
                    }
                } else {
                    skip_value(s, n, i);
                }
            } else {
                if (i >= n || s[i] != '{') throw std::runtime_error("Expected tensor object for " + key);
                ++i;
                TensorInfo ti;
                ti.name = key;
                ti.file_idx = fidx;
                while (i < n) {
                    skip_ws(s, n, i);
                    if (s[i] == '}') { ++i; break; }
                    std::string f = parse_string(s, n, i);
                    skip_ws(s, n, i);
                    if (i < n && s[i] == ':') ++i;
                    if (f == "dtype") {
                        ti.dtype = parse_string(s, n, i);
                    } else if (f == "shape") {
                        skip_ws(s, n, i);
                        if (s[i] == '[') ++i;
                        while (i < n) {
                            skip_ws(s, n, i);
                            if (s[i] == ']') { ++i; break; }
                            ti.shape.push_back(parse_int(s, n, i));
                            skip_ws(s, n, i);
                            if (i < n && s[i] == ',') ++i;
                        }
                    } else if (f == "data_offsets") {
                        skip_ws(s, n, i);
                        if (s[i] == '[') ++i;
                        ti.data_begin = static_cast<size_t>(parse_int(s, n, i));
                        skip_ws(s, n, i);
                        if (i < n && s[i] == ',') ++i;
                        ti.data_end = static_cast<size_t>(parse_int(s, n, i));
                        skip_ws(s, n, i);
                        if (i < n && s[i] == ']') ++i;
                    } else {
                        skip_value(s, n, i);
                    }
                    skip_ws(s, n, i);
                    if (i < n && s[i] == ',') ++i;
                }
                tensors.emplace(ti.name, std::move(ti));
            }
            skip_ws(s, n, i);
            if (i < n && s[i] == ',') ++i;
        }
    }
};

}  // namespace inkd
