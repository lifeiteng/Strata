// metal/src/gguf_lite.cpp - see gguf_lite.h.
#include "gguf_lite.h"

#include "gguf_geometry.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>

namespace gguf {

namespace {
struct Reader {
    const uint8_t* p;
    const uint8_t* end;
    bool ok = true;
    template <class T> T get() {
        T v{};
        if (p + sizeof(T) > end) { ok = false; return v; }
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (!ok || p + n > end) { ok = false; return {}; }
        std::string s((const char*)p, n);
        p += n;
        return s;
    }
};
// value types: 0 u8 1 i8 2 u16 3 i16 4 u32 5 i32 6 f32 7 bool 8 string 9 array 10 u64 11 i64 12 f64
size_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return 0;
}
double scalar_num(Reader& r, uint32_t t) {
    switch (t) {
        case 0: return r.get<uint8_t>(); case 1: return r.get<int8_t>(); case 2: return r.get<uint16_t>();
        case 3: return r.get<int16_t>(); case 4: return r.get<uint32_t>(); case 5: return r.get<int32_t>();
        case 6: return r.get<float>(); case 7: return r.get<uint8_t>(); case 10: return (double)r.get<uint64_t>();
        case 11: return (double)r.get<int64_t>(); case 12: return r.get<double>();
    }
    r.ok = false;
    return 0;
}
}  // namespace

bool File::open(const std::string& p, std::string& err) {
    path = p;
    const int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) { err = "cannot open " + p; return false; }
    struct stat st;
    fstat(fd, &st);
    file_bytes = (size_t)st.st_size;
    const size_t page = (size_t)getpagesize();
    map_bytes = (file_bytes + page - 1) / page * page;
    map = mmap(nullptr, map_bytes, PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (map == MAP_FAILED) { map = nullptr; err = "mmap failed: " + p; return false; }
    Reader r{(const uint8_t*)map, (const uint8_t*)map + file_bytes};
    if (r.get<uint32_t>() != 0x46554747u) { err = "not a GGUF file"; return false; }
    if (r.get<uint32_t>() != 3) { err = "GGUF version is not 3"; return false; }
    const uint64_t n_t = r.get<uint64_t>(), n_kv = r.get<uint64_t>();
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv && r.ok; ++i) {
        const std::string key = r.str();
        const uint32_t t = r.get<uint32_t>();
        if (t == 8) meta_str[key] = r.str();
        else if (t == 9) {
            const uint32_t et = r.get<uint32_t>();
            const uint64_t n = r.get<uint64_t>();
            if (et == 8) for (uint64_t k = 0; k < n && r.ok; ++k) r.str();
            else r.p += n * scalar_size(et);
        } else {
            const double v = scalar_num(r, t);
            meta_num[key] = v;
            if (key == "general.alignment") align = (uint64_t)v;
        }
    }
    std::vector<Tensor> ts;
    for (uint64_t i = 0; i < n_t && r.ok; ++i) {
        Tensor t;
        t.name = r.str();
        const uint32_t nd = r.get<uint32_t>();
        for (uint32_t k = 0; k < nd; ++k) t.shape.push_back(r.get<uint64_t>());
        t.type = (int)r.get<uint32_t>();
        t.offset = r.get<uint64_t>();
        ts.push_back(t);
    }
    if (!r.ok) { err = "truncated GGUF header"; return false; }
    const uint64_t pos = (uint64_t)(r.p - (const uint8_t*)map);
    const uint64_t data = (pos + align - 1) / align * align;
    for (Tensor& t : ts) {
        t.offset += data;
        if (t.type == 202) {
            const uint64_t n_slices = (t.shape.size() >= 3) ? t.shape[2] : 1u;
            const uint8_t* p = (const uint8_t*)map;
            uint64_t off = t.offset;
            uint64_t total = 0;
            static constexpr uint64_t kLutSz[4] = {2048u, 1024u, 4096u, 2048u};
            auto rd16 = [](const uint8_t* b) -> uint16_t { return (uint16_t)b[0] | ((uint16_t)b[1] << 8); };
            auto rd32 = [](const uint8_t* b) -> uint32_t {
                return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
            };
            auto rd64 = [&rd32](const uint8_t* b) -> uint64_t {
                return (uint64_t)rd32(b) | ((uint64_t)rd32(b + 4) << 32);
            };
            for (uint64_t s = 0; s < n_slices; ++s) {
                if (off > file_bytes || file_bytes - off < 64u) {
                    err = "FTQ tensor " + t.name + " truncated";
                    return false;
                }
                const uint8_t* h = p + off;
                if (rd32(h + 0) != 0x31515446u || rd32(h + 4) != 1u || rd32(h + 8) != 32u || rd32(h + 12) != 1u) {
                    err = "FTQ tensor " + t.name + " has invalid FTQ1 header";
                    return false;
                }
                const uint32_t rows = rd32(h + 16), cols = rd32(h + 20), flags = rd32(h + 24);
                const uint16_t rq3 = rd16(h + 28);
                const uint8_t lk = h[30], sk = h[31];
                const uint64_t pl = rd64(h + 40), sc = rd64(h + 48);
                const uint32_t has_lut = rd32(h + 60);
                if (rows == 0 || cols == 0 || (!(flags & 4u) && (rq3 < 8u || rq3 > 64u)) ||
                    lk > 3u || sk > 1u || (has_lut & ~1u) != 0u || ((flags & 8u) != 0u) != (has_lut != 0u)) {
                    err = "FTQ tensor " + t.name + " has invalid metadata";
                    return false;
                }
                const uint32_t rm = (flags & 16u) ? 1u : ((flags & 2u) ? 128u : 16u);
                const uint32_t cm = (flags & (1u | 16u)) ? 128u : 16u;
                const uint32_t pr = (rows + rm - 1u) / rm * rm;
                const uint32_t pc = (cols + cm - 1u) / cm * cm;
                const uint64_t avail = file_bytes - off;
                auto adv16 = [&](uint64_t& cur_off, uint64_t len) -> bool {
                    if (len > avail - cur_off) return false;
                    const uint64_t end = cur_off + len;
                    if (end > UINT64_MAX - 15ull) return false;
                    const uint64_t al = (end + 15ull) & ~15ull;
                    if (al > avail) return false;
                    cur_off = al;
                    return true;
                };
                uint64_t cur = 64u;
                if (!adv16(cur, pl) || !adv16(cur, sc) ||
                    (has_lut && !adv16(cur, kLutSz[lk])) ||
                    ((flags & 1u) && !adv16(cur, pc / 8u)) ||
                    ((flags & 2u) && !adv16(cur, pr / 8u)) ||
                    ((flags & 4u) && !adv16(cur, (uint64_t)(pr / 16u) * 16u))) {
                    err = "FTQ tensor " + t.name + " overflows file";
                    return false;
                }
                off += cur;
                total += cur;
            }
            t.bytes = total;
            tensors[t.name] = t;
            continue;
        }
        uint64_t n = 1;
        for (uint64_t d : t.shape) n *= d;
        uint64_t be = 0, bb = 0;
        if (!type_geometry(t.type, be, bb) || be == 0) {
            err = "tensor " + t.name + " has type " + std::to_string(t.type) + ", whose block size this build does not know";
            return false;
        }
        t.bytes = n / be * bb;
        tensors[t.name] = t;
    }
    return true;
}

File::~File() {
    if (map) munmap(map, map_bytes);
}

}  // namespace gguf
