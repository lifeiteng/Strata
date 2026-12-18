// src/kernels/ftq_bridge.cpp - Host/CPU bridge between Strata and FTQ (GGML type 202).
#include "strata/kernels/ftq_bridge.hpp"

#include "ftq/ftq.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

static_assert(FTQ_ABI_VERSION == 1u, "Strata FTQ bridge requires FTQ_ABI_VERSION == 1");

namespace strata::kernels {
namespace {

std::mutex g_meta_mu;
std::vector<FtqLayerMeta> g_layer_meta;

void ensure_ftq_abi() {
    static const bool ok = []() {
        const uint32_t v = ftq_abi_version();
        if (v != FTQ_ABI_VERSION) {
            std::fprintf(stderr, "strata: libftq ABI version mismatch (got %u, expected %u)\n",
                         v, (unsigned) FTQ_ABI_VERSION);
            std::abort();
        }
        return true;
    }();
    (void) ok;
}

struct CpuScratch {
    std::vector<uint8_t> ws;

    ftq_cmd make_cmd(const ftq_format& fmt, const ftq_epilogue* epi,
                     uint32_t nt, bool has_gate, int r0, int r1) {
        (void) epi;
        size_t need = 0, align = 64;
        if (ftq_workspace_size(FTQ_OP_LINEAR, &fmt, nullptr, 1u, &need, &align) != FTQ_OK) {
            need = 0;
            align = 64;
        }
        // cpu_linear_impl carves temporary [x_tmp, wu, wg] buffers from cmd.scratch before sub_exec.ws
        // whenever batch > 1, row slicing is active, or inputs/outputs are scattered.
        const uint32_t pc = (fmt.cols + 127u) & ~127u;
        const uint32_t pr = (fmt.rows + 127u) & ~127u;
        const size_t tmp_elems = (size_t) nt * (size_t) pc +
                                 (size_t) nt * (has_gate ? 2u : 1u) * (size_t) pr;
        const size_t tmp_bytes = tmp_elems * sizeof(float) + 256u;
        const size_t total = tmp_bytes + need;
        if (align < 64) align = 64;
        const size_t cap = total + align;
        if (ws.size() < cap) ws.resize(cap);
        uintptr_t p = reinterpret_cast<uintptr_t>(ws.data());
        uintptr_t aligned = (p + align - 1) & ~(uintptr_t)(align - 1);
        (void) r0;
        (void) r1;
        return ftq_cmd_cpu(nullptr, nullptr, 1u,
                           total > 0 ? ftq_buf_ptr(reinterpret_cast<void*>(aligned), total) : ftq_buf_null());
    }
};

CpuScratch& tls_scratch() {
    thread_local CpuScratch s;
    return s;
}

[[noreturn]] void ftq_cpu_fatal(const char* where, ftq_status st) {
    std::fprintf(stderr, "strata: %s failed: %s (%d)\n", where, ftq_strerror(st), (int) st);
    std::abort();
}

}  // namespace

void ftq_set_layer_meta(int layer, size_t up_off, size_t down_off,
                        const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64]) {
    if (layer < 0) return;
    std::lock_guard<std::mutex> lk(g_meta_mu);
    if (g_layer_meta.size() <= (size_t) layer) g_layer_meta.resize((size_t) layer + 1);
    FtqLayerMeta& m = g_layer_meta[(size_t) layer];
    m.valid = true;
    m.up_off = up_off;
    m.down_off = down_off;
    std::memcpy(m.gu_hdr64, gu_hdr64, 64);
    std::memcpy(m.d_hdr64, d_hdr64, 64);
}

FtqLayerMeta ftq_get_layer_meta(int layer) {
    if (layer < 0) return FtqLayerMeta{};
    std::lock_guard<std::mutex> lk(g_meta_mu);
    if ((size_t) layer >= g_layer_meta.size()) return FtqLayerMeta{};
    return g_layer_meta[(size_t) layer];
}

bool ftq_parse_expert_blob_offsets(const uint8_t* blob, size_t blob_bytes,
                                   size_t& up_off, size_t& down_off,
                                   uint8_t gu_hdr64[64], uint8_t d_hdr64[64],
                                   std::string& err) {
    ensure_ftq_abi();
    if (blob == nullptr || blob_bytes < 192) {
        err = "ftq blob: null or smaller than 3x64B headers";
        return false;
    }
    ftq_reader rd{};
    ftq_reader_init_mem(&rd, blob, (uint64_t) blob_bytes);
    ftq_span_info si{};
    uint64_t offs[4]{};
    uint8_t hdrs[3u * 64u]{};
    ftq_status st = ftq_inspect_span(&rd, 0ull, 3u, 0u, 0u, 0ull, FTQ_INSPECT_DEFAULT,
                                     &si, offs, (uint64_t) sizeof(offs),
                                     hdrs, (uint64_t) sizeof(hdrs));
    if (st != FTQ_OK) {
        err = std::string("ftq_inspect_span: ") + ftq_strerror(st);
        return false;
    }
    if (si.total_bytes != (uint64_t) blob_bytes) {
        err = "ftq blob: 3-part span length does not match expert blob length";
        return false;
    }
    ftq_moe_class_desc cg{}, cu{}, cd{};
    if (ftq_moe_class_desc_from_header(hdrs + 0u, &cg) != FTQ_OK ||
        ftq_moe_class_desc_from_header(hdrs + 64u, &cu) != FTQ_OK ||
        ftq_moe_class_desc_from_header(hdrs + 128u, &cd) != FTQ_OK) {
        err = "ftq blob: invalid gate/up/down class header";
        return false;
    }
    if (!ftq_moe_class_equal(&cg, &cu)) {
        err = "ftq blob: gate/up format class mismatch";
        return false;
    }
    if (cg.flags != 0u || cd.flags != 0u) {
        err = "ftq blob: routed expert blobs require flags == 0";
        return false;
    }
    up_off = (size_t) offs[1];
    down_off = (size_t) offs[2];
    if (gu_hdr64 != nullptr) std::memcpy(gu_hdr64, hdrs + 64u, 64);
    if (d_hdr64 != nullptr) std::memcpy(d_hdr64, hdrs + 128u, 64);
    return true;
}

void ftq_cpu_moe_gu(const uint8_t* blob, size_t blob_bytes,
                    size_t up_off_hint,
                    const float* const* x, int nt,
                    float* const* ff, int r0, int r1) {
    ensure_ftq_abi();
    if (nt <= 0 || r1 <= r0) return;
    if (up_off_hint != 0 && blob_bytes > 0 && up_off_hint >= blob_bytes) {
        ftq_cpu_fatal("ftq_cpu_moe_gu(bad up_off_hint)", FTQ_ERROR_BUFFER_TOO_SMALL);
    }
    const uint64_t cap_g = (blob_bytes > 0)
                               ? (uint64_t) (up_off_hint != 0 ? up_off_hint : blob_bytes)
                               : (std::numeric_limits<uint64_t>::max)();
    ftq_blob_layout lg{}, lu{};
    ftq_status st = ftq_blob_parse_header_bounded(blob, cap_g, &lg);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_gu(gate hdr)", st);

    const size_t uoff = (up_off_hint != 0) ? up_off_hint : (size_t) lg.blob_bytes;
    if (blob_bytes > 0 && uoff >= blob_bytes) {
        ftq_cpu_fatal("ftq_cpu_moe_gu(up offset)", FTQ_ERROR_BUFFER_TOO_SMALL);
    }
    const uint8_t* up_ptr = blob + uoff;
    const uint64_t cap_u = (blob_bytes > 0)
                               ? (uint64_t) (blob_bytes - uoff)
                               : (std::numeric_limits<uint64_t>::max)();
    st = ftq_blob_parse_header_bounded(up_ptr, cap_u, &lu);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_gu(up hdr)", st);

    ftq_tensor t_gate{}, t_up{};
    st = ftq_blob_read_nocrc(blob, lg.blob_bytes, &t_gate);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_gu(read gate)", st);
    st = ftq_blob_read_nocrc(up_ptr, lu.blob_bytes, &t_up);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_gu(read up)", st);

    const uint32_t rows = t_up.fmt.rows;
    if (t_gate.fmt.flags != 0u || t_up.fmt.flags != 0u ||
        t_gate.fmt.rows != rows || t_gate.fmt.cols != t_up.fmt.cols ||
        r0 < 0 || r1 > (int) rows) {
        ftq_cpu_fatal("ftq_cpu_moe_gu(dims/flags)", FTQ_ERROR_BAD_SHAPE);
    }

    ftq_epilogue epi{};
    ftq_epilogue_init(&epi);
    epi.glu_op = FTQ_GLU_SWIGLU;
    epi.bias_kind = FTQ_BIAS_NONE;

    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.batch = (uint32_t) nt;
    lop.x_dtype = FTQ_DTYPE_F32;
    lop.y_dtype = FTQ_DTYPE_F32;
    lop.prec_flags = FTQ_PREC_F32;
    lop.row_begin = (uint32_t) r0;
    lop.row_end = (uint32_t) r1;
    lop.is_scattered = 1u;
    lop.x_ptrs = x;
    std::vector<float*> y_slice;
    if (r0 > 0) {
        y_slice.resize((size_t) nt);
        for (int b = 0; b < nt; ++b) y_slice[(size_t) b] = ff[b] + r0;
        lop.y_ptrs = y_slice.data();
    } else {
        lop.y_ptrs = ff;
    }
    lop.epilogue = &epi;

    CpuScratch& sc = tls_scratch();
    const ftq_cmd cmd = sc.make_cmd(t_up.fmt, &epi, (uint32_t) nt, true, r0, r1);
    st = ftq_cpu_linear_view(&t_up, &t_gate, &lop, &cmd);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_gu(linear_view)", st);
}

void ftq_cpu_moe_down(const uint8_t* blob, size_t blob_bytes,
                      size_t up_off_hint, size_t down_off_hint,
                      const float* const* h, int nt,
                      float* const* out, int r0, int r1) {
    ensure_ftq_abi();
    if (nt <= 0 || r1 <= r0) return;
    const uint8_t* down_ptr = nullptr;
    uint64_t cap_d = (std::numeric_limits<uint64_t>::max)();
    if (down_off_hint != 0) {
        if (blob_bytes > 0 && down_off_hint >= blob_bytes) {
            ftq_cpu_fatal("ftq_cpu_moe_down(bad down_off_hint)", FTQ_ERROR_BUFFER_TOO_SMALL);
        }
        down_ptr = blob + down_off_hint;
        if (blob_bytes > 0) {
            cap_d = (uint64_t) (blob_bytes - down_off_hint);
        }
    } else {
        if (up_off_hint != 0 && blob_bytes > 0 && up_off_hint >= blob_bytes) {
            ftq_cpu_fatal("ftq_cpu_moe_down(bad up_off_hint)", FTQ_ERROR_BUFFER_TOO_SMALL);
        }
        const uint64_t cap_g = (blob_bytes > 0)
                                   ? (uint64_t) (up_off_hint != 0 ? up_off_hint : blob_bytes)
                                   : (std::numeric_limits<uint64_t>::max)();
        ftq_blob_layout lg{}, lu{};
        ftq_status st = ftq_blob_parse_header_bounded(blob, cap_g, &lg);
        if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_down(gate hdr)", st);
        const size_t uoff = (up_off_hint != 0) ? up_off_hint : (size_t) lg.blob_bytes;
        if (blob_bytes > 0 && uoff >= blob_bytes) {
            ftq_cpu_fatal("ftq_cpu_moe_down(up offset)", FTQ_ERROR_BUFFER_TOO_SMALL);
        }
        const uint8_t* up_ptr = blob + uoff;
        const uint64_t cap_u = (blob_bytes > 0)
                                   ? (uint64_t) (blob_bytes - uoff)
                                   : (std::numeric_limits<uint64_t>::max)();
        st = ftq_blob_parse_header_bounded(up_ptr, cap_u, &lu);
        if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_down(up hdr)", st);
        const size_t doff = uoff + (size_t) lu.blob_bytes;
        if (blob_bytes > 0 && doff >= blob_bytes) {
            ftq_cpu_fatal("ftq_cpu_moe_down(down offset)", FTQ_ERROR_BUFFER_TOO_SMALL);
        }
        down_ptr = blob + doff;
        if (blob_bytes > 0) {
            cap_d = (uint64_t) (blob_bytes - doff);
        }
    }

    ftq_blob_layout ld{};
    ftq_status st = ftq_blob_parse_header_bounded(down_ptr, cap_d, &ld);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_down(down hdr)", st);

    ftq_tensor t_down{};
    st = ftq_blob_read_nocrc(down_ptr, ld.blob_bytes, &t_down);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_down(read down)", st);

    const uint32_t rows = t_down.fmt.rows;
    if (t_down.fmt.flags != 0u || r0 < 0 || r1 > (int) rows) {
        ftq_cpu_fatal("ftq_cpu_moe_down(dims/flags)", FTQ_ERROR_BAD_SHAPE);
    }

    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.batch = (uint32_t) nt;
    lop.x_dtype = FTQ_DTYPE_F32;
    lop.y_dtype = FTQ_DTYPE_F32;
    lop.prec_flags = FTQ_PREC_F32;
    lop.row_begin = (uint32_t) r0;
    lop.row_end = (uint32_t) r1;
    lop.is_scattered = 1u;
    lop.x_ptrs = h;
    std::vector<float*> y_slice;
    if (r0 > 0) {
        y_slice.resize((size_t) nt);
        for (int b = 0; b < nt; ++b) y_slice[(size_t) b] = out[b] + r0;
        lop.y_ptrs = y_slice.data();
    } else {
        lop.y_ptrs = out;
    }

    CpuScratch& sc = tls_scratch();
    const ftq_cmd cmd = sc.make_cmd(t_down.fmt, nullptr, (uint32_t) nt, false, r0, r1);
    st = ftq_cpu_linear_view(&t_down, nullptr, &lop, &cmd);
    if (st != FTQ_OK) ftq_cpu_fatal("ftq_cpu_moe_down(linear_view)", st);
}

}  // namespace strata::kernels
