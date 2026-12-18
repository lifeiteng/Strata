// ftq_metal_bridge.cpp - Bridge between Strata Metal engine and FTQ Metal/CPU C11 APIs.
#include "ftq_metal_bridge.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

static_assert(FTQ_ABI_VERSION == 1u, "Strata Metal FTQ bridge requires FTQ_ABI_VERSION == 1");

namespace strata::metal_engine {
namespace {

constexpr int kSlotStride = 512;

constexpr const char* kFtqMoeOutPrelude = R"(
#define NO_GGML_COMMON 1
#include <metal_stdlib>
using namespace metal;
struct FtqMoeOutArgs { uint n_tok; uint n_embd; };
kernel void ftq_moe_out(device const float* yr [[buffer(0)]],
                        device const float* ysh [[buffer(1)]],
                        device const float* sg [[buffer(2)]],
                        device float* bo [[buffer(3)]],
                        constant FtqMoeOutArgs& a [[buffer(4)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd;
    if (t >= a.n_tok) return;
    bo[gid] = fma(1.0f / (1.0f + exp(-sg[t])), ysh[gid], yr[gid]);
}
)";

struct FtqMoeOutArgs {
    uint32_t n_tok;
    uint32_t n_embd;
};

[[noreturn]] void fatal_ftq(const char* where, ftq_status st) {
    std::fprintf(stderr, "strata metal ftq: %s failed: %s (%d)\n", where, ftq_strerror(st), (int) st);
    std::exit(5);
}

void ensure_ftq_abi() {
    static const bool ok = []() {
        const uint32_t v = ftq_abi_version();
        if (v != FTQ_ABI_VERSION) {
            std::fprintf(stderr, "strata metal ftq: libftq ABI mismatch (got %u, expected %u)\n",
                         v, (unsigned) FTQ_ABI_VERSION);
            std::exit(5);
        }
        return true;
    }();
    (void) ok;
}

enum class GemmMode { Auto, F32, Fp16, W8A8 };

GemmMode parse_ftq_gemm_mode() {
    const char* exact = std::getenv("STRATA_EXACT");
    if (exact && std::strcmp(exact, "1") == 0) return GemmMode::F32;
    const char* env = std::getenv("STRATA_FTQ_GEMM");
    const char* env_name = "STRATA_FTQ_GEMM";
    if (!env || !*env) {
        env = std::getenv("STRATA_METAL_FTQ_GEMM");
        env_name = "STRATA_METAL_FTQ_GEMM";
    }
    if (!env || !*env || std::strcmp(env, "auto") == 0) return GemmMode::Auto;
    if (std::strcmp(env, "f32") == 0) return GemmMode::F32;
    if (std::strcmp(env, "fp16") == 0) return GemmMode::Fp16;
    if (std::strcmp(env, "w8a8") == 0) return GemmMode::W8A8;
    std::fprintf(stderr, "strata metal ftq: unknown %s='%s' (expected auto|f32|fp16|w8a8); using auto\n",
                 env_name, env);
    return GemmMode::Auto;
}

bool is_sensitive_tensor_name(const std::string& name) {
    return name == "output.weight" ||
           name.find("ffn_gate_inp") != std::string::npos ||
           name.find("mlp.gate.weight") != std::string::npos ||
           name.find("mlp.shared_expert_gate") != std::string::npos ||
           name.find("attn_gate.weight") != std::string::npos ||
           name.find("hc_") != std::string::npos ||
           name.find("_hyper_connection") != std::string::npos ||
           name.find("indexer.") != std::string::npos ||
           name.find("ssm_alpha") != std::string::npos ||
           name.find("ssm_beta") != std::string::npos ||
           name.find("ssm_dt") != std::string::npos ||
           name.find("nextn.") != std::string::npos;
}

uint32_t prec_flags_for(GemmMode mode, bool sensitive) {
    switch (mode) {
    case GemmMode::F32: return FTQ_PREC_F32;
    case GemmMode::Fp16: return FTQ_PREC_ALLOW_FP16;
    case GemmMode::W8A8: return FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
    case GemmMode::Auto:
    default:
        return sensitive ? FTQ_PREC_F32 : (FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16);
    }
}

std::string path_basename(const std::string& p) {
    const size_t slash = p.find_last_of("/\\");
    return slash == std::string::npos ? p : p.substr(slash + 1);
}

std::string path_dirname(const std::string& p) {
    const size_t slash = p.find_last_of("/\\");
    return slash == std::string::npos ? std::string(".") : (slash == 0 ? std::string("/") : p.substr(0, slash));
}

bool same_file_identity(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    if (a == b) return true;
    struct stat sa{}, sb{};
    if (::stat(a.c_str(), &sa) == 0 && ::stat(b.c_str(), &sb) == 0) {
        return sa.st_dev == sb.st_dev && sa.st_ino == sb.st_ino;
    }
    return false;
}

bool file_exists(const std::string& p) {
    struct stat st{};
    return !p.empty() && ::stat(p.c_str(), &st) == 0;
}

uint32_t parse_ftq_prec_flags() {
    return prec_flags_for(parse_ftq_gemm_mode(), false);
}

bool read_file_range(int fd, uint64_t off, uint64_t len, void* dst) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    while (len > 0) {
        const ssize_t r = ::pread(fd, p, (size_t) std::min<uint64_t>(len, 64ull << 20), (off_t) off);
        if (r <= 0) return false;
        p += r;
        off += (uint64_t) r;
        len -= (uint64_t) r;
    }
    return true;
}

ftq_moe_table* create_resident_table3(ftq_ctx* ctx, uint32_t n_slots,
                                      const gguf::Tensor& tg, const gguf::Tensor& tu,
                                      const gguf::Tensor& td, const mtl::Buffer& W) {
    const gguf::Tensor* ts[3] = {&tg, &tu, &td};
    std::vector<uint8_t> hdrs((size_t) 3u * (size_t) n_slots * 64u);
    ftq_moe_part_desc parts[3]{};

    for (uint32_t p = 0; p < 3u; ++p) {
        const gguf::Tensor& t = *ts[p];
        const uint8_t* base = static_cast<const uint8_t*>(W.ptr) + t.offset;
        ftq_reader rd{};
        ftq_reader_init_mem(&rd, base, t.bytes);

        ftq_span_info si{};
        uint8_t* dst_hdrs = hdrs.data() + (size_t) p * (size_t) n_slots * 64u;
        const ftq_status st = ftq_inspect_span(&rd, 0ull, n_slots, 0u, 0u, 0ull, FTQ_INSPECT_DEFAULT,
                                               &si, nullptr, 0ull,
                                               dst_hdrs, (uint64_t) n_slots * 64ull);
        if (st != FTQ_OK) fatal_ftq("ftq_inspect_span(resident_moe)", st);
        if (si.total_bytes != t.bytes) {
            std::fprintf(stderr, "strata metal ftq: MoE tensor %s span mismatch (%llu vs %llu)\n",
                         t.name.c_str(), (unsigned long long) si.total_bytes, (unsigned long long) t.bytes);
            std::exit(2);
        }

        size_t mb_off0 = 0, mb_off1 = 0;
        void* mb0 = mtl::Context::resolve_buffer(W, (size_t) t.offset, mb_off0);
        void* mb1 = (t.bytes > 0) ? mtl::Context::resolve_buffer(W, (size_t) (t.offset + t.bytes - 1), mb_off1) : mb0;
        if (!mb0 || mb0 != mb1) {
            std::fprintf(stderr, "strata metal ftq: MoE tensor %s spans multiple MTLBuffers\n", t.name.c_str());
            std::exit(5);
        }

        ftq_moe_part_desc_init(&parts[p]);
        parts[p].base = ftq_buf_mtl(mb0, mb_off0, t.bytes);
        parts[p].offset = 0ull;
        parts[p].stride_bytes = 0ull;
    }

    ftq_moe_table_desc td_moe{};
    ftq_moe_table_desc_init(&td_moe);
    td_moe.mode = FTQ_MOE_TABLE_STATIC;
    td_moe.n_slots = n_slots;
    td_moe.n_parts = 3u;
    td_moe.parts = parts;
    td_moe.host_headers64 = hdrs.data();

    ftq_moe_table* tbl = nullptr;
    const ftq_status st = ftq_moe_table_create(ctx, &td_moe, &tbl);
    if (st != FTQ_OK) fatal_ftq("ftq_moe_table_create(static 3-part)", st);
    return tbl;
}

void destroy_bundle_raw(ftq_moe_table*& tbl) {
    if (tbl) {
        ftq_moe_table_destroy(tbl);
        tbl = nullptr;
    }
}

}  // namespace

FtqMetalBridge::~FtqMetalBridge() {
    for (auto& kv : dense_cache_) {
        if (kv.second) ftq_weight_destroy(kv.second);
    }
    dense_cache_.clear();
    if (emb_host_w_) {
        ftq_weight_destroy(emb_host_w_);
        emb_host_w_ = nullptr;
    }
    for (auto& tr : res_moe_) {
        destroy_bundle_raw(tr.tbl);
    }
    res_moe_.clear();
    for (auto& tr : dyn_moe_) {
        destroy_bundle_raw(tr.tbl);
    }
    dyn_moe_.clear();
    destroy_bundle_raw(mtp_moe_.tbl);
    if (cx_) {
        if (ftq_smap_.handle) cx_->free(ftq_smap_);
        if (mtp_buf_.handle) cx_->free(mtp_buf_);
    }
    if (ctx_) {
        ftq_ctx_destroy(ctx_);
        ctx_ = nullptr;
    }
    if (cpu_ctx_) {
        ftq_ctx_destroy(cpu_ctx_);
        cpu_ctx_ = nullptr;
    }
}

uint32_t FtqMetalBridge::resolve_prec_flags() {
    static const uint32_t flags = parse_ftq_prec_flags();
    return flags;
}

bool FtqMetalBridge::init(mtl::Context& cx, const gguf::File& trunk, int n_trunk_layers, int n_experts,
                          int n_embd, int n_ff, int top_k, std::string& err) {
    (void) trunk;
    ensure_ftq_abi();
    cx_ = &cx;
    n_layers_ = n_trunk_layers;
    n_experts_ = n_experts;
    n_embd_ = n_embd;
    n_ff_ = n_ff;
    top_k_ = top_k;
    prec_flags_ = resolve_prec_flags();

    ftq_status st = ftq_ctx_create_metal(cx.raw_device(), &ctx_);
    if (st != FTQ_OK) {
        err = std::string("ftq_ctx_create_metal failed: ") + ftq_strerror(st);
        return false;
    }
    st = ftq_ctx_warmup(ctx_);
    if (st != FTQ_OK) {
        err = std::string("ftq_ctx_warmup(metal) failed: ") + ftq_strerror(st);
        ftq_ctx_destroy(ctx_);
        ctx_ = nullptr;
        return false;
    }
    st = ftq_ctx_create_cpu(nullptr, &cpu_ctx_);
    if (st != FTQ_OK) {
        err = std::string("ftq_ctx_create_cpu failed: ") + ftq_strerror(st);
        ftq_ctx_destroy(ctx_);
        ctx_ = nullptr;
        return false;
    }
    (void) ftq_ctx_warmup(cpu_ctx_);

    moe_out_lib_ = cx.compile({}, kFtqMoeOutPrelude);
    moe_out_pipe_ = cx.pipeline(moe_out_lib_, "ftq_moe_out");
    res_moe_.resize((size_t) n_layers_);
    layer_is_ftq_.assign((size_t) n_layers_, false);
    for (int l = 0; l < n_layers_; ++l) {
        const std::string pfx = "blk." + std::to_string(l) + ".ffn_";
        const gguf::Tensor* tg = trunk.find(pfx + "gate_exps.weight");
        const gguf::Tensor* tu = trunk.find(pfx + "up_exps.weight");
        const gguf::Tensor* td = trunk.find(pfx + "down_exps.weight");
        const bool any_ftq = (tg && tg->type == 202) || (tu && tu->type == 202) || (td && td->type == 202);
        if (any_ftq) {
            if (!tg || !tu || !td || tg->type != 202 || tu->type != 202 || td->type != 202) {
                err = "strata metal ftq: incomplete FTQ expert triplet at layer " + std::to_string(l);
                return false;
            }
            layer_is_ftq_[(size_t) l] = true;
        }
    }
    return true;
}

bool FtqMetalBridge::decode_blob_f32(const void* blob, uint64_t max_bytes, float* dst,
                                     uint64_t expected_elems, std::string& err) {
    ensure_ftq_abi();
    if (!blob || !dst || max_bytes < 64u) {
        err = "ftq decode_blob_f32: invalid arguments";
        return false;
    }
    ftq_ctx* cpu = nullptr;
    ftq_status st = ftq_ctx_create_cpu(nullptr, &cpu);
    if (st != FTQ_OK) {
        err = std::string("ftq_ctx_create_cpu failed: ") + ftq_strerror(st);
        return false;
    }
    ftq_weight* w = nullptr;
    st = ftq_weight_bind_blob(cpu, ftq_buf_ptr(blob, (size_t) max_bytes),
                              static_cast<const uint8_t*>(blob), 1ull, FTQ_BIND_DEFAULT, &w);
    if (st != FTQ_OK) {
        err = std::string("ftq_weight_bind_blob(decode) failed: ") + ftq_strerror(st);
        ftq_ctx_destroy(cpu);
        return false;
    }
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    st = ftq_weight_get_info(w, &wi);
    if (st != FTQ_OK) {
        err = std::string("ftq_weight_get_info failed: ") + ftq_strerror(st);
        ftq_weight_destroy(w);
        ftq_ctx_destroy(cpu);
        return false;
    }
    const uint64_t ne = (uint64_t) wi.fmt.rows * (uint64_t) wi.fmt.cols;
    if (ne != expected_elems) {
        err = "ftq decode shape mismatch";
        ftq_weight_destroy(w);
        ftq_ctx_destroy(cpu);
        return false;
    }
    ftq_decode_op dop{};
    ftq_decode_op_init(&dop);
    dop.dst_dtype = FTQ_DTYPE_F32;
    dop.flags = FTQ_DECODE_DEFAULT;
    dop.dst = ftq_buf_ptr(dst, (size_t) expected_elems * sizeof(float));
    dop.dst_row_stride_bytes = (uint64_t) wi.fmt.cols * sizeof(float);

    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 0u, ftq_buf_null());
    st = ftq_decode(cpu, &cmd, w, &dop);
    ftq_weight_destroy(w);
    ftq_ctx_destroy(cpu);
    if (st != FTQ_OK) {
        err = std::string("ftq_decode(f32) failed: ") + ftq_strerror(st);
        return false;
    }
    return true;
}

bool FtqMetalBridge::bind_host_embedding(const void* data, uint64_t bytes,
                                         uint32_t expected_rows, uint32_t expected_cols, std::string& err) {
    if (!cpu_ctx_) {
        err = "ftq cpu context not initialized";
        return false;
    }
    if (emb_host_w_) {
        ftq_weight_destroy(emb_host_w_);
        emb_host_w_ = nullptr;
        emb_cols_ = 0u;
    }
    ftq_status st = ftq_weight_bind_blob(cpu_ctx_, ftq_buf_ptr(data, (size_t) bytes),
                                         static_cast<const uint8_t*>(data), 1ull, FTQ_BIND_DEFAULT, &emb_host_w_);
    if (st != FTQ_OK) {
        err = std::string("ftq_weight_bind_blob(token_embd) failed: ") + ftq_strerror(st);
        return false;
    }
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    st = ftq_weight_get_info(emb_host_w_, &wi);
    if (st != FTQ_OK || wi.fmt.rows != expected_rows || wi.fmt.cols != expected_cols) {
        ftq_weight_destroy(emb_host_w_);
        emb_host_w_ = nullptr;
        err = "ftq token_embd internal dims mismatch";
        return false;
    }
    emb_cols_ = wi.fmt.cols;
    return true;
}

bool FtqMetalBridge::embed_rows(const int32_t* ids, int n, float* dst, std::string& err) const {
    if (!cpu_ctx_ || !emb_host_w_) {
        err = "ftq host embedding not initialized";
        return false;
    }
    if (n <= 0) return true;
    ftq_get_rows_op gop{};
    ftq_get_rows_op_init(&gop);
    gop.n_rows = (uint32_t) n;
    gop.dst_dtype = FTQ_DTYPE_F32;
    gop.flags = FTQ_GET_ROWS_DEFAULT;
    gop.row_ids = ftq_buf_ptr(ids, (size_t) n * sizeof(int32_t));
    gop.dst = ftq_buf_ptr(dst, (size_t) n * (size_t) emb_cols_ * sizeof(float));
    gop.dst_row_stride_bytes = (uint64_t) emb_cols_ * sizeof(float);

    const ftq_cmd cmd = ftq_cmd_cpu(nullptr, nullptr, 0u, ftq_buf_null());
    const ftq_status st = ftq_get_rows(cpu_ctx_, &cmd, emb_host_w_, &gop);
    if (st != FTQ_OK) {
        err = std::string("ftq_get_rows failed: ") + ftq_strerror(st);
        return false;
    }
    return true;
}

bool FtqMetalBridge::embed_rows(const int64_t* ids, int n, float* dst, std::string& err) const {
    std::vector<int32_t> i32((size_t) n);
    for (int i = 0; i < n; ++i) i32[(size_t) i] = (int32_t) ids[i];
    return embed_rows(i32.data(), n, dst, err);
}

bool FtqMetalBridge::init_streaming_moe(const ExpertStream& st, std::string& err) {
    if (stream_moe_ready_) return true;
    bool any_ftq_layer = false;
    for (bool f : layer_is_ftq_) {
        if (f) {
            any_ftq_layer = true;
            break;
        }
    }
    if (!any_ftq_layer) return true;
    if (st.n_chunks() != 1) {
        err = "strata metal ftq: streaming arena spans " + std::to_string(st.n_chunks()) +
              " chunks; dynamic FTQ MoE tables require 1 chunk (increase STRATA_METAL_ARENA_CHUNK_GB)";
        return false;
    }
    const int n_slots = st.n_slots();
    const mtl::Buffer& arena_buf = st.chunk(0);
    dyn_moe_.resize((size_t) n_layers_);

    uint8_t hdr[64];
    const ftq_buf chunk_buf = ftq_buf_mtl(arena_buf.handle, 0ull, arena_buf.bytes);

    for (int l = 0; l < n_layers_; ++l) {
        if (!layer_is_ftq_[(size_t) l]) continue;
        MoeBundle& tr = dyn_moe_[(size_t) l];
        tr.up_in_slot = st.up_in_slot(l);
        tr.down_in_slot = st.down_in_slot(l);
        tr.gate_bytes = st.slice_bytes(l, 0);
        tr.up_bytes = st.slice_bytes(l, 1);
        tr.down_bytes = st.slice_bytes(l, 2);

        const uint64_t slice_b[3] = {tr.gate_bytes, tr.up_bytes, tr.down_bytes};
        ftq_moe_class_desc cls_role[3]{};
        for (int k = 0; k < 3; ++k) {
            if (slice_b[k] < 64u) {
                err = "strata metal ftq: invalid streaming slice size at layer " + std::to_string(l);
                return false;
            }
            for (int e = 0; e < n_experts_; ++e) {
                if (!st.read(hdr, sizeof(hdr), st.slice_offset(l, e, k))) {
                    err = "strata metal ftq: failed to read expert header for streaming layer " + std::to_string(l);
                    return false;
                }
                ftq_blob_layout s_lay{};
                ftq_moe_class_desc s_cls{};
                const ftq_status s0 = ftq_blob_parse_header_bounded(hdr, slice_b[k], &s_lay);
                const ftq_status s1 = (s0 == FTQ_OK) ? ftq_moe_class_desc_from_header(hdr, &s_cls) : s0;
                if (s0 != FTQ_OK || s1 != FTQ_OK || s_lay.blob_bytes != slice_b[k] || s_cls.flags != 0u) {
                    err = "strata metal ftq: invalid or non-uniform streaming FTQ expert header at layer " +
                          std::to_string(l) + " expert " + std::to_string(e) + " role " + std::to_string(k);
                    return false;
                }
                if (e == 0) cls_role[k] = s_cls;
                else if (!ftq_moe_class_equal(&cls_role[k], &s_cls)) {
                    err = "strata metal ftq: format class mismatch at layer " + std::to_string(l) +
                          " expert " + std::to_string(e) + " role " + std::to_string(k);
                    return false;
                }
            }
        }
        if (tr.gate_bytes != tr.up_bytes || !ftq_moe_class_equal(&cls_role[0], &cls_role[1])) {
            err = "strata metal ftq: streaming layer " + std::to_string(l) + " gate/up format class mismatch";
            return false;
        }

        ftq_moe_part_desc parts[3]{};
        for (int k = 0; k < 3; ++k) {
            ftq_moe_part_desc_init(&parts[k]);
            parts[k].cls = cls_role[k];
        }
        ftq_moe_table_desc td{};
        ftq_moe_table_desc_init(&td);
        td.mode = FTQ_MOE_TABLE_DYNAMIC;
        td.n_slots = (uint32_t) n_slots;
        td.n_parts = 3u;
        td.n_chunks = 1u;
        td.chunks = &chunk_buf;
        td.parts = parts;

        const ftq_status s2 = ftq_moe_table_create(ctx_, &td, &tr.tbl);
        if (s2 != FTQ_OK) {
            err = std::string("ftq_moe_table_create(dynamic 3-part) failed: ") + ftq_strerror(s2);
            return false;
        }
    }

    ftq_smap_ = cx_->alloc((size_t) n_layers_ * kSlotStride * sizeof(int32_t));
    int32_t* smap_ptr = ftq_smap_.as<int32_t>();
    std::fill(smap_ptr, smap_ptr + (size_t) n_layers_ * kSlotStride, -1);
    slot_owner_.assign((size_t) n_slots, SlotOwner{-1, -1});
    stream_moe_ready_ = true;
    return true;
}

void FtqMetalBridge::sync_streaming_layer(int l, const ExpertStream& st, const int32_t* routed_ids, int n_routed) {
    if (!stream_moe_ready_ || l < 0 || l >= n_layers_ ||
        !layer_is_ftq_[(size_t) l] || !dyn_moe_[(size_t) l].valid()) {
        return;
    }
    int32_t* smap_ptr = ftq_smap_.as<int32_t>();
    MoeBundle& tr = dyn_moe_[(size_t) l];

    for (int i = 0; i < n_routed; ++i) {
        const int e = routed_ids[i];
        if (e < 0 || e >= n_experts_) continue;
        const int s = st.slot_of(l, e);
        if (s < 0) {
            smap_ptr[(size_t) l * kSlotStride + (size_t) e] = -1;
            std::fprintf(stderr, "strata metal ftq: streaming layer %d missing slot for routed expert %d\n", l, e);
            std::exit(5);
        }
        SlotOwner& own = slot_owner_[(size_t) s];
        if (own.layer == l && own.expert == e && smap_ptr[(size_t) l * kSlotStride + (size_t) e] == s) {
            continue;
        }
        if (own.layer >= 0 && own.expert >= 0) {
            const size_t old_key = (size_t) own.layer * kSlotStride + (size_t) own.expert;
            if (smap_ptr[old_key] == s) smap_ptr[old_key] = -1;
            if (own.layer != l) {
                ftq_slot_update_report rep{};
                ftq_slot_update_report_init(&rep);
                const ftq_status ev_st = ftq_moe_table_evict_slot(
                    dyn_moe_[(size_t) own.layer].tbl, (uint32_t) s, ++slot_gen_, &rep);
                if (ev_st != FTQ_OK || rep.slot_quarantined) {
                    const ftq_status pst = (rep.failed_part_index < FTQ_MAX_BUNDLE_PARTS)
                                               ? rep.part_status[rep.failed_part_index]
                                               : ev_st;
                    std::fprintf(stderr,
                                 "strata metal ftq: ftq_moe_table_evict_slot(layer=%d slot=%d) failed: %s "
                                 "(quarantined=%u part=%u part_st=%s)\n",
                                 own.layer, s, ftq_strerror(ev_st), rep.slot_quarantined,
                                 rep.failed_part_index, ftq_strerror(pst));
                    std::exit(5);
                }
            }
        }
        const uint8_t* h = st.slot_host(s);
        const uint64_t off = st.slot_byte_offset(s);

        ftq_slot_part_span ups[3]{};
        for (int k = 0; k < 3; ++k) ftq_slot_part_span_init(&ups[k]);
        ups[0].chunk_index = 0u;
        ups[0].byte_offset = off;
        ups[0].max_blob_bytes = tr.gate_bytes;
        ups[0].hdr64 = h;
        ups[1].chunk_index = 0u;
        ups[1].byte_offset = off + tr.up_in_slot;
        ups[1].max_blob_bytes = tr.up_bytes;
        ups[1].hdr64 = h + tr.up_in_slot;
        ups[2].chunk_index = 0u;
        ups[2].byte_offset = off + tr.down_in_slot;
        ups[2].max_blob_bytes = tr.down_bytes;
        ups[2].hdr64 = h + tr.down_in_slot;

        ftq_slot_update_report rep{};
        ftq_slot_update_report_init(&rep);
        const ftq_status up_st = ftq_moe_table_update_slot(tr.tbl, (uint32_t) s, ++slot_gen_, ups, 3u, &rep);
        if (up_st != FTQ_OK || rep.slot_quarantined) {
            const ftq_status pst = (rep.failed_part_index < FTQ_MAX_BUNDLE_PARTS)
                                       ? rep.part_status[rep.failed_part_index]
                                       : up_st;
            std::fprintf(stderr,
                         "strata metal ftq: ftq_moe_table_update_slot(layer=%d slot=%d) failed: %s "
                         "(quarantined=%u part=%u part_st=%s)\n",
                         l, s, ftq_strerror(up_st), rep.slot_quarantined,
                         rep.failed_part_index, ftq_strerror(pst));
            std::exit(5);
        }

        own = SlotOwner{(int16_t) l, (int16_t) e};
        smap_ptr[(size_t) l * kSlotStride + (size_t) e] = (int32_t) s;
    }
}

bool FtqMetalBridge::init_mtp(mtl::Context& cx, const gguf::File& fm, const mtl::Buffer& Wm,
                              const gguf::File* main_f, const mtl::Buffer* main_W, const ExpertStream* st,
                              const std::string& mtp_src_path, const std::string& mtp_layer_prefix,
                              int mtp_n_experts, std::string& err) {
    destroy_bundle_raw(mtp_moe_.tbl);
    if (mtp_buf_.handle) cx.free(mtp_buf_);

    mtp_n_experts_ = mtp_n_experts;
    const gguf::Tensor* fg = fm.find("mtp.layers.0.mlp.experts.gate_proj");
    const gguf::Tensor* fu = fm.find("mtp.layers.0.mlp.experts.up_proj");
    const gguf::Tensor* fd = fm.find("mtp.layers.0.mlp.experts.down_proj");
    const bool any_ftq = (fg && fg->type == 202) || (fu && fu->type == 202) || (fd && fd->type == 202);
    if (any_ftq) {
        if (!fg || !fu || !fd || fg->type != 202 || fu->type != 202 || fd->type != 202) {
            err = "strata metal ftq: incomplete MTP expert triplet in Metal GGUF";
            return false;
        }
        mtp_moe_.tbl = create_resident_table3(ctx_, (uint32_t) mtp_n_experts, *fg, *fu, *fd, Wm);
        return true;
    }
    if (mtp_src_path.empty()) {
        err = "strata metal ftq: MTP has neither embedded FTQ experts nor qwen4exp.ftq_mtp_source";
        return false;
    }

    std::string resolved_src = mtp_src_path;
    if (!file_exists(resolved_src)) {
        const std::string base = path_basename(mtp_src_path);
        const std::string cand_fm = path_dirname(fm.path) + "/" + mtp_src_path;
        const std::string cand_fm_base = path_dirname(fm.path) + "/" + base;
        if (file_exists(cand_fm)) resolved_src = cand_fm;
        else if (file_exists(cand_fm_base)) resolved_src = cand_fm_base;
        else if (main_f) {
            const std::string cand_main = path_dirname(main_f->path) + "/" + base;
            if (same_file_identity(main_f->path, cand_main) || file_exists(cand_main)) resolved_src = cand_main;
        }
    }
    const bool matches_main = main_f && same_file_identity(main_f->path, resolved_src);
    const gguf::File* sf = matches_main ? main_f : nullptr;
    gguf::File ext_file;
    if (!sf) {
        if (!ext_file.open(resolved_src, err)) return false;
        sf = &ext_file;
    }

    std::string pfx = mtp_layer_prefix;
    if (pfx.empty()) {
        long best_blk = -1;
        for (const auto& kv : sf->tensors) {
            if (kv.first.rfind("blk.", 0) == 0 && kv.first.ends_with(".ffn_gate_exps.weight")) {
                char* ep = nullptr;
                const long b = std::strtol(kv.first.c_str() + 4, &ep, 10);
                if (ep && std::strcmp(ep, ".ffn_gate_exps.weight") == 0 && b >= n_layers_ && b > best_blk) {
                    best_blk = b;
                }
            }
        }
        pfx = (best_blk >= 0) ? ("blk." + std::to_string(best_blk) + ".")
                              : ("blk." + std::to_string(n_layers_) + ".");
    }
    const gguf::Tensor* sg = sf->find(pfx + "ffn_gate_exps.weight");
    const gguf::Tensor* su = sf->find(pfx + "ffn_up_exps.weight");
    const gguf::Tensor* sd = sf->find(pfx + "ffn_down_exps.weight");
    if (!sg || !su || !sd || sg->type != 202 || su->type != 202 || sd->type != 202) {
        err = "strata metal ftq: MTP source missing FTQ routed experts under prefix " + pfx;
        return false;
    }

    if (!st && main_W && main_W->handle && matches_main) {
        mtp_moe_.tbl = create_resident_table3(ctx_, (uint32_t) mtp_n_experts, *sg, *su, *sd, *main_W);
        return true;
    }

    auto align256 = [](size_t v) { return (v + 255u) / 256u * 256u; };
    const size_t o_g = 0;
    const size_t o_u = align256((size_t) sg->bytes);
    const size_t o_d = o_u + align256((size_t) su->bytes);
    const size_t tot = o_d + align256((size_t) sd->bytes);
    mtp_buf_ = cx.alloc((tot + 4095u) / 4096u * 4096u);
    uint8_t* dst = mtp_buf_.as<uint8_t>();

    if (st && matches_main) {
        if (!st->read(dst + o_g, sg->bytes, sg->offset) ||
            !st->read(dst + o_u, su->bytes, su->offset) ||
            !st->read(dst + o_d, sd->bytes, sd->offset)) {
            err = "strata metal ftq: failed to pread MTP FTQ experts from trunk file";
            return false;
        }
    } else {
        const std::string& open_path = sf->path;
        const int rfd = ::open(open_path.c_str(), O_RDONLY);
        if (rfd < 0) {
            err = "strata metal ftq: cannot open MTP source " + open_path;
            return false;
        }
        const bool ok = read_file_range(rfd, sg->offset, sg->bytes, dst + o_g) &&
                        read_file_range(rfd, su->offset, su->bytes, dst + o_u) &&
                        read_file_range(rfd, sd->offset, sd->bytes, dst + o_d);
        ::close(rfd);
        if (!ok) {
            err = "strata metal ftq: failed reading MTP FTQ experts from " + open_path;
            return false;
        }
    }

    gguf::Tensor tg = *sg, tu = *su, td = *sd;
    tg.offset = o_g;
    tu.offset = o_u;
    td.offset = o_d;
    mtp_moe_.tbl = create_resident_table3(ctx_, (uint32_t) mtp_n_experts, tg, tu, td, mtp_buf_);
    return true;
}

const ftq_weight* FtqMetalBridge::ensure_dense(const gguf::Tensor& t, const mtl::Buffer& W) {
    size_t mb_off = 0, mb_off1 = 0;
    void* mb = mtl::Context::resolve_buffer(W, (size_t) t.offset, mb_off);
    void* mb1 = (t.bytes > 0) ? mtl::Context::resolve_buffer(W, (size_t) (t.offset + t.bytes - 1), mb_off1) : mb;
    if (!mb || mb != mb1) {
        std::fprintf(stderr, "strata metal ftq: dense tensor %s spans multiple MTLBuffers\n", t.name.c_str());
        std::exit(5);
    }
    const DenseKey key{mb, mb_off, t.bytes};
    auto it = dense_cache_.find(key);
    if (it != dense_cache_.end()) return it->second;

    ftq_weight* ten = nullptr;
    const ftq_status st = ftq_weight_bind_blob(
        ctx_, ftq_buf_mtl(mb, mb_off, t.bytes),
        static_cast<const uint8_t*>(W.ptr) + t.offset, 1ull, FTQ_BIND_DEFAULT, &ten);
    if (st != FTQ_OK) fatal_ftq("ftq_weight_bind_blob(dense)", st);
    dense_cache_.emplace(key, ten);
    return ten;
}

FtqMetalBridge::MoeBundle& FtqMetalBridge::ensure_resident_moe(
    int layer, const gguf::Tensor& tg, const gguf::Tensor& tu,
    const gguf::Tensor& td, const mtl::Buffer& W) {
    MoeBundle& tr = res_moe_[(size_t) layer];
    if (tr.valid()) return tr;
    tr.tbl = create_resident_table3(ctx_, (uint32_t) n_experts_, tg, tu, td, W);
    return tr;
}

void FtqMetalBridge::push_gemm_f32(std::vector<mtl::Dispatch>& ds, const gguf::Tensor& t, const mtl::Buffer& W,
                                   const mtl::Buffer& x_buf, size_t x_off, uint32_t n_tok,
                                   const mtl::Buffer& y_buf, size_t y_off, uint64_t y_stride_floats, bool barrier) {
    if (n_tok == 0u) return;
    const ftq_weight* wt = ensure_dense(t, W);
    size_t x_mb_off = 0, y_mb_off = 0;
    void* x_mb = mtl::Context::resolve_buffer(x_buf, x_off, x_mb_off);
    void* y_mb = mtl::Context::resolve_buffer(y_buf, y_off, y_mb_off);
    const uint64_t n_in = (uint64_t) t.shape[0];
    const uint64_t n_out = (t.shape.size() > 1) ? (uint64_t) t.shape[1] : 1ull;
    const uint64_t eff_y_stride_floats = (y_stride_floats > 0u) ? y_stride_floats : n_out;
    const uint64_t x_stride_bytes = n_in * sizeof(float);
    const uint64_t y_stride_bytes = eff_y_stride_floats * sizeof(float);
    const uint64_t x_span_bytes = (uint64_t) n_tok * x_stride_bytes;
    const uint64_t y_span_bytes = ((uint64_t) (n_tok - 1u) * eff_y_stride_floats + n_out) * sizeof(float);

    ftq_ctx* ctx = ctx_;
    const uint32_t pflags = prec_flags_for(parse_ftq_gemm_mode(), is_sensitive_tensor_name(t.name));

    mtl::Dispatch d;
    d.barrier = barrier;
    d.custom_encode = [=](void* cb, void* enc, bool concurrent) {
        const ftq_cmd cmd = ftq_cmd_metal(cb, enc, ftq_buf_null(),
                                          concurrent ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);
        ftq_linear_op lop{};
        ftq_linear_op_init(&lop);
        lop.batch = n_tok;
        lop.x_dtype = FTQ_DTYPE_F32;
        lop.y_dtype = FTQ_DTYPE_F32;
        lop.prec_flags = pflags;
        lop.x = ftq_buf_mtl(x_mb, x_mb_off, x_span_bytes);
        lop.y = ftq_buf_mtl(y_mb, y_mb_off, y_span_bytes);
        lop.x_row_stride_bytes = x_stride_bytes;
        lop.y_row_stride_bytes = y_stride_bytes;
        const ftq_status st = ftq_linear(ctx, &cmd, wt, &lop);
        if (st != FTQ_OK) fatal_ftq("ftq_linear(metal)", st);
    };
    ds.push_back(std::move(d));
}

void FtqMetalBridge::push_decode_f16(std::vector<mtl::Dispatch>& ds, const gguf::Tensor& t, const mtl::Buffer& W,
                                     const mtl::Buffer& out_buf, size_t out_off, bool barrier) {
    const ftq_weight* wt = ensure_dense(t, W);
    size_t o_mb_off = 0;
    void* o_mb = mtl::Context::resolve_buffer(out_buf, out_off, o_mb_off);
    const uint64_t n_in = (uint64_t) t.shape[0];
    const uint64_t n_out = (t.shape.size() > 1) ? (uint64_t) t.shape[1] : 1ull;
    const uint64_t out_stride_bytes = n_in * sizeof(uint16_t);
    const uint64_t out_span_bytes = n_out * out_stride_bytes;
    ftq_ctx* ctx = ctx_;

    mtl::Dispatch d;
    d.barrier = barrier;
    d.custom_encode = [=](void* cb, void* enc, bool concurrent) {
        const ftq_cmd cmd = ftq_cmd_metal(cb, enc, ftq_buf_null(),
                                          concurrent ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);
        ftq_decode_op dop{};
        ftq_decode_op_init(&dop);
        dop.dst_dtype = FTQ_DTYPE_F16;
        dop.flags = FTQ_DECODE_DEFAULT;
        dop.dst = ftq_buf_mtl(o_mb, o_mb_off, out_span_bytes);
        dop.dst_row_stride_bytes = out_stride_bytes;
        const ftq_status st = ftq_decode(ctx, &cmd, wt, &dop);
        if (st != FTQ_OK) fatal_ftq("ftq_decode(metal f16)", st);
    };
    ds.push_back(std::move(d));
}

void FtqMetalBridge::push_moe_routed(std::vector<mtl::Dispatch>& ds, int layer, const gguf::Tensor& tg,
                                     const gguf::Tensor& tu, const gguf::Tensor& td, const mtl::Buffer& W,
                                     bool streaming, const mtl::Buffer& ids_buf, const mtl::Buffer& wts_buf,
                                     const mtl::Buffer& x_buf, size_t x_off, const mtl::Buffer& h_tmp_buf,
                                     const mtl::Buffer& yr_buf, uint32_t n_tok, bool is_mtp) {
    if (n_tok == 0u) return;
    MoeBundle& tr = is_mtp ? mtp_moe_
                           : (streaming ? dyn_moe_[(size_t) layer] : ensure_resident_moe(layer, tg, tu, td, W));

    size_t ids_off = 0, wts_off = 0, x_mb_off = 0, h_off = 0, yr_off = 0, smap_off = 0;
    void* ids_mb = mtl::Context::resolve_buffer(ids_buf, 0, ids_off);
    void* wts_mb = mtl::Context::resolve_buffer(wts_buf, 0, wts_off);
    void* x_mb = mtl::Context::resolve_buffer(x_buf, x_off, x_mb_off);
    void* h_mb = mtl::Context::resolve_buffer(h_tmp_buf, 0, h_off);
    void* yr_mb = mtl::Context::resolve_buffer(yr_buf, 0, yr_off);
    void* smap_mb = (streaming && !is_mtp)
                        ? mtl::Context::resolve_buffer(ftq_smap_, (size_t) layer * kSlotStride * sizeof(int32_t), smap_off)
                        : nullptr;
    const uint32_t n_logical = (streaming && !is_mtp) ? (uint32_t) n_experts_ : 0u;
    const uint32_t pflags = prec_flags_;
    const uint32_t top_k = (uint32_t) top_k_;
    const uint64_t ids_bytes = (uint64_t) n_tok * top_k * sizeof(int32_t);
    const uint64_t wts_bytes = (uint64_t) n_tok * top_k * sizeof(float);
    const uint64_t x_bytes = (uint64_t) n_tok * (uint64_t) n_embd_ * sizeof(float);
    const uint64_t h_bytes = (uint64_t) n_tok * top_k * (uint64_t) n_ff_ * sizeof(float);
    const uint64_t y_bytes = (uint64_t) n_tok * (uint64_t) n_embd_ * sizeof(float);
    const uint64_t smap_bytes = (uint64_t) n_logical * sizeof(int32_t);

    ftq_ctx* ctx = ctx_;
    ftq_moe_table* tbl = tr.tbl;

    {
        ftq_epilogue epi{};
        ftq_epilogue_init(&epi);
        epi.glu_op = FTQ_GLU_SWIGLU;
        epi.bias_kind = FTQ_BIAS_NONE;
        epi.gate_proj = ftq_proj(tbl, 0u);

        ftq_moe_routed_op op{};
        ftq_moe_routed_op_init(&op);
        op.n_tokens = n_tok;
        op.top_k = top_k;
        op.n_x_slots = 1u;
        op.n_logical_experts = n_logical;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.prec_flags = pflags;
        op.output_mode = FTQ_MOE_OUT_SLOTS;
        op.flags = FTQ_MOE_DEFAULT;
        op.ids = ftq_buf_mtl(ids_mb, ids_off, ids_bytes);
        if (smap_mb) op.expert_to_slot = ftq_buf_mtl(smap_mb, smap_off, smap_bytes);
        op.x = ftq_buf_mtl(x_mb, x_mb_off, x_bytes);
        op.y = ftq_buf_mtl(h_mb, h_off, h_bytes);

        const ftq_projection up_proj = ftq_proj(tbl, 1u);
        mtl::Dispatch d;
        d.barrier = true;
        d.custom_encode = [=](void* cb, void* enc, bool concurrent) {
            ftq_epilogue epi_local = epi;
            ftq_moe_routed_op op_local = op;
            op_local.epilogue = &epi_local;
            const ftq_cmd cmd = ftq_cmd_metal(cb, enc, ftq_buf_null(),
                                              concurrent ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);
            const ftq_status st = ftq_moe_routed(ctx, &cmd, up_proj, &op_local);
            if (st != FTQ_OK) fatal_ftq("ftq_moe_routed(gate_up)", st);
        };
        ds.push_back(std::move(d));
    }

    {
        ftq_moe_routed_op op{};
        ftq_moe_routed_op_init(&op);
        op.n_tokens = n_tok;
        op.top_k = top_k;
        op.n_x_slots = top_k;
        op.n_logical_experts = n_logical;
        op.x_dtype = FTQ_DTYPE_F32;
        op.y_dtype = FTQ_DTYPE_F32;
        op.prec_flags = pflags;
        op.output_mode = FTQ_MOE_OUT_WEIGHTED_REDUCE;
        op.flags = FTQ_MOE_DEFAULT;
        op.ids = ftq_buf_mtl(ids_mb, ids_off, ids_bytes);
        if (smap_mb) op.expert_to_slot = ftq_buf_mtl(smap_mb, smap_off, smap_bytes);
        op.x = ftq_buf_mtl(h_mb, h_off, h_bytes);
        op.probs = ftq_buf_mtl(wts_mb, wts_off, wts_bytes);
        op.residual = ftq_buf_null();
        op.y = ftq_buf_mtl(yr_mb, yr_off, y_bytes);

        const ftq_projection dn_proj = ftq_proj(tbl, 2u);
        mtl::Dispatch d;
        d.barrier = true;
        d.custom_encode = [=](void* cb, void* enc, bool concurrent) {
            const ftq_cmd cmd = ftq_cmd_metal(cb, enc, ftq_buf_null(),
                                              concurrent ? FTQ_CMD_MTL_CONCURRENT : FTQ_CMD_DEFAULT);
            const ftq_status st = ftq_moe_routed(ctx, &cmd, dn_proj, &op);
            if (st != FTQ_OK) fatal_ftq("ftq_moe_routed(down_weighted_reduce)", st);
        };
        ds.push_back(std::move(d));
    }
}

void FtqMetalBridge::push_moe_out(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& yr, const mtl::Buffer& ysh,
                                  const mtl::Buffer& sg, const mtl::Buffer& bo, uint32_t n_tok) {
    FtqMoeOutArgs args{n_tok, (uint32_t) n_embd_};
    mtl::Dispatch d;
    d.barrier = true;
    d.p = &moe_out_pipe_;
    d.args = {mtl::Arg::B(yr), mtl::Arg::B(ysh), mtl::Arg::B(sg), mtl::Arg::B(bo), mtl::Arg::V(args)};
    d.grid[0] = (n_tok * (uint32_t) n_embd_ + 255u) / 256u;
    d.tg[0] = 256u;
    mtl::require_fit(d, "ftq_moe_out");
    ds.push_back(std::move(d));
}

}  // namespace strata::metal_engine
