// src/kernels/cuda/ftq_cuda_bridge.cu - CUDA bridge between Strata and libFTQ (GGML type 202).
#include "strata/kernels/ftq_bridge.hpp"

#if defined(STRATA_HAVE_FTQ) && defined(STRATA_HAVE_FTQ_CUDA)

#include "ftq/ftq_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>
#if defined(_WIN32)
#include <intrin.h>
#endif

static_assert(FTQ_ABI_VERSION == 1u, "Strata CUDA FTQ bridge requires FTQ_ABI_VERSION == 1");

namespace strata::kernels {
namespace {

constexpr int kMaxDevs = 32;
constexpr int kMaxStreamSlots = 8;
constexpr size_t kStreamInitScratchBytes = 2ull << 20;   // 2 MiB per stream slot (16 MiB/device)
constexpr size_t kPrefillMaxGroups = 512ull;

enum class GemmMode { Auto, F32, Fp16, W8A8 };

GemmMode parse_gemm_mode_env() {
    static const GemmMode mode = []() -> GemmMode {
        const char* exact = std::getenv("STRATA_EXACT");
        if (exact && std::strcmp(exact, "1") == 0) return GemmMode::F32;
        const char* v = std::getenv("STRATA_FTQ_GEMM");
        if (!v || !*v || std::strcmp(v, "auto") == 0) return GemmMode::Auto;
        if (std::strcmp(v, "f32") == 0) return GemmMode::F32;
        if (std::strcmp(v, "fp16") == 0) return GemmMode::Fp16;
        if (std::strcmp(v, "w8a8") == 0) return GemmMode::W8A8;
        std::fprintf(stderr, "strata: unknown STRATA_FTQ_GEMM='%s' (expected auto|f32|fp16|w8a8); using auto\n", v);
        return GemmMode::Auto;
    }();
    return mode;
}

uint32_t read_prec_flags(bool sensitive = false) {
    switch (parse_gemm_mode_env()) {
    case GemmMode::F32: return FTQ_PREC_F32;
    case GemmMode::Fp16: return FTQ_PREC_ALLOW_FP16;
    case GemmMode::W8A8: return FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16;
    case GemmMode::Auto:
    default:
        return sensitive ? FTQ_PREC_F32 : (FTQ_PREC_ALLOW_W8A8 | FTQ_PREC_ALLOW_FP16);
    }
}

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

struct CudaDeviceGuard {
    int prev_dev = -1;
    bool restore = false;

    bool enter(int dev, std::string* err = nullptr) {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaSuccess && cur >= 0) {
            prev_dev = cur;
            restore = (cur != dev);
        }
        if (cur != dev && cudaSetDevice(dev) != cudaSuccess) {
            if (err) *err = "ftq cuda: cudaSetDevice failed";
            return false;
        }
        return true;
    }
    ~CudaDeviceGuard() {
        if (restore && prev_dev >= 0) (void) cudaSetDevice(prev_dev);
    }
};

struct StreamScratch {
    bool in_use = false;
    bool frozen = false;
    cudaStream_t stream = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_cap = 0;
    int32_t* d_one_tok = nullptr;

    void* d_moe_ws = nullptr;
    size_t moe_ws_bytes = 0;
    float* d_moe_h = nullptr;
    size_t moe_h_floats = 0;
    bool moe_ws_frozen = false;

    uint32_t* h_moe_status = nullptr;
    uint32_t* d_moe_status = nullptr;

    void** d_pf_ptrs = nullptr;
    int32_t* d_pf_starts = nullptr;
    size_t pf_cap_groups = 0;
    bool pf_frozen = false;
};

inline uint32_t atomic_load_u32_acquire(const volatile uint32_t* p) {
#if defined(_WIN32)
    return (uint32_t) _InterlockedCompareExchange(const_cast<volatile long*>(reinterpret_cast<const volatile long*>(p)), 0L, 0L);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

struct DevState {
    ftq_ctx* ctx = nullptr;
    StreamScratch streams[kMaxStreamSlots];
    size_t prealloc_moe_ws_bytes = 0;
    size_t prealloc_moe_h_floats = 0;
};

struct RegWeight {
    int dev = 0;
    ftq_weight* weight = nullptr;
    bool sensitive = false;
};

struct RegMoeTable {
    int dev = 0;
    ftq_moe_table* table = nullptr;
};

std::mutex g_mu;
DevState g_devs[kMaxDevs];
std::unordered_map<const void*, RegWeight> g_weights;
std::unordered_map<const void*, RegMoeTable> g_moe_tables;

bool get_current_dev(int& out, std::string* err = nullptr) {
    int d = -1;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMaxDevs) {
        if (err) *err = "ftq cuda: cudaGetDevice failed or returned invalid device ordinal";
        return false;
    }
    out = d;
    return true;
}

bool ensure_dev_locked(int dev, DevState*& out, std::string& err) {
    ensure_ftq_abi();
    if (dev < 0 || dev >= kMaxDevs) {
        err = "ftq cuda: invalid device ordinal";
        return false;
    }
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) return false;

    DevState& st = g_devs[dev];
    if (st.ctx == nullptr) {
        ftq_status fst = ftq_ctx_create_cuda(dev, &st.ctx);
        if (fst != FTQ_OK) {
            err = std::string("ftq_ctx_create_cuda: ") + ftq_strerror(fst);
            st.ctx = nullptr;
            return false;
        }
        fst = ftq_ctx_warmup(st.ctx);
        if (fst != FTQ_OK) {
            err = std::string("ftq_ctx_warmup: ") + ftq_strerror(fst);
            ftq_ctx_destroy(st.ctx);
            st.ctx = nullptr;
            return false;
        }
        ftq_ctx_info info{};
        ftq_ctx_info_init(&info);
        fst = ftq_ctx_get_info(st.ctx, &info);
        if (fst != FTQ_OK || (info.caps & FTQ_CAP_GRAPH_CAPTURE_SAFE) == 0u) {
            err = "ftq cuda: device lacks CUDA stream-ordered memory pool for safe graph capture";
            ftq_ctx_destroy(st.ctx);
            st.ctx = nullptr;
            return false;
        }
    }
    for (int i = 0; i < kMaxStreamSlots; ++i) {
        StreamScratch& ss = st.streams[i];
        if (ss.d_scratch == nullptr) {
            if (cudaMalloc(&ss.d_scratch, kStreamInitScratchBytes) != cudaSuccess) {
                err = "ftq cuda: cudaMalloc stream d_scratch failed";
                return false;
            }
            ss.scratch_cap = kStreamInitScratchBytes;
        }
        if (ss.d_one_tok == nullptr) {
            if (cudaMalloc((void**) &ss.d_one_tok, sizeof(int32_t)) != cudaSuccess) {
                err = "ftq cuda: cudaMalloc stream d_one_tok failed";
                return false;
            }
        }
        if (ss.h_moe_status == nullptr) {
            if (cudaHostAlloc((void**) &ss.h_moe_status, sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer((void**) &ss.d_moe_status, ss.h_moe_status, 0) != cudaSuccess) {
                if (ss.h_moe_status) {
                    (void) cudaFreeHost(ss.h_moe_status);
                    ss.h_moe_status = nullptr;
                }
                ss.d_moe_status = nullptr;
                err = "ftq cuda: cudaHostAlloc mapped stream d_moe_status failed";
                return false;
            }
            *ss.h_moe_status = 0u;
        }
        if (ss.d_pf_ptrs == nullptr) {
            if (cudaMalloc((void**) &ss.d_pf_ptrs, kPrefillMaxGroups * sizeof(void*)) != cudaSuccess ||
                cudaMalloc((void**) &ss.d_pf_starts, (kPrefillMaxGroups + 1) * sizeof(int32_t)) != cudaSuccess) {
                if (ss.d_pf_ptrs) {
                    (void) cudaFree(ss.d_pf_ptrs);
                    ss.d_pf_ptrs = nullptr;
                }
                if (ss.d_pf_starts) {
                    (void) cudaFree(ss.d_pf_starts);
                    ss.d_pf_starts = nullptr;
                }
                err = "ftq cuda: cudaMalloc prefill staging failed";
                return false;
            }
            ss.pf_cap_groups = kPrefillMaxGroups;
        }
    }
    out = &st;
    return true;
}

StreamScratch* acquire_stream_slot_locked(DevState& st, cudaStream_t cs, bool capturing) {
    int free_idx = -1;
    for (int i = 0; i < kMaxStreamSlots; ++i) {
        if (st.streams[i].in_use && st.streams[i].stream == cs) {
            if (capturing) st.streams[i].frozen = true;
            return &st.streams[i];
        }
        if (!st.streams[i].in_use && free_idx < 0) free_idx = i;
    }
    if (free_idx >= 0) {
        StreamScratch& ss = st.streams[free_idx];
        ss.in_use = true;
        ss.stream = cs;
        if (capturing) ss.frozen = true;
        return &ss;
    }
    return nullptr;
}

bool stream_is_capturing(cudaStream_t cs) {
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    return cudaStreamIsCapturing(cs, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone;
}

__global__ void write_one_i32_kernel(int32_t* dst, int32_t v) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *dst = v;
}

bool prepare_linear_cmd_locked(DevState& st, cudaStream_t cs, bool capturing,
                               const ftq_weight* wt, const ftq_linear_op& lop,
                               ftq_buf& out_scratch, void*& out_temp_alloc) {
    out_scratch = ftq_buf_null();
    out_temp_alloc = nullptr;

    ftq_op_check_arg chk{};
    ftq_op_check_arg_init(&chk, FTQ_OP_LINEAR);
    chk.weight = wt;
    chk.op_desc = &lop;

    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    if (ftq_op_check(st.ctx, &chk, &req) != FTQ_OK || req.supported == 0u) return false;
    if (capturing && req.capturable == 0u) return false;
    if (req.scratch_bytes == 0ull) return true;

    const size_t need = (size_t) req.scratch_bytes;
    StreamScratch* ss = acquire_stream_slot_locked(st, cs, capturing);
    if (ss != nullptr && need <= ss->scratch_cap) {
        out_scratch = ftq_buf_ptr(ss->d_scratch, ss->scratch_cap);
        return true;
    }
    if (ss != nullptr && !capturing && !ss->frozen) {
        void* grown = nullptr;
        if (cudaMalloc(&grown, need) != cudaSuccess) return false;
        cudaFree(ss->d_scratch);
        ss->d_scratch = grown;
        ss->scratch_cap = need;
        out_scratch = ftq_buf_ptr(grown, need);
        return true;
    }
    if (capturing) return false;
    if (cudaMallocAsync(&out_temp_alloc, need, cs) != cudaSuccess) return false;
    out_scratch = ftq_buf_ptr(out_temp_alloc, need);
    return true;
}

bool ensure_moe_buffers_slot_locked(StreamScratch* ss, size_t need_ws, size_t need_h_floats,
                                    cudaStream_t sync_stream, bool capturing, std::string& err) {
    if (need_ws > ss->moe_ws_bytes) {
        if (capturing || ss->moe_ws_frozen) {
            err = "ftq cuda: MoE workspace growth refused while graph capture is active or workspace is frozen";
            return false;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, need_ws) != cudaSuccess) {
            err = "ftq cuda: cudaMalloc d_moe_ws failed";
            return false;
        }
        if (ss->in_use && ss->d_moe_ws != nullptr && sync_stream != nullptr) {
            (void) cudaStreamSynchronize(sync_stream);
        }
        if (ss->d_moe_ws != nullptr) cudaFree(ss->d_moe_ws);
        ss->d_moe_ws = p;
        ss->moe_ws_bytes = need_ws;
    }
    if (need_h_floats > ss->moe_h_floats) {
        if (capturing || ss->moe_ws_frozen) {
            err = "ftq cuda: MoE scratch d_moe_h growth refused while graph capture is active or frozen";
            return false;
        }
        float* h = nullptr;
        if (cudaMalloc((void**) &h, need_h_floats * sizeof(float)) != cudaSuccess) {
            err = "ftq cuda: cudaMalloc d_moe_h failed";
            return false;
        }
        if (ss->in_use && ss->d_moe_h != nullptr && sync_stream != nullptr) {
            (void) cudaStreamSynchronize(sync_stream);
        }
        if (ss->d_moe_h != nullptr) cudaFree(ss->d_moe_h);
        ss->d_moe_h = h;
        ss->moe_h_floats = need_h_floats;
    }
    if (capturing) ss->moe_ws_frozen = true;
    return true;
}

bool ensure_moe_buffers_all_locked(DevState* st, size_t need_ws, size_t need_h_floats, std::string& err) {
    st->prealloc_moe_ws_bytes = (std::max)(st->prealloc_moe_ws_bytes, need_ws);
    st->prealloc_moe_h_floats = (std::max)(st->prealloc_moe_h_floats, need_h_floats);
    int n_ready = 0;
    for (int i = 0; i < kMaxStreamSlots; ++i) {
        StreamScratch& ss = st->streams[i];
        if (ss.moe_ws_frozen) {
            if (ss.moe_ws_bytes >= st->prealloc_moe_ws_bytes && ss.moe_h_floats >= st->prealloc_moe_h_floats) {
                ++n_ready;
            }
            continue;
        }
        if (!ensure_moe_buffers_slot_locked(&ss, st->prealloc_moe_ws_bytes, st->prealloc_moe_h_floats,
                                            ss.in_use ? ss.stream : nullptr, false, err)) {
            return false;
        }
        ++n_ready;
    }
    if (n_ready == 0) {
        err = "ftq cuda: all stream slots are frozen below required MoE workspace capacity";
        return false;
    }
    return true;
}

bool check_grouped_op_scratch(ftq_ctx* ctx, const ftq_moe_grouped_op& op,
                              size_t& out_ws, bool capturing, std::string& err) {
    ftq_op_check_arg chk{};
    ftq_op_check_arg_init(&chk, FTQ_OP_MOE_GROUPED);
    chk.op_desc = &op;

    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    const ftq_status st = ftq_op_check(ctx, &chk, &req);
    if (st != FTQ_OK || req.supported == 0u) {
        err = std::string("ftq_op_check(MOE_GROUPED): ") +
              ftq_strerror(st != FTQ_OK ? st : req.reject_reason);
        return false;
    }
    if (capturing && req.capturable == 0u) {
        err = "ftq cuda: grouped MoE op is not capturable";
        return false;
    }
    out_ws = (size_t) req.scratch_bytes;
    return true;
}

bool check_routed_op_scratch(ftq_ctx* ctx, ftq_projection proj, const ftq_moe_routed_op& op,
                             size_t& out_ws, bool capturing, std::string& err) {
    ftq_op_check_arg chk{};
    ftq_op_check_arg_init(&chk, FTQ_OP_MOE_ROUTED);
    chk.moe_proj = proj;
    chk.op_desc = &op;

    ftq_op_requirements req{};
    ftq_op_requirements_init(&req);
    const ftq_status st = ftq_op_check(ctx, &chk, &req);
    if (st != FTQ_OK || req.supported == 0u) {
        err = std::string("ftq_op_check(MOE_ROUTED): ") +
              ftq_strerror(st != FTQ_OK ? st : req.reject_reason);
        return false;
    }
    if (capturing && req.capturable == 0u) {
        err = "ftq cuda: routed MoE op is not capturable";
        return false;
    }
    out_ws = (size_t) req.scratch_bytes;
    return true;
}

}  // namespace

bool ftq_cuda_init_device(int dev, std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    DevState* st = nullptr;
    return ensure_dev_locked(dev, st, err);
}

bool ftq_cuda_ensure_grouped_workspace(int dev, int64_t cap_groups, int64_t cap_entries,
                                       int64_t x_rows, const uint8_t gu_hdr64[64],
                                       const uint8_t d_hdr64[64], std::string& err) {
    std::lock_guard<std::mutex> lk(g_mu);
    DevState* st = nullptr;
    if (!ensure_dev_locked(dev, st, err)) return false;
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) return false;

    ftq_epilogue epi{};
    ftq_epilogue_init(&epi);
    epi.glu_op = FTQ_GLU_SWIGLU;
    epi.bias_kind = FTQ_BIAS_NONE;

    ftq_moe_grouped_op op_gu{}, op_dn{};
    ftq_moe_grouped_op_init(&op_gu);
    ftq_moe_grouped_op_init(&op_dn);
    const uint32_t pflags = read_prec_flags(false);
    if (ftq_moe_class_desc_from_header(gu_hdr64, &op_gu.weight_class) != FTQ_OK ||
        ftq_moe_class_desc_from_header(d_hdr64, &op_dn.weight_class) != FTQ_OK) {
        err = "ftq_moe_class_desc_from_header failed";
        return false;
    }
    op_gu.max_groups = (uint32_t) cap_groups;
    op_gu.max_entries = (uint32_t) cap_entries;
    op_gu.x_rows = (uint32_t) x_rows;
    op_gu.y_rows = (uint32_t) cap_entries;
    op_gu.x_dtype = FTQ_DTYPE_F32;
    op_gu.y_dtype = FTQ_DTYPE_F32;
    op_gu.prec_flags = pflags;
    op_gu.flags = FTQ_MOE_DEFAULT;
    op_gu.epilogue = &epi;

    op_dn.max_groups = (uint32_t) cap_groups;
    op_dn.max_entries = (uint32_t) cap_entries;
    op_dn.x_rows = (uint32_t) cap_entries;
    op_dn.y_rows = (uint32_t) cap_entries;
    op_dn.x_dtype = FTQ_DTYPE_F32;
    op_dn.y_dtype = FTQ_DTYPE_F32;
    op_dn.prec_flags = pflags;
    op_dn.flags = FTQ_MOE_DEFAULT;

    size_t ws_gu = 0, ws_dn = 0;
    if (!check_grouped_op_scratch(st->ctx, op_gu, ws_gu, false, err) ||
        !check_grouped_op_scratch(st->ctx, op_dn, ws_dn, false, err)) {
        return false;
    }
    const size_t need_ws = (std::max)(ws_gu, ws_dn);
    const size_t need_h = (size_t) cap_entries * (size_t) op_gu.weight_class.rows;
    return ensure_moe_buffers_all_locked(st, need_ws, need_h, err);
}

bool ftq_cuda_register_moe_table(const void* d_experts, int64_t n_experts, uint64_t stride_bytes,
                                 size_t up_off, size_t down_off,
                                 const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64],
                                 std::string& err) {
    if (d_experts == nullptr || n_experts <= 0 || stride_bytes < 192u ||
        gu_hdr64 == nullptr || d_hdr64 == nullptr) {
        err = "ftq_cuda_register_moe_table: invalid argument";
        return false;
    }
    int dev = -1;
    if (!get_current_dev(dev, &err)) return false;

    std::lock_guard<std::mutex> lk(g_mu);
    DevState* st = nullptr;
    if (!ensure_dev_locked(dev, st, err)) return false;
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) return false;

    auto it = g_moe_tables.find(d_experts);
    if (it != g_moe_tables.end()) {
        ftq_moe_table_destroy(it->second.table);
        g_moe_tables.erase(it);
    }

    const uint32_t n_slots = (uint32_t) n_experts;
    const uint64_t total_bytes = (uint64_t) n_slots * stride_bytes;
    std::vector<uint8_t> hdrs((size_t) 3u * (size_t) n_slots * 64u);
    for (uint32_t s = 0; s < n_slots; ++s) {
        std::memcpy(hdrs.data() + ((size_t) 0u * n_slots + s) * 64u, gu_hdr64, 64u);
        std::memcpy(hdrs.data() + ((size_t) 1u * n_slots + s) * 64u, gu_hdr64, 64u);
        std::memcpy(hdrs.data() + ((size_t) 2u * n_slots + s) * 64u, d_hdr64, 64u);
    }

    ftq_moe_part_desc parts[3]{};
    const uint64_t part_offs[3] = {0ull, (uint64_t) up_off, (uint64_t) down_off};
    for (int p = 0; p < 3; ++p) {
        ftq_moe_part_desc_init(&parts[p]);
        parts[p].base = ftq_buf_ptr(d_experts, total_bytes);
        parts[p].offset = part_offs[p];
        parts[p].stride_bytes = stride_bytes;
    }

    ftq_moe_table_desc td{};
    ftq_moe_table_desc_init(&td);
    td.mode = FTQ_MOE_TABLE_STATIC;
    td.n_slots = n_slots;
    td.n_parts = 3u;
    td.parts = parts;
    td.host_headers64 = hdrs.data();

    ftq_moe_table* tbl = nullptr;
    const ftq_status fst = ftq_moe_table_create(st->ctx, &td, &tbl);
    if (fst != FTQ_OK || tbl == nullptr) {
        err = std::string("ftq_moe_table_create: ") + ftq_strerror(fst);
        return false;
    }
    g_moe_tables.emplace(d_experts, RegMoeTable{dev, tbl});
    return true;
}

void ftq_cuda_unregister_moe_table(const void* d_experts) {
    if (d_experts == nullptr) return;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_moe_tables.find(d_experts);
    if (it != g_moe_tables.end()) {
        CudaDeviceGuard dguard;
        (void) dguard.enter(it->second.dev);
        ftq_moe_table_destroy(it->second.table);
        g_moe_tables.erase(it);
    }
}

bool ftq_cuda_ensure_routed_workspace(int dev, const void* d_experts,
                                      int64_t cap_tokens, int64_t top_k,
                                      int64_t n_embd, int64_t n_ff,
                                      std::string& err) {
    if (cap_tokens <= 0 || top_k <= 0) return true;
    std::lock_guard<std::mutex> lk(g_mu);
    DevState* st = nullptr;
    if (!ensure_dev_locked(dev, st, err)) return false;
    auto it = g_moe_tables.find(d_experts);
    if (it == g_moe_tables.end() || it->second.table == nullptr) {
        err = "ftq_cuda_ensure_routed_workspace: unregistered MoE table";
        return false;
    }
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) return false;

    ftq_moe_table* tbl = it->second.table;
    const uint32_t pflags = read_prec_flags(false);

    ftq_epilogue epi{};
    ftq_epilogue_init(&epi);
    epi.glu_op = FTQ_GLU_SWIGLU;
    epi.bias_kind = FTQ_BIAS_NONE;
    epi.gate_proj = ftq_proj(tbl, 0u);

    ftq_moe_routed_op op_gu{}, op_dn{};
    ftq_moe_routed_op_init(&op_gu);
    op_gu.n_tokens = (uint32_t) cap_tokens;
    op_gu.top_k = (uint32_t) top_k;
    op_gu.n_x_slots = 1u;
    op_gu.x_dtype = FTQ_DTYPE_F32;
    op_gu.y_dtype = FTQ_DTYPE_F32;
    op_gu.prec_flags = pflags;
    op_gu.output_mode = FTQ_MOE_OUT_SLOTS;
    op_gu.flags = FTQ_MOE_DEFAULT;
    op_gu.epilogue = &epi;

    ftq_moe_routed_op_init(&op_dn);
    op_dn.n_tokens = (uint32_t) cap_tokens;
    op_dn.top_k = (uint32_t) top_k;
    op_dn.n_x_slots = (uint32_t) top_k;
    op_dn.x_dtype = FTQ_DTYPE_F32;
    op_dn.y_dtype = FTQ_DTYPE_F32;
    op_dn.prec_flags = pflags;
    op_dn.output_mode = FTQ_MOE_OUT_SLOTS;
    op_dn.flags = FTQ_MOE_DEFAULT;

    (void) n_embd;
    size_t ws_gu = 0, ws_dn = 0;
    if (!check_routed_op_scratch(st->ctx, ftq_proj(tbl, 1u), op_gu, ws_gu, false, err) ||
        !check_routed_op_scratch(st->ctx, ftq_proj(tbl, 2u), op_dn, ws_dn, false, err)) {
        return false;
    }
    const size_t need_ws = (std::max)(ws_gu, ws_dn);
    const size_t need_h = (size_t) cap_tokens * (size_t) top_k * (size_t) n_ff;
    return ensure_moe_buffers_all_locked(st, need_ws, need_h, err);
}

bool ftq_cuda_moe_routed_slots(const void* d_experts, const int32_t* d_ids,
                               int64_t n_tokens, int64_t top_k,
                               int64_t n_embd, int64_t n_ff,
                               const float* x_f32, float* out_slots, void* stream) {
    if (n_tokens <= 0 || top_k <= 0) return true;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    int dev = -1;
    ftq_ctx* ctx = nullptr;
    ftq_moe_table* tbl = nullptr;
    void* d_ws = nullptr;
    size_t ws_bytes = 0;
    float* d_h = nullptr;
    void* temp_ws = nullptr;
    float* temp_h = nullptr;
    std::string err;

    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_moe_tables.find(d_experts);
        if (it == g_moe_tables.end() || it->second.table == nullptr) return false;
        dev = it->second.dev;
        tbl = it->second.table;
        DevState& st = g_devs[dev];
        if (st.ctx == nullptr) return false;
        CudaDeviceGuard dguard;
        if (!dguard.enter(dev, &err)) return false;

        const uint32_t pflags = read_prec_flags(false);
        ftq_epilogue epi{};
        ftq_epilogue_init(&epi);
        epi.glu_op = FTQ_GLU_SWIGLU;
        epi.bias_kind = FTQ_BIAS_NONE;
        epi.gate_proj = ftq_proj(tbl, 0u);

        ftq_moe_routed_op chk_gu{}, chk_dn{};
        ftq_moe_routed_op_init(&chk_gu);
        chk_gu.n_tokens = (uint32_t) n_tokens;
        chk_gu.top_k = (uint32_t) top_k;
        chk_gu.n_x_slots = 1u;
        chk_gu.x_dtype = FTQ_DTYPE_F32;
        chk_gu.y_dtype = FTQ_DTYPE_F32;
        chk_gu.prec_flags = pflags;
        chk_gu.output_mode = FTQ_MOE_OUT_SLOTS;
        chk_gu.flags = FTQ_MOE_DEFAULT;
        chk_gu.epilogue = &epi;

        ftq_moe_routed_op_init(&chk_dn);
        chk_dn.n_tokens = (uint32_t) n_tokens;
        chk_dn.top_k = (uint32_t) top_k;
        chk_dn.n_x_slots = (uint32_t) top_k;
        chk_dn.x_dtype = FTQ_DTYPE_F32;
        chk_dn.y_dtype = FTQ_DTYPE_F32;
        chk_dn.prec_flags = pflags;
        chk_dn.output_mode = FTQ_MOE_OUT_SLOTS;
        chk_dn.flags = FTQ_MOE_DEFAULT;

        size_t ws_gu = 0, ws_dn = 0;
        StreamScratch* ss = acquire_stream_slot_locked(st, cs, capturing);
        if (ss == nullptr) {
            err = "ftq cuda: exhausted per-stream MoE scratch slots";
            std::fprintf(stderr, "strata: %s\n", err.c_str());
            return false;
        }
        if (!check_routed_op_scratch(st.ctx, ftq_proj(tbl, 1u), chk_gu, ws_gu, capturing, err) ||
            !check_routed_op_scratch(st.ctx, ftq_proj(tbl, 2u), chk_dn, ws_dn, capturing, err)) {
            std::fprintf(stderr, "strata: %s\n", err.c_str());
            return false;
        }
        const size_t need_ws = (std::max)(ws_gu, ws_dn);
        const size_t need_h = (size_t) n_tokens * (size_t) top_k * (size_t) n_ff;
        if (!capturing && ss->moe_ws_frozen && (need_ws > ss->moe_ws_bytes || need_h > ss->moe_h_floats)) {
            if (need_ws > 0) {
                if (cudaMallocAsync(&temp_ws, need_ws, cs) != cudaSuccess) return false;
                d_ws = temp_ws;
                ws_bytes = need_ws;
            } else {
                d_ws = ss->d_moe_ws;
                ws_bytes = ss->moe_ws_bytes;
            }
            if (need_h > 0) {
                if (cudaMallocAsync((void**) &temp_h, need_h * sizeof(float), cs) != cudaSuccess) {
                    if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
                    return false;
                }
                d_h = temp_h;
            } else {
                d_h = ss->d_moe_h;
            }
        } else {
            if (!ensure_moe_buffers_slot_locked(ss, need_ws, need_h, cs, capturing, err)) {
                std::fprintf(stderr, "strata: %s\n", err.c_str());
                return false;
            }
            d_ws = ss->d_moe_ws;
            ws_bytes = ss->moe_ws_bytes;
            d_h = ss->d_moe_h;
        }
        ctx = st.ctx;
    }

    CudaDeviceGuard dguard;
    if (!dguard.enter(dev)) {
        if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
        if (temp_h) (void) cudaFreeAsync(temp_h, cs);
        return false;
    }

    const uint32_t pflags = read_prec_flags(false);
    const uint64_t ids_bytes = (uint64_t) n_tokens * (uint64_t) top_k * sizeof(int32_t);
    const uint64_t x_bytes = (uint64_t) n_tokens * (uint64_t) n_embd * sizeof(float);
    const uint64_t h_bytes = (uint64_t) n_tokens * (uint64_t) top_k * (uint64_t) n_ff * sizeof(float);
    const uint64_t y_bytes = (uint64_t) n_tokens * (uint64_t) top_k * (uint64_t) n_embd * sizeof(float);

    const ftq_buf scratch = (ws_bytes > 0) ? ftq_buf_ptr(d_ws, ws_bytes) : ftq_buf_null();
    const ftq_cmd cmd = ftq_cmd_cuda(stream, scratch,
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);

    ftq_epilogue epi{};
    ftq_epilogue_init(&epi);
    epi.glu_op = FTQ_GLU_SWIGLU;
    epi.bias_kind = FTQ_BIAS_NONE;
    epi.gate_proj = ftq_proj(tbl, 0u);

    ftq_moe_routed_op op_gu{};
    ftq_moe_routed_op_init(&op_gu);
    op_gu.n_tokens = (uint32_t) n_tokens;
    op_gu.top_k = (uint32_t) top_k;
    op_gu.n_x_slots = 1u;
    op_gu.x_dtype = FTQ_DTYPE_F32;
    op_gu.y_dtype = FTQ_DTYPE_F32;
    op_gu.prec_flags = pflags;
    op_gu.output_mode = FTQ_MOE_OUT_SLOTS;
    op_gu.flags = FTQ_MOE_DEFAULT;
    op_gu.ids = ftq_buf_ptr(d_ids, ids_bytes);
    op_gu.x = ftq_buf_ptr(x_f32, x_bytes);
    op_gu.y = ftq_buf_ptr(d_h, h_bytes);
    op_gu.epilogue = &epi;

    bool ok = (ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 1u), &op_gu) == FTQ_OK);
    if (ok) {
        ftq_moe_routed_op op_dn{};
        ftq_moe_routed_op_init(&op_dn);
        op_dn.n_tokens = (uint32_t) n_tokens;
        op_dn.top_k = (uint32_t) top_k;
        op_dn.n_x_slots = (uint32_t) top_k;
        op_dn.x_dtype = FTQ_DTYPE_F32;
        op_dn.y_dtype = FTQ_DTYPE_F32;
        op_dn.prec_flags = pflags;
        op_dn.output_mode = FTQ_MOE_OUT_SLOTS;
        op_dn.flags = FTQ_MOE_DEFAULT;
        op_dn.ids = op_gu.ids;
        op_dn.x = op_gu.y;
        op_dn.y = ftq_buf_ptr(out_slots, y_bytes);
        ok = (ftq_moe_routed(ctx, &cmd, ftq_proj(tbl, 2u), &op_dn) == FTQ_OK);
    }

    if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
    if (temp_h) (void) cudaFreeAsync(temp_h, cs);
    return ok;
}

bool ftq_cuda_register_weight(const void* d_blob, const void* host_hdr64,
                              uint64_t blob_bytes, std::string& err) {
    if (d_blob == nullptr || host_hdr64 == nullptr || blob_bytes < 64) {
        err = "ftq_cuda_register_weight: invalid argument";
        return false;
    }
    int dev = -1;
    if (!get_current_dev(dev, &err)) return false;

    std::lock_guard<std::mutex> lk(g_mu);
    DevState* st = nullptr;
    if (!ensure_dev_locked(dev, st, err)) return false;
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) return false;

    auto it = g_weights.find(d_blob);
    if (it != g_weights.end()) {
        ftq_weight_destroy(it->second.weight);
        g_weights.erase(it);
    }
    ftq_weight* wt = nullptr;
    ftq_status fst = ftq_weight_bind_blob(
        st->ctx, ftq_buf_ptr(d_blob, blob_bytes),
        reinterpret_cast<const uint8_t*>(host_hdr64),
        1ull, FTQ_BIND_DEFAULT, &wt);
    if (fst != FTQ_OK || wt == nullptr) {
        err = std::string("ftq_weight_bind_blob: ") + ftq_strerror(fst);
        return false;
    }
    ftq_weight_info wi{};
    ftq_weight_info_init(&wi);
    const bool sensitive = (ftq_weight_get_info(wt, &wi) == FTQ_OK) &&
                           (wi.fmt.rows <= 256u || wi.fmt.rows > 32768u);
    g_weights.emplace(d_blob, RegWeight{dev, wt, sensitive});
    return true;
}

void ftq_cuda_unregister_weight(const void* d_blob) {
    if (d_blob == nullptr) return;
    std::lock_guard<std::mutex> lk(g_mu);
    auto it = g_weights.find(d_blob);
    if (it != g_weights.end()) {
        CudaDeviceGuard dguard;
        (void) dguard.enter(it->second.dev);
        ftq_weight_destroy(it->second.weight);
        g_weights.erase(it);
    }
}

bool ftq_cuda_mmvq_from_q8_1(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0) return true;
    if ((n_in % 32) != 0) return false;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    ftq_act_block_i8_desc bdesc{};
    ftq_act_block_i8_desc_init_q8_1(&bdesc);

    const uint64_t x_row_bytes = (uint64_t) (n_in / 32) * 36ull;
    const uint64_t y_row_bytes = (uint64_t) n_out * sizeof(float);

    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.batch = (uint32_t) ncols;
    lop.x_dtype = FTQ_DTYPE_BLOCK_I8;
    lop.y_dtype = FTQ_DTYPE_F32;
    lop.act_block_i8 = &bdesc;
    lop.x = ftq_buf_ptr(x_q8_1, (uint64_t) ncols * x_row_bytes);
    lop.y = ftq_buf_ptr(y, (uint64_t) ncols * y_row_bytes);
    lop.x_row_stride_bytes = x_row_bytes;
    lop.y_row_stride_bytes = y_row_bytes;

    const ftq_weight* wt = nullptr;
    ftq_ctx* ctx = nullptr;
    int dev = -1;
    ftq_buf scratch = ftq_buf_null();
    void* temp_alloc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_weights.find(weights);
        if (it == g_weights.end()) return false;
        dev = it->second.dev;
        wt = it->second.weight;
        lop.prec_flags = read_prec_flags(it->second.sensitive);
        DevState& st = g_devs[dev];
        ctx = st.ctx;
        CudaDeviceGuard dguard;
        if (!dguard.enter(dev)) return false;
        if (!prepare_linear_cmd_locked(st, cs, capturing, wt, lop, scratch, temp_alloc)) return false;
    }

    CudaDeviceGuard dguard;
    if (!dguard.enter(dev)) {
        if (temp_alloc) (void) cudaFreeAsync(temp_alloc, cs);
        return false;
    }
    const ftq_cmd cmd = ftq_cmd_cuda(stream, scratch,
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);
    const ftq_status fst = ftq_linear(ctx, &cmd, wt, &lop);
    if (temp_alloc) (void) cudaFreeAsync(temp_alloc, cs);
    return fst == FTQ_OK;
}

bool ftq_cuda_gemm_f32_direct(const void* weights, const float* x_f32, float* y,
                              int n_in, int n_out, int ncols, void* stream) {
    if (ncols <= 0) return true;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    const uint64_t x_row_bytes = (uint64_t) n_in * sizeof(float);
    const uint64_t y_row_bytes = (uint64_t) n_out * sizeof(float);

    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.batch = (uint32_t) ncols;
    lop.x_dtype = FTQ_DTYPE_F32;
    lop.y_dtype = FTQ_DTYPE_F32;
    /* Direct F32 GEMM serves LM head / sensitive projections; keep exact in Auto mode. */
    lop.prec_flags = read_prec_flags(true);
    lop.x = ftq_buf_ptr(x_f32, (uint64_t) ncols * x_row_bytes);
    lop.y = ftq_buf_ptr(y, (uint64_t) ncols * y_row_bytes);
    lop.x_row_stride_bytes = x_row_bytes;
    lop.y_row_stride_bytes = y_row_bytes;

    const ftq_weight* wt = nullptr;
    ftq_ctx* ctx = nullptr;
    int dev = -1;
    ftq_buf scratch = ftq_buf_null();
    void* temp_alloc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_weights.find(weights);
        if (it == g_weights.end()) return false;
        dev = it->second.dev;
        wt = it->second.weight;
        DevState& st = g_devs[dev];
        ctx = st.ctx;
        CudaDeviceGuard dguard;
        if (!dguard.enter(dev)) return false;
        if (!prepare_linear_cmd_locked(st, cs, capturing, wt, lop, scratch, temp_alloc)) return false;
    }

    CudaDeviceGuard dguard;
    if (!dguard.enter(dev)) {
        if (temp_alloc) (void) cudaFreeAsync(temp_alloc, cs);
        return false;
    }
    const ftq_cmd cmd = ftq_cmd_cuda(stream, scratch,
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);
    const ftq_status fst = ftq_linear(ctx, &cmd, wt, &lop);
    if (temp_alloc) (void) cudaFreeAsync(temp_alloc, cs);
    return fst == FTQ_OK;
}

bool ftq_cuda_gemm_from_f16(const void* weights, const uint16_t* x_f16, float* y,
                            int64_t T, int64_t N, int64_t K, int64_t ldy,
                            float beta, int64_t ldx, void* stream) {
    if (T <= 0 || N <= 0 || K <= 0) return true;
    if (ldy <= 0) ldy = N;
    if (ldx <= 0) ldx = K;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    const uint64_t x_span = ((uint64_t) (T - 1) * (uint64_t) ldx + (uint64_t) K) * sizeof(uint16_t);
    const uint64_t y_span = ((uint64_t) (T - 1) * (uint64_t) ldy + (uint64_t) N) * sizeof(float);

    ftq_linear_op lop{};
    ftq_linear_op_init(&lop);
    lop.batch = (uint32_t) T;
    lop.x_dtype = FTQ_DTYPE_F16;
    lop.y_dtype = FTQ_DTYPE_F32;
    lop.beta = beta;
    lop.x = ftq_buf_ptr(x_f16, x_span);
    lop.y = ftq_buf_ptr(y, y_span);
    lop.x_row_stride_bytes = (uint64_t) ldx * sizeof(uint16_t);
    lop.y_row_stride_bytes = (uint64_t) ldy * sizeof(float);

    const ftq_weight* wt = nullptr;
    ftq_ctx* ctx = nullptr;
    int dev = -1;
    ftq_buf scratch = ftq_buf_null();
    void* temp_alloc = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_weights.find(weights);
        if (it == g_weights.end()) return false;
        dev = it->second.dev;
        wt = it->second.weight;
        lop.prec_flags = read_prec_flags(it->second.sensitive);
        DevState& st = g_devs[dev];
        ctx = st.ctx;
        CudaDeviceGuard dguard;
        if (!dguard.enter(dev)) return false;
        if (!prepare_linear_cmd_locked(st, cs, capturing, wt, lop, scratch, temp_alloc)) return false;
    }

    CudaDeviceGuard dguard;
    if (!dguard.enter(dev)) {
        if (temp_alloc) (void) cudaFreeAsync(temp_alloc, cs);
        return false;
    }
    const ftq_cmd cmd = ftq_cmd_cuda(stream, scratch,
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);
    const ftq_status fst = ftq_linear(ctx, &cmd, wt, &lop);
    if (temp_alloc) (void) cudaFreeAsync(temp_alloc, cs);
    return fst == FTQ_OK;
}

bool ftq_cuda_embed_rows(const void* weights, const int32_t* d_tokens,
                         int64_t n_tok, int64_t n_embd, float* out, void* stream) {
    if (n_tok <= 0) return true;
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    const ftq_weight* wt = nullptr;
    ftq_ctx* ctx = nullptr;
    int dev = -1;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_weights.find(weights);
        if (it == g_weights.end()) return false;
        dev = it->second.dev;
        wt = it->second.weight;
        ctx = g_devs[dev].ctx;
    }
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev)) return false;

    ftq_get_rows_op gop{};
    ftq_get_rows_op_init(&gop);
    gop.n_rows = (uint32_t) n_tok;
    gop.dst_dtype = FTQ_DTYPE_F32;
    gop.flags = FTQ_GET_ROWS_DEFAULT;
    gop.row_ids = ftq_buf_ptr(d_tokens, (uint64_t) n_tok * sizeof(int32_t));
    gop.dst = ftq_buf_ptr(out, (uint64_t) n_tok * (uint64_t) n_embd * sizeof(float));
    gop.dst_row_stride_bytes = (uint64_t) n_embd * sizeof(float);

    const ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(),
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);
    return ftq_get_rows(ctx, &cmd, wt, &gop) == FTQ_OK;
}

bool ftq_cuda_embed_one(const void* weights, int64_t token, int64_t n_embd,
                        float* out, void* stream) {
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    const ftq_weight* wt = nullptr;
    ftq_ctx* ctx = nullptr;
    int dev = -1;
    int32_t* d_tok = nullptr;
    bool temp_async = false;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        auto it = g_weights.find(weights);
        if (it == g_weights.end()) return false;
        dev = it->second.dev;
        wt = it->second.weight;
        DevState& st = g_devs[dev];
        ctx = st.ctx;
        CudaDeviceGuard dguard;
        if (!dguard.enter(dev)) return false;
        StreamScratch* ss = acquire_stream_slot_locked(st, cs, capturing);
        if (ss != nullptr && ss->d_one_tok != nullptr) {
            d_tok = ss->d_one_tok;
        } else {
            if (capturing) return false;
            if (cudaMallocAsync((void**) &d_tok, sizeof(int32_t), cs) != cudaSuccess) return false;
            temp_async = true;
        }
    }
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev)) {
        if (temp_async) (void) cudaFreeAsync(d_tok, cs);
        return false;
    }
    write_one_i32_kernel<<<1, 1, 0, cs>>>(d_tok, (int32_t) token);

    ftq_get_rows_op gop{};
    ftq_get_rows_op_init(&gop);
    gop.n_rows = 1u;
    gop.dst_dtype = FTQ_DTYPE_F32;
    gop.flags = FTQ_GET_ROWS_DEFAULT;
    gop.row_ids = ftq_buf_ptr(d_tok, sizeof(int32_t));
    gop.dst = ftq_buf_ptr(out, (uint64_t) n_embd * sizeof(float));
    gop.dst_row_stride_bytes = (uint64_t) n_embd * sizeof(float);

    const ftq_cmd cmd = ftq_cmd_cuda(stream, ftq_buf_null(),
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);
    const ftq_status fst = ftq_get_rows(ctx, &cmd, wt, &gop);
    if (temp_async) (void) cudaFreeAsync(d_tok, cs);
    return fst == FTQ_OK;
}

bool ftq_cuda_moe_grouped_expert(const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64],
                                 size_t up_off, size_t down_off,
                                 const unsigned long long* grp_ptr, const int32_t* grp_start,
                                 const int32_t* n_groups, const int32_t* ent_dst,
                                 const int32_t* ent_tok, int64_t cap_groups,
                                 int64_t cap_entries, int64_t x_rows,
                                 int64_t n_embd, int64_t n_ff,
                                 const float* x_f32, float* out,
                                 void* stream, int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return true;
    int dev = -1;
    std::string err;
    if (!get_current_dev(dev, &err)) {
        std::fprintf(stderr, "strata: %s\n", err.c_str());
        return false;
    }
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) {
        std::fprintf(stderr, "strata: %s\n", err.c_str());
        return false;
    }
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    ftq_epilogue epi{};
    ftq_epilogue_init(&epi);
    epi.glu_op = FTQ_GLU_SWIGLU;
    epi.bias_kind = FTQ_BIAS_NONE;

    ftq_moe_grouped_op op_gu{}, op_dn{};
    ftq_moe_grouped_op_init(&op_gu);
    ftq_moe_grouped_op_init(&op_dn);
    if (ftq_moe_class_desc_from_header(gu_hdr64, &op_gu.weight_class) != FTQ_OK ||
        ftq_moe_class_desc_from_header(d_hdr64, &op_dn.weight_class) != FTQ_OK) {
        return false;
    }

    const uint32_t pflags = read_prec_flags(false);
    const uint32_t host_ng = n_groups ? 0u : (uint32_t) cap_groups;
    const ftq_buf b_ptrs = ftq_buf_ptr(grp_ptr, (uint64_t) cap_groups * sizeof(void*));
    const ftq_buf b_starts = ftq_buf_ptr(grp_start, (uint64_t) (cap_groups + 1) * sizeof(int32_t));
    const ftq_buf b_ngroups = n_groups ? ftq_buf_ptr(n_groups, sizeof(int32_t)) : ftq_buf_null();
    const ftq_buf b_ent_tok = ent_tok ? ftq_buf_ptr(ent_tok, (uint64_t) cap_entries * sizeof(int32_t)) : ftq_buf_null();
    const ftq_buf b_ent_dst = ent_dst ? ftq_buf_ptr(ent_dst, (uint64_t) cap_entries * sizeof(int32_t)) : ftq_buf_null();

    op_gu.max_groups = (uint32_t) cap_groups;
    op_gu.max_entries = (uint32_t) cap_entries;
    op_gu.grid_groups = grid_groups > 0 ? (uint32_t) grid_groups : 0u;
    op_gu.host_n_groups = host_ng;
    op_gu.x_rows = (uint32_t) x_rows;
    op_gu.y_rows = (uint32_t) cap_entries;
    op_gu.x_dtype = FTQ_DTYPE_F32;
    op_gu.y_dtype = FTQ_DTYPE_F32;
    op_gu.prec_flags = pflags;
    op_gu.flags = FTQ_MOE_DEFAULT;
    op_gu.blob_offset_bytes = (uint64_t) up_off;
    op_gu.gate_blob_offset_bytes = 0ull;
    op_gu.group_ptrs = b_ptrs;
    op_gu.group_starts = b_starts;
    op_gu.d_n_groups = b_ngroups;
    op_gu.entry_tok = b_ent_tok;
    op_gu.x_row_stride_bytes = (uint64_t) n_embd * sizeof(float);
    op_gu.y_row_stride_bytes = (uint64_t) n_ff * sizeof(float);
    op_gu.epilogue = &epi;

    op_dn.max_groups = (uint32_t) cap_groups;
    op_dn.max_entries = (uint32_t) cap_entries;
    op_dn.grid_groups = grid_groups > 0 ? (uint32_t) grid_groups : 0u;
    op_dn.host_n_groups = host_ng;
    op_dn.x_rows = (uint32_t) cap_entries;
    op_dn.y_rows = (uint32_t) cap_entries;
    op_dn.x_dtype = FTQ_DTYPE_F32;
    op_dn.y_dtype = FTQ_DTYPE_F32;
    op_dn.prec_flags = pflags;
    op_dn.flags = FTQ_MOE_DEFAULT;
    op_dn.blob_offset_bytes = (uint64_t) down_off;
    op_dn.gate_blob_offset_bytes = 0ull;
    op_dn.group_ptrs = b_ptrs;
    op_dn.group_starts = b_starts;
    op_dn.d_n_groups = b_ngroups;
    op_dn.entry_dst = b_ent_dst;
    op_dn.x_row_stride_bytes = (uint64_t) n_ff * sizeof(float);
    op_dn.y_row_stride_bytes = (uint64_t) n_embd * sizeof(float);

    DevState* st = nullptr;
    void* d_ws = nullptr;
    size_t ws_bytes = 0;
    float* d_h = nullptr;
    void* temp_ws = nullptr;
    float* temp_h = nullptr;
    uint32_t* d_status = nullptr;
    volatile uint32_t* h_status = nullptr;
    ftq_ctx* ctx = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!ensure_dev_locked(dev, st, err)) {
            std::fprintf(stderr, "strata: %s\n", err.c_str());
            return false;
        }
        size_t ws_gu = 0, ws_dn = 0;
        StreamScratch* ss = acquire_stream_slot_locked(*st, cs, capturing);
        if (ss == nullptr) {
            err = "ftq cuda: exhausted per-stream MoE grouped scratch slots";
            std::fprintf(stderr, "strata: %s\n", err.c_str());
            return false;
        }
        if (!check_grouped_op_scratch(st->ctx, op_gu, ws_gu, capturing, err) ||
            !check_grouped_op_scratch(st->ctx, op_dn, ws_dn, capturing, err)) {
            std::fprintf(stderr, "strata: %s\n", err.c_str());
            return false;
        }
        const size_t need_ws = (std::max)(ws_gu, ws_dn);
        const size_t need_h = (size_t) cap_entries * (size_t) n_ff;
        if (!capturing && ss->moe_ws_frozen && (need_ws > ss->moe_ws_bytes || need_h > ss->moe_h_floats)) {
            if (need_ws > 0) {
                if (cudaMallocAsync(&temp_ws, need_ws, cs) != cudaSuccess) return false;
                d_ws = temp_ws;
                ws_bytes = need_ws;
            } else {
                d_ws = ss->d_moe_ws;
                ws_bytes = ss->moe_ws_bytes;
            }
            if (need_h > 0) {
                if (cudaMallocAsync((void**) &temp_h, need_h * sizeof(float), cs) != cudaSuccess) {
                    if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
                    return false;
                }
                d_h = temp_h;
            } else {
                d_h = ss->d_moe_h;
            }
        } else {
            if (!ensure_moe_buffers_slot_locked(ss, need_ws, need_h, cs, capturing, err)) {
                std::fprintf(stderr, "strata: %s\n", err.c_str());
                return false;
            }
            d_ws = ss->d_moe_ws;
            ws_bytes = ss->moe_ws_bytes;
            d_h = ss->d_moe_h;
        }
        ctx = st->ctx;
        d_status = ss->d_moe_status;
        h_status = ss->h_moe_status;
    }

    if (!capturing && h_status != nullptr) {
        const uint32_t prev = atomic_load_u32_acquire(h_status);
        if (prev != 0u) {
            if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
            if (temp_h) (void) cudaFreeAsync(temp_h, cs);
            std::fprintf(stderr, "strata: prior FTQ CUDA grouped MoE kernel reported device status 0x%x\n", prev);
            return false;
        }
    }
    if (!capturing && n_groups == nullptr && d_status != nullptr) {
        if (cudaMemsetAsync(d_status, 0, sizeof(uint32_t), cs) != cudaSuccess) {
            if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
            if (temp_h) (void) cudaFreeAsync(temp_h, cs);
            return false;
        }
    }

    const ftq_buf b_status = d_status ? ftq_buf_ptr(d_status, sizeof(uint32_t)) : ftq_buf_null();
    const uint64_t x_bytes = (uint64_t) x_rows * (uint64_t) n_embd * sizeof(float);
    const uint64_t h_bytes = (uint64_t) cap_entries * (uint64_t) n_ff * sizeof(float);
    const uint64_t y_bytes = (uint64_t) cap_entries * (uint64_t) n_embd * sizeof(float);

    op_gu.x = ftq_buf_ptr(x_f32, x_bytes);
    op_gu.y = ftq_buf_ptr(d_h, h_bytes);
    op_gu.status = b_status;

    op_dn.x = op_gu.y;
    op_dn.y = ftq_buf_ptr(out, y_bytes);
    op_dn.status = b_status;

    const ftq_buf scratch = (ws_bytes > 0) ? ftq_buf_ptr(d_ws, ws_bytes) : ftq_buf_null();
    const ftq_cmd cmd = ftq_cmd_cuda(stream, scratch,
                                     capturing ? FTQ_CMD_DEBUG_ASSERT_GRAPH : FTQ_CMD_DEFAULT);

    bool ok = (ftq_moe_grouped(ctx, &cmd, &op_gu) == FTQ_OK) &&
              (ftq_moe_grouped(ctx, &cmd, &op_dn) == FTQ_OK);
    if (temp_ws) (void) cudaFreeAsync(temp_ws, cs);
    if (temp_h) (void) cudaFreeAsync(temp_h, cs);
    if (!ok) return false;

    if (!capturing && n_groups == nullptr && h_status != nullptr) {
        if (cudaStreamSynchronize(cs) != cudaSuccess) return false;
        const uint32_t cur = atomic_load_u32_acquire(h_status);
        if (cur != 0u) {
            std::fprintf(stderr, "strata: FTQ CUDA grouped MoE kernel reported device status 0x%x\n", cur);
            return false;
        }
    }
    return true;
}

bool ftq_cuda_prefill_grouped_host(const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64],
                                   size_t up_off, size_t down_off,
                                   const uint8_t* const* h_ptr, const int32_t* h_start,
                                   const int32_t* d_src_dev, int n_groups, int n_entries,
                                   int64_t T, int64_t n_embd, int64_t n_ff,
                                   const float* x_f32, float* dm_out, void* stream) {
    if (n_groups <= 0 || n_entries <= 0) return true;
    int dev = -1;
    std::string err;
    if (!get_current_dev(dev, &err)) {
        std::fprintf(stderr, "strata: %s\n", err.c_str());
        return false;
    }
    CudaDeviceGuard dguard;
    if (!dguard.enter(dev, &err)) {
        std::fprintf(stderr, "strata: %s\n", err.c_str());
        return false;
    }
    cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
    const bool capturing = stream_is_capturing(cs);

    DevState* st = nullptr;
    void** d_ptrs = nullptr;
    int32_t* d_starts = nullptr;
    void** temp_ptrs = nullptr;
    int32_t* temp_starts = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (!ensure_dev_locked(dev, st, err)) return false;
        StreamScratch* ss = acquire_stream_slot_locked(*st, cs, capturing);
        if (ss == nullptr) return false;
        if ((size_t) n_groups > ss->pf_cap_groups) {
            if (capturing) return false;
            if (ss->pf_frozen) {
                if (cudaMallocAsync((void**) &temp_ptrs, (size_t) n_groups * sizeof(void*), cs) != cudaSuccess ||
                    cudaMallocAsync((void**) &temp_starts, (size_t) (n_groups + 1) * sizeof(int32_t), cs) != cudaSuccess) {
                    if (temp_ptrs) (void) cudaFreeAsync(temp_ptrs, cs);
                    if (temp_starts) (void) cudaFreeAsync(temp_starts, cs);
                    return false;
                }
                d_ptrs = temp_ptrs;
                d_starts = temp_starts;
            } else {
                void** p = nullptr;
                int32_t* s = nullptr;
                if (cudaMalloc((void**) &p, (size_t) n_groups * sizeof(void*)) != cudaSuccess ||
                    cudaMalloc((void**) &s, (size_t) (n_groups + 1) * sizeof(int32_t)) != cudaSuccess) {
                    if (p) cudaFree(p);
                    if (s) cudaFree(s);
                    return false;
                }
                if (cs != nullptr && (ss->d_pf_ptrs != nullptr || ss->d_pf_starts != nullptr)) {
                    (void) cudaStreamSynchronize(cs);
                }
                cudaFree(ss->d_pf_ptrs);
                cudaFree(ss->d_pf_starts);
                ss->d_pf_ptrs = p;
                ss->d_pf_starts = s;
                ss->pf_cap_groups = (size_t) n_groups;
                d_ptrs = ss->d_pf_ptrs;
                d_starts = ss->d_pf_starts;
            }
        } else {
            d_ptrs = ss->d_pf_ptrs;
            d_starts = ss->d_pf_starts;
        }
        if (capturing) ss->pf_frozen = true;
    }

    if (cudaMemcpyAsync(d_ptrs, h_ptr, (size_t) n_groups * sizeof(void*), cudaMemcpyHostToDevice, cs) != cudaSuccess ||
        cudaMemcpyAsync(d_starts, h_start, (size_t) (n_groups + 1) * sizeof(int32_t), cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        if (temp_ptrs) (void) cudaFreeAsync(temp_ptrs, cs);
        if (temp_starts) (void) cudaFreeAsync(temp_starts, cs);
        return false;
    }

    const bool ok = ftq_cuda_moe_grouped_expert(
        gu_hdr64, d_hdr64, up_off, down_off,
        reinterpret_cast<const unsigned long long*>(d_ptrs), d_starts,
        nullptr, nullptr, d_src_dev,
        (int64_t) n_groups, (int64_t) n_entries, T, n_embd, n_ff,
        x_f32, dm_out, stream, 0);
    if (temp_ptrs) (void) cudaFreeAsync(temp_ptrs, cs);
    if (temp_starts) (void) cudaFreeAsync(temp_starts, cs);
    return ok;
}

}  // namespace strata::kernels

#endif  // STRATA_HAVE_FTQ && STRATA_HAVE_FTQ_CUDA
