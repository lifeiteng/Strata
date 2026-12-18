// ftq_metal_bridge.hpp - Bridge between Strata Metal engine (mtl_rt / Window / ExpertStream) and FTQ C11 ABI.
#pragma once

#include "gguf_lite.h"
#include "mtl_rt.h"
#include "stream.h"

#include "ftq/ftq.h"
#include "ftq/ftq_metal.h"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace strata::metal_engine {

// Manages FTQ Metal/CPU contexts, zero-copy dense/MoE wrappers, 3-part static/dynamic MoE slot tables,
// host FTQ embedding lookup / load-time HC decode, and optional FTQ MTP layer experts.
class FtqMetalBridge {
public:
    FtqMetalBridge() = default;
    ~FtqMetalBridge();

    FtqMetalBridge(const FtqMetalBridge&) = delete;
    FtqMetalBridge& operator=(const FtqMetalBridge&) = delete;

    bool init(mtl::Context& cx, const gguf::File& trunk, int n_trunk_layers, int n_experts,
              int n_embd, int n_ff, int top_k, std::string& err);

    // Host FTQ single-blob decode (used e.g. for load-time Q8_0 conversion of tiny hc_* tensors).
    static bool decode_blob_f32(const void* blob, uint64_t max_bytes, float* dst,
                                uint64_t expected_elems, std::string& err);

    // Binds host token_embd.weight blob after W_ / load_dense finalizes its address.
    bool bind_host_embedding(const void* data, uint64_t bytes,
                             uint32_t expected_rows, uint32_t expected_cols, std::string& err);
    bool embed_rows(const int32_t* ids, int n, float* dst, std::string& err) const;
    bool embed_rows(const int64_t* ids, int n, float* dst, std::string& err) const;

    // Initializes dynamic 3-part per-layer MoE tables over ExpertStream's single-chunk arena buffer.
    bool init_streaming_moe(const ExpertStream& st, std::string& err);
    bool has_streaming_moe() const { return stream_moe_ready_; }

    // Synchronizes FTQ dynamic MoE table and logical-to-slot map for layer `l` after ExpertStream::at_layer.
    void sync_streaming_layer(int l, const ExpertStream& st, const int32_t* routed_ids, int n_routed);

    // Initializes MTP experts either from `fm` tensors (mtp.layers.0.mlp.experts.*) or a GGUF trunk file (`blk.40.`).
    bool init_mtp(mtl::Context& cx, const gguf::File& fm, const mtl::Buffer& Wm,
                  const gguf::File* main_f, const mtl::Buffer* main_W, const ExpertStream* st,
                  const std::string& mtp_src_path, const std::string& mtp_layer_prefix,
                  int mtp_n_experts, std::string& err);
    bool has_mtp_moe() const { return mtp_moe_.valid(); }

    // Appends a dispatch computing FTQ dense GEMV/GEMM F32 -> y[n_tok, n_out].
    void push_gemm_f32(std::vector<mtl::Dispatch>& ds, const gguf::Tensor& t, const mtl::Buffer& W,
                       const mtl::Buffer& x_buf, size_t x_off, uint32_t n_tok,
                       const mtl::Buffer& y_buf, size_t y_off, uint64_t y_stride_floats, bool barrier = true);

    // Appends a dispatch decoding FTQ dense matrix t -> F16 [n_out, n_in].
    void push_decode_f16(std::vector<mtl::Dispatch>& ds, const gguf::Tensor& t, const mtl::Buffer& W,
                         const mtl::Buffer& out_buf, size_t out_off, bool barrier = true);

    // Appends FTQ routed MoE SwiGLU + weighted_reduce -> yr_buf[n_tok, n_embd].
    void push_moe_routed(std::vector<mtl::Dispatch>& ds, int layer, const gguf::Tensor& tg,
                         const gguf::Tensor& tu, const gguf::Tensor& td, const mtl::Buffer& W,
                         bool streaming, const mtl::Buffer& ids_buf, const mtl::Buffer& wts_buf,
                         const mtl::Buffer& x_buf, size_t x_off, const mtl::Buffer& h_tmp_buf,
                         const mtl::Buffer& yr_buf, uint32_t n_tok, bool is_mtp = false);

    // Appends ftq_moe_out combining yr[n_tok, n_embd] + sigmoid(sg[n_tok]) * ysh[n_tok, n_embd] -> bo.
    void push_moe_out(std::vector<mtl::Dispatch>& ds, const mtl::Buffer& yr, const mtl::Buffer& ysh,
                      const mtl::Buffer& sg, const mtl::Buffer& bo, uint32_t n_tok);

private:
    struct DenseKey {
        const void* mtl_buf = nullptr;
        size_t offset = 0;
        uint64_t bytes = 0;
        bool operator<(const DenseKey& o) const {
            if (mtl_buf != o.mtl_buf) return mtl_buf < o.mtl_buf;
            if (offset != o.offset) return offset < o.offset;
            return bytes < o.bytes;
        }
    };

    struct MoeBundle {
        ftq_moe_table* tbl = nullptr;   // 3-part bundle: part 0=gate, 1=up, 2=down
        uint64_t up_in_slot = 0;
        uint64_t down_in_slot = 0;
        uint64_t gate_bytes = 0;
        uint64_t up_bytes = 0;
        uint64_t down_bytes = 0;
        bool valid() const { return tbl != nullptr; }
    };

    struct SlotOwner {
        int16_t layer = -1;
        int16_t expert = -1;
    };

    const ftq_weight* ensure_dense(const gguf::Tensor& t, const mtl::Buffer& W);
    MoeBundle& ensure_resident_moe(int layer, const gguf::Tensor& tg, const gguf::Tensor& tu,
                                   const gguf::Tensor& td, const mtl::Buffer& W);
    static uint32_t resolve_prec_flags();

    ftq_ctx* ctx_ = nullptr;
    ftq_ctx* cpu_ctx_ = nullptr;
    int moe_out_lib_ = -1;
    mtl::Pipeline moe_out_pipe_;

    int n_layers_ = 0;
    int n_experts_ = 0;
    int n_embd_ = 0;
    int n_ff_ = 0;
    int top_k_ = 0;
    uint32_t prec_flags_ = 0;

    ftq_weight* emb_host_w_ = nullptr;
    uint32_t emb_cols_ = 0;

    std::map<DenseKey, ftq_weight*> dense_cache_;
    std::vector<MoeBundle> res_moe_;

    bool stream_moe_ready_ = false;
    std::vector<bool> layer_is_ftq_;
    std::vector<MoeBundle> dyn_moe_;
    mtl::Buffer ftq_smap_;          // [n_layers_, 512] int32 logical expert -> slot (-1 = invalid)
    std::vector<SlotOwner> slot_owner_;
    uint64_t slot_gen_ = 1;

    mtl::Context* cx_ = nullptr;
    mtl::Buffer mtp_buf_;
    MoeBundle mtp_moe_{};
    int mtp_n_experts_ = 0;
};

}  // namespace strata::metal_engine
