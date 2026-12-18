// include/strata/kernels/ftq_bridge.hpp - Bridge between Strata host/backends and the opt-in FTQ (GGML type 202) library.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

inline constexpr int kGgmlTypeFtq = 202;

#if defined(STRATA_HAVE_FTQ)

struct FtqLayerMeta {
    bool valid = false;
    size_t up_off = 0;
    size_t down_off = 0;
    uint8_t gu_hdr64[64]{};
    uint8_t d_hdr64[64]{};
};

void ftq_set_layer_meta(int layer, size_t up_off, size_t down_off,
                        const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64]);
FtqLayerMeta ftq_get_layer_meta(int layer);

bool ftq_parse_expert_blob_offsets(const uint8_t* blob, size_t blob_bytes,
                                   size_t& up_off, size_t& down_off,
                                   uint8_t gu_hdr64[64], uint8_t d_hdr64[64],
                                   std::string& err);

void ftq_cpu_moe_gu(const uint8_t* blob, size_t blob_bytes,
                    size_t up_off_hint,
                    const float* const* x, int nt,
                    float* const* ff, int r0, int r1);

void ftq_cpu_moe_down(const uint8_t* blob, size_t blob_bytes,
                      size_t up_off_hint, size_t down_off_hint,
                      const float* const* h, int nt,
                      float* const* out, int r0, int r1);

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_USE_SYCL)
// CUDA-backend FTQ bridge (implemented in src/kernels/cuda/ftq_cuda_bridge.cu).
bool ftq_cuda_init_device(int dev, std::string& err);
bool ftq_cuda_ensure_grouped_workspace(int dev, int64_t cap_groups, int64_t cap_entries,
                                       int64_t x_rows, const uint8_t gu_hdr64[64],
                                       const uint8_t d_hdr64[64], std::string& err);

bool ftq_cuda_register_moe_table(const void* d_experts, int64_t n_experts, uint64_t stride_bytes,
                                 size_t up_off, size_t down_off,
                                 const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64],
                                 std::string& err);
void ftq_cuda_unregister_moe_table(const void* d_experts);
bool ftq_cuda_ensure_routed_workspace(int dev, const void* d_experts,
                                      int64_t cap_tokens, int64_t top_k,
                                      int64_t n_embd, int64_t n_ff,
                                      std::string& err);
bool ftq_cuda_moe_routed_slots(const void* d_experts, const int32_t* d_ids,
                               int64_t n_tokens, int64_t top_k,
                               int64_t n_embd, int64_t n_ff,
                               const float* x_f32, float* out_slots, void* stream);

bool ftq_cuda_register_weight(const void* d_blob, const void* host_hdr64,
                              uint64_t blob_bytes, std::string& err);
void ftq_cuda_unregister_weight(const void* d_blob);

bool ftq_cuda_mmvq_from_q8_1(const void* weights, const void* x_q8_1, float* y,
                              int n_in, int n_out, int ncols, void* stream);
bool ftq_cuda_gemm_f32_direct(const void* weights, const float* x_f32, float* y,
                              int n_in, int n_out, int ncols, void* stream);
bool ftq_cuda_gemm_from_f16(const void* weights, const uint16_t* x_f16, float* y,
                            int64_t T, int64_t N, int64_t K, int64_t ldy,
                            float beta, int64_t ldx, void* stream);

bool ftq_cuda_embed_rows(const void* weights, const int32_t* d_tokens,
                         int64_t n_tok, int64_t n_embd, float* out, void* stream);
bool ftq_cuda_embed_one(const void* weights, int64_t token, int64_t n_embd,
                        float* out, void* stream);

bool ftq_cuda_moe_grouped_expert(const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64],
                                 size_t up_off, size_t down_off,
                                 const unsigned long long* grp_ptr, const int32_t* grp_start,
                                 const int32_t* n_groups, const int32_t* ent_dst,
                                 const int32_t* ent_tok, int64_t cap_groups,
                                 int64_t cap_entries, int64_t x_rows,
                                 int64_t n_embd, int64_t n_ff,
                                 const float* x_f32, float* out,
                                 void* stream, int64_t grid_groups);

bool ftq_cuda_prefill_grouped_host(const uint8_t gu_hdr64[64], const uint8_t d_hdr64[64],
                                   size_t up_off, size_t down_off,
                                   const uint8_t* const* h_ptr, const int32_t* h_start,
                                   const int32_t* d_src_dev, int n_groups, int n_entries,
                                   int64_t T, int64_t n_embd, int64_t n_ff,
                                   const float* x_f32, float* dm_out, void* stream);
#endif

#endif  // STRATA_HAVE_FTQ

}  // namespace strata::kernels
