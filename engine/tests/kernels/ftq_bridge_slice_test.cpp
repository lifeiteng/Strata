// engine/tests/kernels/ftq_bridge_slice_test.cpp - Regression test for row slicing in ftq_cpu_moe_gu / ftq_cpu_moe_down.
#include "strata/kernels/ftq_bridge.hpp"
#include "ftq/ftq.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

bool make_blob(uint32_t rows, uint32_t cols, float bias_seed, std::vector<uint8_t>& out_blob) {
    std::vector<float> w((size_t) rows * (size_t) cols);
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = 0.2f * std::sin((float) (i + 1) * bias_seed);
    }
    ftq_format fmt{};
    ftq_format_init(&fmt, rows, cols, 16u);
    ftq_buffer_sizes bsz{};
    if (ftq_encode_sizes(&fmt, nullptr, &bsz) != FTQ_OK) return false;
    std::vector<uint8_t> payload(bsz.payload_bytes);
    std::vector<uint8_t> scales(bsz.scales_bytes);
    ftq_encode_opts opts{};
    ftq_encode_opts_init(&opts);
    opts.quality = FTQ_QUALITY_FAST;

    ftq_encode_out eout{};
    eout.payload = payload.data();
    eout.payload_cap = payload.size();
    eout.scales = scales.data();
    eout.scales_cap = scales.size();

    if (ftq_encode_f32(&fmt, &opts, w.data(), (ptrdiff_t) cols * (ptrdiff_t) sizeof(float),
                       &eout, nullptr) != FTQ_OK) {
        return false;
    }

    ftq_section_spans sp{};
    sp.payload = eout.payload;
    sp.payload_bytes = eout.payload_bytes;
    sp.scales = eout.scales;
    sp.scales_bytes = eout.scales_bytes;

    ftq_tensor ten{};
    if (ftq_tensor_from_sections(&fmt, &sp, &ten) != FTQ_OK) return false;
    uint64_t blob_bytes = 0u, written = 0u;
    if (ftq_blob_size(&ten, &blob_bytes) != FTQ_OK) return false;
    out_blob.resize((size_t) blob_bytes);
    return ftq_blob_write(&ten, out_blob.data(), (uint64_t) out_blob.size(), &written) == FTQ_OK;
}

}  // namespace

int main() {
    constexpr uint32_t N_EMBD = 32;
    constexpr uint32_t N_FF = 32;
    constexpr int NT = 2;

    std::vector<uint8_t> bg, bu, bd;
    if (!make_blob(N_FF, N_EMBD, 0.37f, bg) ||
        !make_blob(N_FF, N_EMBD, 0.71f, bu) ||
        !make_blob(N_EMBD, N_FF, 1.13f, bd)) {
        std::fprintf(stderr, "ftq_bridge_slice_test: failed to encode FTQ blobs\n");
        return 1;
    }
    std::vector<uint8_t> packed(bg.size() + bu.size() + bd.size());
    std::memcpy(packed.data(), bg.data(), bg.size());
    std::memcpy(packed.data() + bg.size(), bu.data(), bu.size());
    std::memcpy(packed.data() + bg.size() + bu.size(), bd.data(), bd.size());

    const size_t up_off = bg.size();
    const size_t down_off = bg.size() + bu.size();

    std::vector<float> x0(N_EMBD, 0.5f), x1(N_EMBD, -0.25f);
    for (uint32_t i = 0; i < N_EMBD; ++i) {
        x0[i] = 0.25f * std::cos((float) i * 0.4f);
        x1[i] = -0.35f * std::sin((float) i * 0.3f);
    }
    const float* x_ptrs[NT] = {x0.data(), x1.data()};

    std::vector<float> ff_full0(N_FF, 0.0f), ff_full1(N_FF, 0.0f);
    float* ff_full_ptrs[NT] = {ff_full0.data(), ff_full1.data()};
    strata::kernels::ftq_cpu_moe_gu(packed.data(), packed.size(), up_off, x_ptrs, NT, ff_full_ptrs, 0, (int) N_FF);

    constexpr float SENTINEL = -777.0f;
    std::vector<float> ff_split0(N_FF, SENTINEL), ff_split1(N_FF, SENTINEL);
    float* ff_split_ptrs[NT] = {ff_split0.data(), ff_split1.data()};
    strata::kernels::ftq_cpu_moe_gu(packed.data(), packed.size(), up_off, x_ptrs, NT, ff_split_ptrs, 0, 16);
    for (uint32_t r = 16; r < N_FF; ++r) {
        if (ff_split0[r] != SENTINEL || ff_split1[r] != SENTINEL) {
            std::fprintf(stderr, "ftq_bridge_slice_test: gu slice [0,16) overwrote sentinel\n");
            return 1;
        }
    }
    strata::kernels::ftq_cpu_moe_gu(packed.data(), packed.size(), up_off, x_ptrs, NT, ff_split_ptrs, 16, (int) N_FF);
    for (uint32_t r = 0; r < N_FF; ++r) {
        if (std::fabs(ff_split0[r] - ff_full0[r]) > 1e-6f ||
            std::fabs(ff_split1[r] - ff_full1[r]) > 1e-6f) {
            std::fprintf(stderr, "ftq_bridge_slice_test: gu slice mismatch at row %u\n", r);
            return 1;
        }
    }

    const float* h_ptrs[NT] = {ff_full0.data(), ff_full1.data()};
    std::vector<float> out_full0(N_EMBD, 0.0f), out_full1(N_EMBD, 0.0f);
    float* out_full_ptrs[NT] = {out_full0.data(), out_full1.data()};
    strata::kernels::ftq_cpu_moe_down(packed.data(), packed.size(), up_off, down_off,
                                      h_ptrs, NT, out_full_ptrs, 0, (int) N_EMBD);

    std::vector<float> out_split0(N_EMBD, SENTINEL), out_split1(N_EMBD, SENTINEL);
    float* out_split_ptrs[NT] = {out_split0.data(), out_split1.data()};
    strata::kernels::ftq_cpu_moe_down(packed.data(), packed.size(), up_off, down_off,
                                      h_ptrs, NT, out_split_ptrs, 0, 16);
    strata::kernels::ftq_cpu_moe_down(packed.data(), packed.size(), up_off, down_off,
                                      h_ptrs, NT, out_split_ptrs, 16, (int) N_EMBD);
    for (uint32_t r = 0; r < N_EMBD; ++r) {
        if (std::fabs(out_split0[r] - out_full0[r]) > 1e-6f ||
            std::fabs(out_split1[r] - out_full1[r]) > 1e-6f) {
            std::fprintf(stderr, "ftq_bridge_slice_test: down slice mismatch at row %u\n", r);
            return 1;
        }
    }

    std::printf("ftq_bridge_slice_test: OK\n");
    return 0;
}
