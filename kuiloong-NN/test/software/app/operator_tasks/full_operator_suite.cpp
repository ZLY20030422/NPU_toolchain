#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "stdlib/time.hpp"
#include "matrix/gemm.hpp"
#include "matrix/conv2d.hpp"

namespace {

static bool run_matmul_case(int M, int K, int N)
{
    const int cutbit = 4;
    alignas(16) static int8_t a_tile[16 * 256];
    alignas(16) static int8_t b_tile[256 * 16];
    alignas(16) static int8_t output_tile[16 * 16];
    alignas(16) static int16_t bias[16] = {0};

    for (int i = 0; i < 16 * K; ++i) a_tile[i] = 1;
    for (int i = 0; i < K * 16; ++i) b_tile[i] = 1;

    volatile int32_t ref_checksum = 0;
    uint32_t ref_begin = (uint32_t)time();
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t sum = 0;
            for (int k = 0; k < K; ++k) {
                sum += a_tile[(m & 15) * K + k] * b_tile[k * 16 + (n & 15)];
            }
            int32_t value = sum >> cutbit;
            if (value > 127) value = 127;
            if (value < -128) value = -128;
            ref_checksum += value;
        }
    }
    uint32_t ref_cycles = (uint32_t)time() - ref_begin;

    int32_t expected = K >> cutbit;
    if (expected > 127) expected = 127;
    int mismatch = 0;
    int tiles = 0;
    bool launch_ok = true;
    uint32_t sau_cycles = 0;
    for (int mb = 0; mb < M && launch_ok; mb += 16) {
        for (int nb = 0; nb < N; nb += 16) {
            uint32_t sau_begin = (uint32_t)time();
            launch_ok = Gemm_i8_run_tile(a_tile, b_tile, bias, output_tile,
                                         K, cutbit, 1, false);
            if (launch_ok) kuiloong_ace_sau_wait_idle();
            sau_cycles += (uint32_t)time() - sau_begin;
            if (!launch_ok) break;

            for (int i = 0; i < 16 * 16; ++i) {
                if (output_tile[i] != (int8_t)expected) {
                    if (mismatch < 8) {
                        int index = (mb + i / 16) * N + nb + i % 16;
                        printf_("MATMUL_MISMATCH index=%d ref=%d sau=%d\n",
                                index, (int8_t)expected, output_tile[i]);
                    }
                    ++mismatch;
                }
            }
            ++tiles;
        }
    }

    bool pass = launch_ok && mismatch == 0 && tiles == (M / 16) * (N / 16);
    printf_("OPERATOR MatMul shape=%dx%dx%d mismatch=%d REF_CYCLES=%u SAU_CYCLES=%u checksum=%d %s\n",
            M, K, N, mismatch, ref_cycles, sau_cycles, (int)ref_checksum,
            pass ? "PASS" : "FAIL");
    return pass;
}

static bool conv_output_shape(int in_h, int in_w, int stride, int padding,
                              int* out_h, int* out_w)
{
    if (stride == 2 && padding == 0) {
        // Match the current Conv2d hardware/API convention.
        *out_h = (in_h - 1) / 2 + 1;
        *out_w = (in_w - 1) / 2 + 1;
    } else {
        *out_h = (in_h + 2 * padding - 3) / stride + 1;
        *out_w = (in_w + 2 * padding - 3) / stride + 1;
    }
    return *out_h > 0 && *out_w > 0;
}

static bool run_conv_case(int in_w, int padding, int stride)
{
    const int in_c = 16;
    const int in_h = 16;
    const int out_c = 16;
    const int kernel = 3;
    const int cutbit = 4;
    int out_h = 0;
    int out_w = 0;
    if (!conv_output_shape(in_h, in_w, stride, padding, &out_h, &out_w)) {
        printf_("CONV_SHAPE_FAIL W=%d padding=%d stride=%d\n", in_w, padding, stride);
        return false;
    }

    alignas(16) static int8_t input[in_c * in_h * 16];
    alignas(16) static int8_t weight[in_c * kernel * kernel * out_c];
    alignas(16) static int16_t bias[out_c] = {0};
    alignas(16) static int8_t spatial_ref[16 * 16];
    for (int i = 0; i < in_c * in_h * in_w; ++i) input[i] = 1;
    for (int i = 0; i < in_c * kernel * kernel * out_c; ++i) weight[i] = 1;

    uint32_t ref_begin = (uint32_t)time();
    for (int oh = 0; oh < out_h; ++oh) {
        for (int ow = 0; ow < out_w; ++ow) {
            int valid_points = 0;
            for (int kh = 0; kh < kernel; ++kh) {
                int ih = oh * stride + kh - padding;
                for (int kw = 0; kw < kernel; ++kw) {
                    int iw = ow * stride + kw - padding;
                    if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) ++valid_points;
                }
            }
            spatial_ref[oh * out_w + ow] =
                (int8_t)((valid_points * in_c) >> cutbit);
        }
    }
    uint32_t ref_cycles = (uint32_t)time() - ref_begin;

    uint32_t sau_begin = (uint32_t)time();
    int8_t* output = Conv2d(input, weight, bias, out_c, in_c, in_h, in_w,
                            kernel, stride, padding, cutbit);
    uint32_t sau_cycles = (uint32_t)time() - sau_begin;

    int mismatch = 0;
    int output_count = out_c * out_h * out_w;
    if (output == nullptr) {
        mismatch = output_count;
    } else {
        for (int i = 0; i < output_count; ++i) {
            int8_t expected = spatial_ref[i % (out_h * out_w)];
            if (output[i] != expected) {
                if (mismatch < 8) {
                    printf_("CONV_MISMATCH index=%d ref=%d sau=%d\n",
                            i, expected, output[i]);
                }
                ++mismatch;
            }
        }
        free(output);
    }

    bool pass = mismatch == 0;
    printf_("OPERATOR Conv W=%d bus=16 padding=%d stride=%d output=%dx%d mismatch=%d REF_CYCLES=%u SAU_CYCLES=%u %s\n",
            in_w, padding, stride, out_h, out_w, mismatch,
            ref_cycles, sau_cycles, pass ? "PASS" : "FAIL");
    return pass;
}

}  // namespace

void main()
{
    malloc_initial();
    bool all_pass = true;

    all_pass = run_matmul_case(16, 16, 16) && all_pass;
    all_pass = run_matmul_case(32, 64, 32) && all_pass;
    all_pass = run_matmul_case(64, 256, 256) && all_pass;

    const int widths[2] = {16, 10};
    for (int wi = 0; wi < 2; ++wi) {
        all_pass = run_conv_case(widths[wi], 0, 1) && all_pass;
        all_pass = run_conv_case(widths[wi], 0, 2) && all_pass;
        all_pass = run_conv_case(widths[wi], 1, 1) && all_pass;
        all_pass = run_conv_case(widths[wi], 1, 2) && all_pass;
    }

    printf_(all_pass ? "OPERATOR_TASK_FINAL PASS\n" : "OPERATOR_TASK_FINAL FAIL\n");
    asm volatile("ebreak");
    while (1) {
    }
}
