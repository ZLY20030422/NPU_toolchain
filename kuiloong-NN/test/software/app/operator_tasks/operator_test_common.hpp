#ifndef KUILOONG_OPERATOR_TEST_COMMON_HPP
#define KUILOONG_OPERATOR_TEST_COMMON_HPP

#include "stdint.h"
#include "stdlib/malloc.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/time.hpp"
#include "common/xcvnn.hpp"

// Implementations are compiled once by acenn/wrapper/npu_wapper_if.cpp.
// Keep declarations here to avoid including definition-style ACENN headers in
// the test translation unit and creating duplicate linker symbols.
int8_t *Gemm_i8_unpadded_packedB(int8_t *input_blockA, int8_t *input_blockB,
                                 int16_t *input_bias, int M, int K, int N,
                                 int16_t cutbit);
int8_t *Conv2d(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
               int32_t out_C, int32_t in_C, int32_t in_H, int32_t in_W,
               int32_t kernel_H, int32_t Stride, int32_t padding, int32_t Cutbit);

namespace operator_test {

static int8_t saturate_i8(int32_t value)
{
    if (value > 127) return 127;
    if (value < -128) return -128;
    return (int8_t)value;
}

static void stop_simulator(bool pass)
{
    printf_("OPERATOR_TASK_FINAL %s\n", pass ? "PASS" : "FAIL");
    asm volatile("ebreak");
    while (1) {}
}

static bool run_matmul_case(int M, int K, int N)
{
    const int a_count = M * K;
    const int b_count = K * N;
    const int d_count = M * N;
    int8_t *a = (int8_t *)malloc((uintptr_t)a_count);
    int8_t *b = (int8_t *)malloc((uintptr_t)b_count);
    int8_t *golden = (int8_t *)malloc((uintptr_t)d_count);
    if (a == NULL || b == NULL || golden == NULL) {
        printf_("MATMUL_ALLOC_FAIL M=%d K=%d N=%d\n", M, K, N);
        if (a != NULL) free(a);
        if (b != NULL) free(b);
        if (golden != NULL) free(golden);
        return false;
    }
    for (int i = 0; i < a_count; ++i) a[i] = (int8_t)((i % 3) - 1);
    // Sparse deterministic B keeps the unshifted int8 result away from overflow.
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            b[k * N + n] = (int8_t)(((k + 3 * n) % 31 == 0) ? 1 : 0);
        }
    }

    uint32_t ref_begin = (uint32_t)time();
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int32_t acc = 0;
            // B is non-zero only when (k + 3*n) is divisible by 31.
            const int first_k = (31 - ((3 * n) % 31)) % 31;
            for (int k = first_k; k < K; k += 31) {
                acc += (int32_t)a[m * K + k] * (int32_t)b[k * N + n];
            }
            golden[m * N + n] = saturate_i8(acc);
        }
    }
    uint32_t ref_cycles = (uint32_t)time() - ref_begin;

    uint32_t sau_begin = (uint32_t)time();
    int8_t *output = Gemm_i8_unpadded_packedB(a, b, NULL, M, K, N, 0);
    kuiloong_ace_sau_wait_idle();
    uint32_t sau_cycles = (uint32_t)time() - sau_begin;
    int mismatches = 0;
    if (output == NULL) {
        mismatches = d_count;
    } else {
        for (int i = 0; i < d_count; ++i) {
            if (output[i] != golden[i]) {
                if (mismatches < 8) {
                    printf_("MATMUL_MISMATCH index=%d expected=%d actual=%d\n",
                            i, golden[i], output[i]);
                }
                ++mismatches;
            }
        }
    }
    printf_("MATMUL_RESULT M=%d K=%d N=%d REF_CYCLES=%u SAU_CYCLES=%u %s mismatches=%d\n",
            M, K, N, ref_cycles, sau_cycles, mismatches == 0 ? "PASS" : "FAIL", mismatches);
    free(b);
    free(golden);
    if (output != NULL) free(output);
    // The selected GEMM ABI owns A; do not double-free it.
    return mismatches == 0;
}

static int conv_output_size(int input, int padding, int stride)
{
    return (input + 2 * padding - 3) / stride + 1;
}

static bool run_conv_case(int H, int W, int padding, int stride)
{
    const int C = 16;
    const int O = 16;
    const int KH = 3;
    const int out_h = conv_output_size(H, padding, stride);
    const int out_w = conv_output_size(W, padding, stride);
    const int input_count = C * H * W;
    const int kernel_count = C * KH * KH * O;
    const int output_count = O * out_h * out_w;
    int8_t *input = (int8_t *)malloc((uintptr_t)input_count);
    int8_t *kernel = (int8_t *)malloc((uintptr_t)kernel_count);
    int16_t *bias = (int16_t *)malloc((uintptr_t)O * sizeof(int16_t));
    int8_t *golden = (int8_t *)malloc((uintptr_t)output_count);
    if (input == NULL || kernel == NULL || bias == NULL || golden == NULL) {
        printf_("CONV_ALLOC_FAIL H=%d W=%d p=%d s=%d\n", H, W, padding, stride);
        if (input != NULL) free(input);
        if (kernel != NULL) free(kernel);
        if (bias != NULL) free(bias);
        if (golden != NULL) free(golden);
        return false;
    }
    for (int i = 0; i < input_count; ++i) input[i] = (int8_t)((i % 7) - 3);
    for (int i = 0; i < kernel_count; ++i) kernel[i] = 0;
    for (int oc = 0; oc < O; ++oc) {
        // ACENN layout is [input_channel][kernel_y][kernel_x][output_channel].
        int ic = oc;
        int ky = oc % 3;
        int kx = (oc / 3) % 3;
        kernel[((ic * KH + ky) * KH + kx) * O + oc] = 1;
        bias[oc] = (int16_t)((oc % 3) - 1);
    }

    uint32_t ref_begin = (uint32_t)time();
    for (int oc = 0; oc < O; ++oc) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {
                int32_t acc = bias[oc];
                // The deterministic kernel has exactly one non-zero tap per OC.
                const int ic = oc;
                const int ky = oc % 3;
                const int kx = (oc / 3) % 3;
                const int ih = oh * stride + ky - padding;
                const int iw = ow * stride + kx - padding;
                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    acc += input[(ic * H + ih) * W + iw];
                }
                golden[(oc * out_h + oh) * out_w + ow] = saturate_i8(acc);
            }
        }
    }
    uint32_t ref_cycles = (uint32_t)time() - ref_begin;

    uint32_t sau_begin = (uint32_t)time();
    int8_t *output = Conv2d(input, kernel, bias, O, C, H, W, KH, stride, padding, 0);
    kuiloong_ace_sau_wait_idle();
    uint32_t sau_cycles = (uint32_t)time() - sau_begin;
    int mismatches = 0;
    if (output == NULL) {
        mismatches = output_count;
    } else {
        for (int i = 0; i < output_count; ++i) {
            if (output[i] != golden[i]) {
                if (mismatches < 8) {
                    printf_("CONV_MISMATCH index=%d expected=%d actual=%d\n",
                            i, golden[i], output[i]);
                }
                ++mismatches;
            }
        }
    }
    const int aligned_w = ((W + 15) / 16) * 16;
    printf_("CONV_RESULT C=%d H=%d W=%d p=%d s=%d OUT=%dx%d BUS_EFF=%d/%d REF_CYCLES=%u SAU_CYCLES=%u %s mismatches=%d\n",
            C, H, W, padding, stride, out_h, out_w, W, aligned_w,
            ref_cycles, sau_cycles, mismatches == 0 ? "PASS" : "FAIL", mismatches);
    free(input);
    free(kernel);
    free(bias);
    free(golden);
    if (output != NULL) free(output);
    return mismatches == 0;
}

}  // namespace operator_test

#endif
