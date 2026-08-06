// APP matrix-operator regression: one int8 SAU branch for GEMM and Conv2D.
#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "stdlib/time.hpp"

extern "C" int8_t* Kui_Gemm(int8_t* a, int8_t* b, int16_t* bias,
                              int16_t* div, int M, int K, int N, int clip);
extern "C" int8_t* Kui_Conv(int8_t* input,
                              int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                              int8_t* kernel,
                              int32_t out_C, int32_t kernel_C,
                              int32_t kernel_H, int32_t kernel_W,
                              int16_t* bias, int32_t bias_len,
                              int32_t stride, int32_t pad_H, int32_t pad_W,
                              int16_t* scale, int32_t scale_n);

namespace {

// Volatile keeps this bare-metal build from lowering the fixed-size copies to
// libc memcpy through an unrelocated .iplt entry.
alignas(16) volatile const int8_t kGemmA[3 * 5] = {
     1,  2, 3,  4, 5,
    -1,  0, 1,  2, 3,
     2, -2, 2, -2, 2
};
// Kui_Gemm's unpadded branch consumes B in logical [N, K] order.
alignas(16) volatile const int8_t kGemmB[4 * 5] = {
     1,  0,  0,  0, 0,
     0,  1,  0,  1, 0,
    -1, -1, -1, -1,-1,
     1,  2,  3,  4, 5
};
alignas(16) volatile const int16_t kGemmBias[4] = {1, -2, 3, 0};

int8_t saturate_i8(int32_t value)
{
    if (value > 127) {
        return 127;
    }
    if (value < -128) {
        return -128;
    }
    return (int8_t)value;
}

bool run_gemm_test()
{
    constexpr int kM = 3;
    constexpr int kK = 5;
    constexpr int kN = 4;
    constexpr int kOutputCount = kM * kN;

    int8_t* a = (int8_t*)malloc(kM * kK * sizeof(int8_t));
    int8_t* b = (int8_t*)malloc(kN * kK * sizeof(int8_t));
    int16_t* bias = (int16_t*)malloc(kN * sizeof(int16_t));
    if (a == nullptr || b == nullptr || bias == nullptr) {
        printf_("APP_GEMM_ALLOC_FAIL a=%p b=%p bias=%p\n", a, b, bias);
        if (a != nullptr) free(a);
        if (b != nullptr) free(b);
        if (bias != nullptr) free(bias);
        return false;
    }
    for (int i = 0; i < kM * kK; ++i) a[i] = kGemmA[i];
    for (int i = 0; i < kN * kK; ++i) b[i] = kGemmB[i];
    for (int i = 0; i < kN; ++i) bias[i] = kGemmBias[i];

    alignas(16) int16_t div[8] = {0};
    printf_("APP_GEMM_TEST_BEGIN shape=%dx%dx%d a=%p b=%p bias=%p\n",
            kM, kK, kN, a, b, bias);
    uint32_t begin_cycles = (uint32_t)time();
    int8_t* output = Kui_Gemm(a, b, bias, div, kM, kK, kN, 0);
    uint32_t end_cycles = (uint32_t)time();

    int mismatches = 0;
    if (output == nullptr) {
        printf_("APP_GEMM_NULL_OUTPUT\n");
        mismatches = kOutputCount;
    } else {
        for (int m = 0; m < kM; ++m) {
            for (int n = 0; n < kN; ++n) {
                int32_t expected = kGemmBias[n];
                for (int k = 0; k < kK; ++k) {
                    expected += (int32_t)kGemmA[m * kK + k] *
                                (int32_t)kGemmB[n * kK + k];
                }
                int8_t golden = saturate_i8(expected);
                int index = m * kN + n;
                if (output[index] != golden) {
                    ++mismatches;
                    printf_("APP_GEMM_MISMATCH index=%d golden=%d actual=%d\n",
                            index, golden, output[index]);
                }
            }
        }
        free(output);
    }
    // Kui_Gemm owns and frees A; B and bias remain caller-owned.
    free(b);
    free(bias);

    printf_("APP_GEMM_CPU_INTERVAL cycles=%u\n", end_cycles - begin_cycles);
    printf_("APP_GEMM_RESULT %s mismatches=%d compared=%d\n",
            mismatches == 0 ? "PASS" : "FAIL", mismatches, kOutputCount);
    return mismatches == 0;
}

bool run_conv2d_test()
{
    constexpr int kInC = 1;
    constexpr int kInH = 3;
    constexpr int kInW = 16;
    constexpr int kOutC = 16;
    constexpr int kKernel = 3;
    constexpr int kStride = 1;
    constexpr int kPadding = 1;
    constexpr int kOutH = 3;
    constexpr int kOutW = 16;
    constexpr int kInputCount = kInC * kInH * kInW;
    constexpr int kWeightCount = kInC * kKernel * kKernel * kOutC;
    constexpr int kOutputCount = kOutC * kOutH * kOutW;

    int8_t* input = (int8_t*)malloc(kInputCount * sizeof(int8_t));
    int8_t* kernel = (int8_t*)malloc(kWeightCount * sizeof(int8_t));
    int16_t* bias = (int16_t*)malloc(kOutC * sizeof(int16_t));
    if (input == nullptr || kernel == nullptr || bias == nullptr) {
        printf_("APP_CONV2D_ALLOC_FAIL input=%p kernel=%p bias=%p\n",
                input, kernel, bias);
        if (input != nullptr) free(input);
        if (kernel != nullptr) free(kernel);
        if (bias != nullptr) free(bias);
        return false;
    }

    for (int i = 0; i < kInputCount; ++i) {
        input[i] = (int8_t)((i % 7) - 3);
    }
    // SAU Conv2D kernel layout: [in_C, KH, KW, out_C].
    for (int ky = 0; ky < kKernel; ++ky) {
        for (int kx = 0; kx < kKernel; ++kx) {
            for (int oc = 0; oc < kOutC; ++oc) {
                int index = (ky * kKernel + kx) * kOutC + oc;
                kernel[index] = (int8_t)(((oc + ky * kKernel + kx) % 3) - 1);
            }
        }
    }
    for (int oc = 0; oc < kOutC; ++oc) {
        bias[oc] = (int16_t)((oc % 3) - 1);
    }

    alignas(16) int16_t scale[8] = {0};
    printf_("APP_CONV2D_TEST_BEGIN input=1x%dx%dx%d kernel=%dx%dx%dx%d input_addr=%p kernel_addr=%p\n",
            kInC, kInH, kInW, kOutC, kInC, kKernel, kKernel,
            input, kernel);
    uint32_t begin_cycles = (uint32_t)time();
    int8_t* output = Kui_Conv(input, 1, kInC, kInH, kInW,
                              kernel, kOutC, kInC, kKernel, kKernel,
                              bias, kOutC, kStride, kPadding, kPadding,
                              scale, 1);
    uint32_t end_cycles = (uint32_t)time();

    int mismatches = 0;
    if (output == nullptr) {
        printf_("APP_CONV2D_NULL_OUTPUT\n");
        mismatches = kOutputCount;
    } else {
        for (int oc = 0; oc < kOutC; ++oc) {
            for (int oh = 0; oh < kOutH; ++oh) {
                for (int ow = 0; ow < kOutW; ++ow) {
                    int32_t expected = bias[oc];
                    for (int ky = 0; ky < kKernel; ++ky) {
                        int ih = oh + ky - kPadding;
                        if (ih < 0 || ih >= kInH) continue;
                        for (int kx = 0; kx < kKernel; ++kx) {
                            int iw = ow + kx - kPadding;
                            if (iw < 0 || iw >= kInW) continue;
                            int input_index = ih * kInW + iw;
                            int kernel_index = (ky * kKernel + kx) * kOutC + oc;
                            expected += (int32_t)input[input_index] *
                                        (int32_t)kernel[kernel_index];
                        }
                    }
                    int index = (oc * kOutH + oh) * kOutW + ow;
                    int8_t golden = saturate_i8(expected);
                    if (output[index] != golden) {
                        ++mismatches;
                        if (mismatches <= 16) {
                            printf_("APP_CONV2D_MISMATCH index=%d golden=%d actual=%d\n",
                                    index, golden, output[index]);
                        }
                    }
                }
            }
        }
        free(output);
    }
    free(input);
    free(kernel);
    free(bias);

    printf_("APP_CONV2D_CPU_INTERVAL cycles=%u\n", end_cycles - begin_cycles);
    printf_("APP_CONV2D_RESULT %s mismatches=%d compared=%d\n",
            mismatches == 0 ? "PASS" : "FAIL", mismatches, kOutputCount);
    return mismatches == 0;
}

}  // namespace

void main()
{
    malloc_initial();
    bool gemm_pass = run_gemm_test();
    bool conv2d_pass = run_conv2d_test();
    printf_("APP_MATRIX_RESULT %s gemm=%s conv2d=%s\n",
            gemm_pass && conv2d_pass ? "PASS" : "FAIL",
            gemm_pass ? "PASS" : "FAIL",
            conv2d_pass ? "PASS" : "FAIL");

    // main_config.py uses ebreak as the APP-flow termination point.
    asm volatile("ebreak");
    while (1) {
    }
}
