#include "stdint.h"
#include "stdlib/malloc.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/time.hpp"
#include "common/xcvnn.hpp"

// ACENN headers contain definitions and are compiled once by the wrapper.
// Keep only ABI declarations in the test translation unit.
int8_t *Dwconv(int8_t *input, int in_C, int in_H, int in_W,
               int8_t *kernel, int16_t *bias,
               int stride, int padding, int cutbit,
               bool free_input, bool free_kernel);
int8_t *Pwconv2d(int8_t *input, int8_t *kernel,
                 int out_C, int in_C, int in_H, int in_W,
                 int16_t *bias, int stride, int pad_H, int pad_W,
                 int cutbit);
bool Padding2d(const int8_t *input, int8_t *output,
               int32_t in_C, int32_t in_H, int32_t in_W,
               int32_t pad_top, int32_t pad_bottom,
               int32_t pad_left, int32_t pad_right,
               int8_t value);

typedef struct SoftmaxRuntimeConfig {
    int diff_scale_shift;
    int lut_id;
    int input_div_shift;
} SoftmaxRuntimeConfig;

void Softmax8_out_runtime(int8_t *input, int M, int N,
                          int8_t *output, int8_t *workspace,
                          const SoftmaxRuntimeConfig *config);

namespace task_9_1_9_7 {

static int8_t saturate_shift(int32_t value, int cutbit)
{
    if (cutbit > 0) value >>= cutbit;
    if (value > 127) return 127;
    if (value < -128) return -128;
    return (int8_t)value;
}

static int output_size(int input, int kernel, int padding, int stride)
{
    return (input + 2 * padding - kernel) / stride + 1;
}

static void finish(bool pass)
{
    printf_("DW_PW_SOFTMAX_PADDING_FINAL %s\n", pass ? "PASS" : "FAIL");
    asm volatile("ebreak");
    while (1) {}
}

static bool test_padding()
{
    const int C = 2, H = 2, W = 3;
    const int PT = 1, PB = 2, PL = 2, PR = 1;
    const int OH = H + PT + PB, OW = W + PL + PR;
    int8_t input[C * H * W];
    int8_t output[C * OH * OW];
    for (int i = 0; i < C * H * W; ++i) input[i] = (int8_t)(i + 1);
    if (!Padding2d(input, output, C, H, W, PT, PB, PL, PR, -7)) return false;

    int mismatches = 0;
    for (int c = 0; c < C; ++c) {
        for (int h = 0; h < OH; ++h) {
            for (int w = 0; w < OW; ++w) {
                int8_t expected = -7;
                if (h >= PT && h < PT + H && w >= PL && w < PL + W) {
                    expected = input[(c * H + h - PT) * W + w - PL];
                }
                if (output[(c * OH + h) * OW + w] != expected) ++mismatches;
            }
        }
    }
    printf_("PADDING_RESULT pads=%d,%d,%d,%d OUT=%dx%d %s mismatches=%d\n",
            PT, PB, PL, PR, OH, OW, mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches == 0;
}

static bool test_dw(int padding, int stride)
{
    const int C = 3, H = 7, W = 9, K = 3, CUT = 1;
    const int OH = output_size(H, K, padding, stride);
    const int OW = output_size(W, K, padding, stride);
    const int input_count = C * H * W;
    int8_t *input = (int8_t *)malloc((uintptr_t)input_count);
    int8_t kernel[C * K * K];
    int16_t bias[C];
    int8_t golden[C * OH * OW];
    if (input == NULL) return false;
    for (int i = 0; i < input_count; ++i) input[i] = (int8_t)((i % 9) - 4);
    for (int i = 0; i < C * K * K; ++i) kernel[i] = 0;
    for (int c = 0; c < C; ++c) {
        kernel[c * 9 + (c + 3)] = (int8_t)(c + 1);
        bias[c] = (int16_t)(c - 1);
        const int kh = (c + 3) / 3;
        const int kw = (c + 3) % 3;
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                int32_t acc = bias[c];
                const int ih = oh * stride + kh - padding;
                const int iw = ow * stride + kw - padding;
                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    acc += input[(c * H + ih) * W + iw] * (c + 1);
                }
                golden[(c * OH + oh) * OW + ow] = saturate_shift(acc, CUT);
            }
        }
    }

    uint32_t begin = (uint32_t)time();
    int8_t *output = Dwconv(input, C, H, W, kernel, bias,
                            stride, padding, CUT, true, false);
    kuiloong_ace_sau_wait_idle();
    uint32_t cycles = (uint32_t)time() - begin;
    int mismatches = 0;
    if (output == NULL) {
        mismatches = C * OH * OW;
    } else {
        for (int i = 0; i < C * OH * OW; ++i) {
            if (output[i] != golden[i]) ++mismatches;
        }
        free(output);
    }
    printf_("DW_RESULT C=%d H=%d W=%d p=%d s=%d OUT=%dx%d CYCLES=%u %s mismatches=%d\n",
            C, H, W, padding, stride, OH, OW, cycles,
            mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches == 0;
}

static bool test_pw(int padding, int stride)
{
    const int IC = 16, OC = 16, H = 5, W = 7, CUT = 1;
    const int OH = output_size(H, 1, padding, stride);
    const int OW = output_size(W, 1, padding, stride);
    int8_t input[IC * H * W];
    int8_t kernel[IC * OC]; // required C x OC layout
    int16_t bias[OC];
    int8_t golden[OC * OH * OW];
    for (int i = 0; i < IC * H * W; ++i) input[i] = (int8_t)((i % 7) - 3);
    for (int i = 0; i < IC * OC; ++i) kernel[i] = 0;
    for (int oc = 0; oc < OC; ++oc) {
        kernel[(oc % IC) * OC + oc] = (int8_t)((oc % 3) + 1);
        bias[oc] = (int16_t)((oc % 5) - 2);
        for (int oh = 0; oh < OH; ++oh) {
            for (int ow = 0; ow < OW; ++ow) {
                const int ih = oh * stride - padding;
                const int iw = ow * stride - padding;
                int32_t acc = bias[oc];
                if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                    acc += input[((oc % IC) * H + ih) * W + iw] * ((oc % 3) + 1);
                }
                golden[(oc * OH + oh) * OW + ow] = saturate_shift(acc, CUT);
            }
        }
    }

    uint32_t begin = (uint32_t)time();
    int8_t *output = Pwconv2d(input, kernel, OC, IC, H, W, bias,
                              stride, padding, padding, CUT);
    kuiloong_ace_sau_wait_idle();
    uint32_t cycles = (uint32_t)time() - begin;
    int mismatches = 0;
    if (output == NULL) {
        mismatches = OC * OH * OW;
    } else {
        for (int i = 0; i < OC * OH * OW; ++i) {
            if (output[i] != golden[i]) ++mismatches;
        }
        free(output);
    }
    printf_("PW_RESULT IC=%d OC=%d H=%d W=%d p=%d s=%d OUT=%dx%d CYCLES=%u %s mismatches=%d\n",
            IC, OC, H, W, padding, stride, OH, OW, cycles,
            mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches == 0;
}

static bool test_softmax()
{
    const int M = 2, N = 5;
    int8_t input[M * N];
    // Assign at run time instead of using an aggregate constant.  With -Os,
    // GCC otherwise emits a glibc memcpy IFUNC call that is not part of the
    // freestanding simulator ABI.
    for (int i = 0; i < M * N; ++i) input[i] = 5;
    input[0] = -128;
    input[1] = -7;
    input[2] = 0;
    input[3] = 12;
    input[4] = 127;
    int8_t output[M * N];
    int8_t workspace[M + N];
    SoftmaxRuntimeConfig config = {0, 0, 0};
    Softmax8_out_runtime(input, M, N, output, workspace, &config);

    int mismatches = 0;
    for (int i = 1; i < N; ++i) {
        if (output[i] < output[i - 1]) ++mismatches;
    }
    // Equal logits must produce equal q0.7 probabilities (25 for N=5).
    for (int i = 0; i < N; ++i) {
        if (output[N + i] != 25) ++mismatches;
        if (output[i] < 0 || output[N + i] < 0) ++mismatches;
    }
    printf_("SOFTMAX_RESULT M=%d N=%d ROW1_SUM=%d ROW2_SUM=%d %s mismatches=%d\n",
            M, N,
            output[0] + output[1] + output[2] + output[3] + output[4],
            output[5] + output[6] + output[7] + output[8] + output[9],
            mismatches == 0 ? "PASS" : "FAIL", mismatches);
    return mismatches == 0;
}

} // namespace task_9_1_9_7

void main()
{
    malloc_initial();
    bool pass = true;
    printf_("DW_PW_SOFTMAX_PADDING_SUITE_BEGIN cases=10\n");
    pass = task_9_1_9_7::test_padding() && pass;
    for (int padding = 0; padding <= 1; ++padding) {
        for (int stride = 1; stride <= 2; ++stride) {
            pass = task_9_1_9_7::test_dw(padding, stride) && pass;
            pass = task_9_1_9_7::test_pw(padding, stride) && pass;
        }
    }
    pass = task_9_1_9_7::test_softmax() && pass;
    task_9_1_9_7::finish(pass);
}
