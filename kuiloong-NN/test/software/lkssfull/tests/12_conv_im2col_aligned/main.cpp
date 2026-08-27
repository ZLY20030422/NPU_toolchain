#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

// The implementation is compiled with the project wrapper.
int8_t *Conv2d_im2col(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
                      int32_t out_C, int32_t kernel_C,
                      int32_t in_H, int32_t in_W,
                      int32_t kernel_H, int32_t kernel_W,
                      int32_t stride, int32_t pad_H, int32_t pad_W,
                      int32_t cutbit);

static const int kInChannels = 16;
static const int kOutChannels = 16;
static const int kInputHeight = 4;
static const int kInputWidth = 4;
static const int kKernelHeight = 3;
static const int kKernelWidth = 3;
static const int kStride = 1;
static const int kPadding = 1;
static const int kOutputHeight = 4;
static const int kOutputWidth = 4;
static const int kOutputSpatial = kOutputHeight * kOutputWidth;

static int8_t expected[kOutChannels * kOutputSpatial];
static int16_t bias_data[kOutChannels] __attribute__((aligned(16)));

static int8_t saturate_i8(int value)
{
    if (value > 127) {
        return 127;
    }
    if (value < -128) {
        return -128;
    }
    return (int8_t)value;
}

static int input_index(int channel, int row, int col)
{
    return (channel * kInputHeight + row) * kInputWidth + col;
}

static int kernel_index(int out_channel, int in_channel, int kernel_row, int kernel_col)
{
    return (((out_channel * kInChannels + in_channel) * kKernelHeight + kernel_row) *
            kKernelWidth) + kernel_col;
}

void main()
{
    const int input_size = kInChannels * kInputHeight * kInputWidth;
    const int kernel_size = kOutChannels * kInChannels * kKernelHeight * kKernelWidth;
    const int16_t cutbit = 0;

    malloc_initial();
    printf_("Conv2d Im2Col aligned minimal test start\n");

    int8_t *input = (int8_t *)malloc(input_size);
    int8_t *kernel = (int8_t *)malloc(kernel_size);
    if (input == 0 || kernel == 0) {
        printf_("CONV_IM2COL FAIL: input allocation failed\n");
        if (input != 0) {
            free(input);
        }
        if (kernel != 0) {
            free(kernel);
        }
        finish_npu();
        return;
    }

    for (int channel = 0; channel < kInChannels; ++channel) {
        for (int row = 0; row < kInputHeight; ++row) {
            for (int col = 0; col < kInputWidth; ++col) {
                input[input_index(channel, row, col)] =
                    (int8_t)(((channel * 5 + row * 3 + col * 2) % 15) - 7);
            }
        }
    }

    for (int index = 0; index < kernel_size; ++index) {
        kernel[index] = 0;
    }
    for (int out_channel = 0; out_channel < kOutChannels; ++out_channel) {
        bias_data[out_channel] = (int16_t)((out_channel % 5) - 2);
        for (int kernel_row = 0; kernel_row < kKernelHeight; ++kernel_row) {
            for (int kernel_col = 0; kernel_col < kKernelWidth; ++kernel_col) {
                const int sign = ((out_channel + kernel_row * kKernelWidth + kernel_col) & 1) ? -1 : 1;
                kernel[kernel_index(out_channel, out_channel, kernel_row, kernel_col)] = (int8_t)sign;
            }
        }
    }

    for (int out_channel = 0; out_channel < kOutChannels; ++out_channel) {
        for (int out_row = 0; out_row < kOutputHeight; ++out_row) {
            for (int out_col = 0; out_col < kOutputWidth; ++out_col) {
                int sum = bias_data[out_channel];
                for (int in_channel = 0; in_channel < kInChannels; ++in_channel) {
                    for (int kernel_row = 0; kernel_row < kKernelHeight; ++kernel_row) {
                        for (int kernel_col = 0; kernel_col < kKernelWidth; ++kernel_col) {
                            const int input_row = out_row * kStride + kernel_row - kPadding;
                            const int input_col = out_col * kStride + kernel_col - kPadding;
                            if (input_row >= 0 && input_row < kInputHeight &&
                                input_col >= 0 && input_col < kInputWidth) {
                                sum += input[input_index(in_channel, input_row, input_col)] *
                                       kernel[kernel_index(out_channel, in_channel,
                                                           kernel_row, kernel_col)];
                            }
                        }
                    }
                }
                expected[out_channel * kOutputSpatial + out_row * kOutputWidth + out_col] =
                    saturate_i8(sum);
            }
        }
    }

    int8_t *result = Conv2d_im2col(input, kernel, bias_data,
                                   kOutChannels, kInChannels,
                                   kInputHeight, kInputWidth,
                                   kKernelHeight, kKernelWidth,
                                   kStride, kPadding, kPadding, cutbit);
    kuiloong_ace_sau_wait_idle();

    int failures = 0;
    if (result == 0) {
        failures = 1;
        printf_("CONV_IM2COL FAIL: Conv2d_im2col returned null\n");
    } else {
        for (int index = 0; index < kOutChannels * kOutputSpatial; ++index) {
            if (result[index] != expected[index]) {
                if (failures < 8) {
                    const int out_channel = index / kOutputSpatial;
                    const int spatial = index % kOutputSpatial;
                    printf_("CONV_IM2COL mismatch: oc=%d row=%d col=%d expected=%d actual=%d\n",
                            out_channel, spatial / kOutputWidth, spatial % kOutputWidth,
                            expected[index], result[index]);
                }
                ++failures;
            }
        }
    }

    if (failures == 0) {
        printf_("CONV_IM2COL PASS: output=[16,4,4] flow=9 oc0=[%d, %d, %d, %d] oc15_last=%d\n",
                result[0], result[1], result[4], result[5],
                result[15 * kOutputSpatial + 15]);
    } else {
        printf_("CONV_IM2COL FAIL: %d mismatches\n", failures);
    }

    if (result != 0) {
        free(result);
    }
    free(input);
    free(kernel);
    finish_npu();
}
