#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

int8_t *Conv2d_im2col(int8_t *input_block, int8_t *kernel_block,
                      int16_t *bias, int32_t out_C, int32_t kernel_C,
                      int32_t in_H, int32_t in_W,
                      int32_t kernel_H, int32_t kernel_W,
                      int32_t stride, int32_t pad_H, int32_t pad_W,
                      int32_t cutbit);

static const int kInChannels = 16;
static const int kOutChannels = 16;
static const int kInputHeight = 16;
static const int kInputWidth = 16;
static const int kKernelHeight = 3;
static const int kKernelWidth = 3;
static const int kStride = 1;
static const int kPadding = 0;
static const int kOutputHeight = 14;
static const int kOutputWidth = 14;
static const int kOutputSpatial = kOutputHeight * kOutputWidth;
static const int kOutputSpatialPadded = 208;
static const int kKernelDepth =
    kInChannels * kKernelHeight * kKernelWidth;
static const int kFlows = kKernelDepth / 16;

static int8_t expected[kOutChannels * kOutputSpatial];
static int16_t bias_data[kOutChannels] __attribute__((aligned(16)));

static int input_index(int channel, int row, int col)
{
    return (channel * kInputHeight + row) * kInputWidth + col;
}

static int kernel_index(int out_channel, int depth)
{
    return out_channel * kKernelDepth + depth;
}

static int8_t input_value(int channel, int row, int col)
{
    return (int8_t)(((channel * 5 + row * 3 + col * 2) % 9) - 4);
}

static int selected_depth(int out_channel, int flow)
{
    return flow * 16 + ((out_channel * 3 + flow * 5) & 15);
}

static int8_t kernel_gain(int out_channel, int flow)
{
    return ((out_channel + flow) & 1) ? -1 : 1;
}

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

void main()
{
    const int input_size = kInChannels * kInputHeight * kInputWidth;
    const int kernel_size = kOutChannels * kKernelDepth;
    const int16_t cutbit = 0;

    malloc_initial();
    printf_("Conv aligned p0s1 formal test start\n");
    printf_("input=[%d,%d,%d] kernel=3x3 padding=%d stride=%d output=[%d,%d,%d]\n",
            kInChannels, kInputHeight, kInputWidth,
            kPadding, kStride,
            kOutChannels, kOutputHeight, kOutputWidth);

    int8_t *input = (int8_t *)malloc(input_size);
    int8_t *kernel = (int8_t *)malloc(kernel_size);
    if (input == 0 || kernel == 0) {
        printf_("CONV_ALIGNED_P0S1 FAIL: input allocation failed\n");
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
                    input_value(channel, row, col);
            }
        }
    }

    for (int index = 0; index < kernel_size; ++index) {
        kernel[index] = 0;
    }

    for (int out_channel = 0; out_channel < kOutChannels; ++out_channel) {
        bias_data[out_channel] = (int16_t)((out_channel % 5) - 2);
        for (int flow = 0; flow < kFlows; ++flow) {
            const int depth = selected_depth(out_channel, flow);
            kernel[kernel_index(out_channel, depth)] =
                kernel_gain(out_channel, flow);
        }

        for (int out_row = 0; out_row < kOutputHeight; ++out_row) {
            for (int out_col = 0; out_col < kOutputWidth; ++out_col) {
                int sum = bias_data[out_channel];
                for (int flow = 0; flow < kFlows; ++flow) {
                    const int depth = selected_depth(out_channel, flow);
                    const int in_channel = depth / 9;
                    const int kernel_offset = depth % 9;
                    const int kernel_row = kernel_offset / 3;
                    const int kernel_col = kernel_offset % 3;
                    sum += (int)kernel_gain(out_channel, flow) *
                           (int)input[input_index(in_channel,
                                                  out_row * kStride + kernel_row,
                                                  out_col * kStride + kernel_col)];
                }
                expected[out_channel * kOutputSpatial +
                         out_row * kOutputWidth + out_col] = saturate_i8(sum);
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
    int checked = 0;
    if (result == 0) {
        failures = 1;
        printf_("CONV_ALIGNED_P0S1 FAIL: Conv2d_im2col returned null\n");
    } else {
        for (int out_channel = 0; out_channel < kOutChannels; ++out_channel) {
            for (int spatial = 0; spatial < kOutputSpatial; ++spatial) {
                const int8_t expected_value =
                    expected[out_channel * kOutputSpatial + spatial];
                const int8_t actual =
                    result[out_channel * kOutputSpatialPadded + spatial];
                if (actual != expected_value) {
                    if (failures < 8) {
                        printf_("CONV_ALIGNED_P0S1 mismatch: oc=%d row=%d col=%d expected=%d actual=%d\n",
                                out_channel,
                                spatial / kOutputWidth,
                                spatial % kOutputWidth,
                                expected_value, actual);
                    }
                    ++failures;
                }
                ++checked;
            }
        }
    }

    if (failures == 0) {
        printf_("CONV_ALIGNED_P0S1 PASS: mismatch=0 checked=%d flows=%d spatial_tiles=%d samples=[%d,%d,%d]\n",
                checked, kFlows, kOutputSpatialPadded / 16,
                result[0],
                result[kOutputWidth + 1],
                result[(kOutChannels - 1) * kOutputSpatialPadded +
                       kOutputSpatial - 1]);
    } else {
        printf_("CONV_ALIGNED_P0S1 FAIL: mismatches=%d checked=%d\n",
                failures, checked);
    }

    if (result != 0) {
        free(result);
    }
    free(input);
    free(kernel);
    finish_npu();
}
