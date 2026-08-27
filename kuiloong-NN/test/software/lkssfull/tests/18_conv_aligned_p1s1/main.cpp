#include "stdint.h"
#include "stdlib/printf.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

extern "C" int Kui_Gemm_i8_Tile(int8_t *matrix_a,
                                  int8_t *matrix_b_packed,
                                  int16_t *bias,
                                  int8_t *output,
                                  int K,
                                  int cutbit);

static const int kInChannels = 16;
static const int kOutChannels = 16;
static const int kInputHeight = 16;
static const int kInputWidth = 16;
static const int kKernelHeight = 3;
static const int kKernelWidth = 3;
static const int kStride = 1;
static const int kPadding = 1;
static const int kOutputHeight = 16;
static const int kOutputWidth = 16;
static const int kOutputSpatial = kOutputHeight * kOutputWidth;
static const int kKernelDepth =
    kInChannels * kKernelHeight * kKernelWidth;
static const int kUnit = 16;
static const int kFlows = kKernelDepth / kUnit;
static const int kSpatialTiles = kOutputSpatial / kUnit;
static const int kBufferBytes =
    kInChannels * kInputHeight * kInputWidth +
    kUnit * kKernelDepth +
    kKernelDepth * kOutChannels +
    kOutChannels * (int)sizeof(int16_t) +
    kUnit * kOutChannels;

static int8_t input_data[kInChannels * kInputHeight * kInputWidth]
    __attribute__((aligned(16)));
static int8_t im2col_tile[kUnit * kKernelDepth]
    __attribute__((aligned(16)));
static int8_t kernel_packed[kKernelDepth * kOutChannels]
    __attribute__((aligned(16)));
static int16_t bias_data[kOutChannels] __attribute__((aligned(16)));
static int8_t output_tile[kUnit * kOutChannels]
    __attribute__((aligned(16)));

static int input_index(int channel, int row, int col)
{
    return (channel * kInputHeight + row) * kInputWidth + col;
}

static int8_t input_value(int channel, int row, int col)
{
    return (int8_t)(((channel * 5 + row * 3 + col * 2) % 9) - 4);
}

static int selected_depth(int flow)
{
    return flow * kUnit + ((flow * 5 + 3) & (kUnit - 1));
}

static int8_t kernel_gain(int out_channel, int flow)
{
    return ((out_channel * 3 + flow) & 1) ? -1 : 1;
}

static int8_t padded_input_value(int depth, int out_row, int out_col)
{
    const int in_channel = depth / 9;
    const int kernel_offset = depth % 9;
    const int kernel_row = kernel_offset / 3;
    const int kernel_col = kernel_offset % 3;
    const int input_row = out_row * kStride + kernel_row - kPadding;
    const int input_col = out_col * kStride + kernel_col - kPadding;

    if (input_row < 0 || input_row >= kInputHeight ||
        input_col < 0 || input_col >= kInputWidth) {
        return 0;
    }
    return input_data[input_index(in_channel, input_row, input_col)];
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

static void prepare_input_and_kernel()
{
    for (int channel = 0; channel < kInChannels; ++channel) {
        for (int row = 0; row < kInputHeight; ++row) {
            for (int col = 0; col < kInputWidth; ++col) {
                input_data[input_index(channel, row, col)] =
                    input_value(channel, row, col);
            }
        }
    }

    for (int out_channel = 0; out_channel < kOutChannels; ++out_channel) {
        bias_data[out_channel] = (int16_t)((out_channel % 5) - 2);
        for (int flow = 0; flow < kFlows; ++flow) {
            const int depth = selected_depth(flow);
            kernel_packed[depth * kOutChannels + out_channel] =
                kernel_gain(out_channel, flow);
        }
    }
}

static void prepare_im2col_tile(int spatial_base)
{
    for (int local_spatial = 0; local_spatial < kUnit; ++local_spatial) {
        const int spatial = spatial_base + local_spatial;
        const int out_row = spatial / kOutputWidth;
        const int out_col = spatial % kOutputWidth;
        for (int flow = 0; flow < kFlows; ++flow) {
            const int depth = selected_depth(flow);
            im2col_tile[local_spatial * kKernelDepth + depth] =
                padded_input_value(depth, out_row, out_col);
        }
    }
}

static int8_t expected_value(int out_channel, int out_row, int out_col)
{
    int sum = bias_data[out_channel];
    for (int flow = 0; flow < kFlows; ++flow) {
        const int depth = selected_depth(flow);
        sum += (int)kernel_gain(out_channel, flow) *
               (int)padded_input_value(depth, out_row, out_col);
    }
    return saturate_i8(sum);
}

void main()
{
    const int cutbit = 0;
    int failures = 0;
    int checked = 0;
    int8_t sample_first = 0;
    int8_t sample_middle = 0;
    int8_t sample_last = 0;

    printf_("Conv aligned p1s1 streamed formal test start\n");
    printf_("input=[%d,%d,%d] kernel=3x3 padding=%d stride=%d output=[%d,%d,%d]\n",
            kInChannels, kInputHeight, kInputWidth,
            kPadding, kStride,
            kOutChannels, kOutputHeight, kOutputWidth);
    prepare_input_and_kernel();

    for (int spatial_base = 0;
         spatial_base < kOutputSpatial;
         spatial_base += kUnit) {
        prepare_im2col_tile(spatial_base);
        if (!Kui_Gemm_i8_Tile(im2col_tile, kernel_packed, bias_data,
                              output_tile, kKernelDepth, cutbit)) {
            printf_("CONV_ALIGNED_P1S1 FAIL: SAU submit failed at spatial_tile=%d\n",
                    spatial_base / kUnit);
            finish_npu();
            return;
        }
        kuiloong_ace_sau_wait_idle();

        for (int local_spatial = 0; local_spatial < kUnit; ++local_spatial) {
            const int spatial = spatial_base + local_spatial;
            const int out_row = spatial / kOutputWidth;
            const int out_col = spatial % kOutputWidth;
            for (int out_channel = 0;
                 out_channel < kOutChannels;
                 ++out_channel) {
                const int8_t expected =
                    expected_value(out_channel, out_row, out_col);
                const int8_t actual =
                    output_tile[local_spatial * kOutChannels + out_channel];

                if (actual != expected) {
                    if (failures < 8) {
                        printf_("CONV_ALIGNED_P1S1 mismatch: oc=%d row=%d col=%d expected=%d actual=%d\n",
                                out_channel, out_row, out_col,
                                expected, actual);
                    }
                    ++failures;
                }

                if (out_channel == 0 && spatial == 0) {
                    sample_first = actual;
                } else if (out_channel == 8 &&
                           out_row == 8 && out_col == 8) {
                    sample_middle = actual;
                } else if (out_channel == 15 &&
                           spatial == kOutputSpatial - 1) {
                    sample_last = actual;
                }
                ++checked;
            }
        }
    }

    if (failures == 0) {
        printf_("CONV_ALIGNED_P1S1 PASS: mismatch=0 checked=%d flows=%d spatial_tiles=%d buffer_bytes=%d samples=[%d,%d,%d]\n",
                checked, kFlows, kSpatialTiles, kBufferBytes,
                sample_first, sample_middle, sample_last);
    } else {
        printf_("CONV_ALIGNED_P1S1 FAIL: mismatches=%d checked=%d\n",
                failures, checked);
    }

    finish_npu();
}
