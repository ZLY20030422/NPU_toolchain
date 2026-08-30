#ifndef KUILOONG_NN_ACENN_OPERATOR_TASK_CONV_UNALIGNED_P1_HPP
#define KUILOONG_NN_ACENN_OPERATOR_TASK_CONV_UNALIGNED_P1_HPP

#include "stdint.h"
#include "common/xcvnn.hpp"
#include "stdlib/malloc.hpp"
#include "stdlib/printf.hpp"

// Unaligned padding=1 3x3 Conv2D contract:
// input:  int8 CHW rows with logical width in_W and physical input_W_pitch
// kernel: int8 row-major [in_C,3,3,out_C]
// bias:   int16 [out_C]
// output: int8 compact row-major [out_C,out_H,out_W]
// padding is fixed at one; inputs remain caller-owned; output must be freed.
namespace operator_task {
namespace conv_unaligned_p1 {

static inline int RoundUp(int value, int align)
{
    return ((value + align - 1) / align) * align;
}

static inline int ConvOutputSizeP1(int input_size, int stride)
{
    if (input_size <= 0 || (stride != 1 && stride != 2))
    {
        return 0;
    }
    return (input_size + 2 - 3) / stride + 1;
}

// Add the logical one-pixel zero border while copying only the first in_W
// elements of each physical input row. Physical tail bytes are ignored.
static inline void PackUnalignedInputP1(const int8_t *input,
                                        int8_t *packed_input,
                                        int in_C, int in_H, int in_W,
                                        int input_W_pitch,
                                        int padded_H, int packed_W_pitch)
{
    for (int ic = 0; ic < in_C; ++ic)
    {
        int8_t *dst_plane = packed_input +
            (uintptr_t)ic * padded_H * packed_W_pitch;
        for (int ph = 0; ph < padded_H; ++ph)
        {
            int8_t *dst_row = dst_plane + (uintptr_t)ph * packed_W_pitch;
            for (int pw = 0; pw < packed_W_pitch; ++pw)
            {
                dst_row[pw] = 0;
            }
        }

        const int8_t *src_plane =
            input + (uintptr_t)ic * in_H * input_W_pitch;
        for (int ih = 0; ih < in_H; ++ih)
        {
            const int8_t *src_row =
                src_plane + (uintptr_t)ih * input_W_pitch;
            int8_t *dst_row = dst_plane +
                (uintptr_t)(ih + 1) * packed_W_pitch + 1;
            for (int iw = 0; iw < in_W; ++iw)
            {
                dst_row[iw] = src_row[iw];
            }
        }
    }
}

static inline void CompactUnalignedOutput(const int8_t *npu_output,
                                          int8_t *output,
                                          int out_C, int out_H, int out_W,
                                          int out_W_pitch)
{
    const int lanes = 16;
    const uintptr_t lane_plane = (uintptr_t)out_H * out_W_pitch;
    const uintptr_t oc_block_size = (uintptr_t)lanes * lane_plane;
    for (int oc = 0; oc < out_C; ++oc)
    {
        const int8_t *src_plane = npu_output +
            (uintptr_t)(oc / lanes) * oc_block_size +
            (uintptr_t)(oc % lanes) * lane_plane;
        int8_t *dst_plane = output + (uintptr_t)oc * out_H * out_W;
        for (int oh = 0; oh < out_H; ++oh)
        {
            const int8_t *src_row = src_plane + (uintptr_t)oh * out_W_pitch;
            int8_t *dst_row = dst_plane + (uintptr_t)oh * out_W;
            for (int ow = 0; ow < out_W; ++ow)
            {
                dst_row[ow] = src_row[ow];
            }
        }
    }
}

// Direct SAU implementation for padding=1 and stride=1/2.
static inline int8_t *ConvUnalignedP1(const int8_t *input,
                                      const int8_t *kernel,
                                      const int16_t *bias,
                                      int out_C, int in_C,
                                      int in_H, int in_W,
                                      int input_W_pitch,
                                      int stride, int cutbit)
{
    const int lanes = 16;
    const int kernel_size = 3;
    const int kernel_points = 9;
    const int padding = 1;

    if (input == NULL || kernel == NULL || bias == NULL)
    {
        printf_("OPERATOR_TASK_CONV_UNALIGNED_P1_INVALID null input/kernel/bias\n");
        return NULL;
    }
    if (in_C <= 0 || out_C <= 0 || in_H <= 0 || in_W <= 0 ||
        input_W_pitch < in_W || (input_W_pitch % lanes) != 0 ||
        (out_C % lanes) != 0 || (stride != 1 && stride != 2) ||
        cutbit < 0 || cutbit > 31)
    {
        printf_("OPERATOR_TASK_CONV_UNALIGNED_P1_INVALID OC=%d IC=%d H=%d W=%d pitch=%d stride=%d cutbit=%d\n",
                out_C, in_C, in_H, in_W, input_W_pitch, stride, cutbit);
        return NULL;
    }

    const int out_H = ConvOutputSizeP1(in_H, stride);
    const int out_W = ConvOutputSizeP1(in_W, stride);
    const int padded_H = in_H + 2 * padding;
    const int logical_padded_W = in_W + 2 * padding;
    const int out_W_pitch = RoundUp(out_W, lanes);
    const int required_input_W = (out_W_pitch - 1) * stride + kernel_size;
    const int packed_W_pitch = RoundUp(
        required_input_W > logical_padded_W
            ? required_input_W : logical_padded_W,
        lanes);
    const int oc_blocks = out_C / lanes;

    if (out_H <= 0 || out_W <= 0 || padded_H > 255 || out_H > 255 ||
        packed_W_pitch / lanes > 127 || out_W_pitch / lanes > 127 ||
        oc_blocks > 127)
    {
        printf_("OPERATOR_TASK_CONV_UNALIGNED_P1_INVALID hardware fields OH=%d OW=%d padded_H=%d packed_pitch=%d output_pitch=%d OC_blocks=%d\n",
                out_H, out_W, padded_H, packed_W_pitch,
                out_W_pitch, oc_blocks);
        return NULL;
    }

    const uintptr_t packed_count =
        (uintptr_t)in_C * padded_H * packed_W_pitch;
    const uintptr_t npu_count =
        (uintptr_t)out_C * out_H * out_W_pitch;
    const uintptr_t output_count =
        (uintptr_t)out_C * out_H * out_W;
    int8_t *packed_input = (int8_t *)malloc(packed_count);
    int8_t *npu_output = (int8_t *)malloc(npu_count);
    int8_t *output = (int8_t *)malloc(output_count);
    if (packed_input == NULL || npu_output == NULL || output == NULL)
    {
        printf_("OPERATOR_TASK_CONV_UNALIGNED_P1_ALLOC_FAIL input=%p npu_output=%p output=%p\n",
                packed_input, npu_output, output);
        if (packed_input != NULL) free(packed_input);
        if (npu_output != NULL) free(npu_output);
        if (output != NULL) free(output);
        return NULL;
    }

    PackUnalignedInputP1(input, packed_input, in_C, in_H, in_W,
                         input_W_pitch, padded_H, packed_W_pitch);
    for (uintptr_t i = 0; i < npu_count; ++i)
    {
        npu_output[i] = 0;
    }

    // SET_INS1: standard 3x3 Conv. Padding is performed while packing the
    // input; it is not a dedicated SAU mode bit.
    const uint32_t transpose_mode = 0;
    const uint32_t conv_kernel = 3;
    const uint32_t register_mode = 0;
    const uint32_t stride_mode = (uint32_t)(stride - 1);
    const uint32_t shift_mode = 0;
    const uint32_t ins1 =
        (register_mode & 0x3u) |
        ((conv_kernel & 0x3u) << 2) |
        ((stride_mode & 0x1u) << 4) |
        ((shift_mode & 0x1u) << 5);
    const uint32_t ins2_base =
        (transpose_mode & 0x03u) |
        (((uint32_t)cutbit & 0x1fu) << 2);
    // SET_INS2: vertical-kernel / horizontal-input / output steps.
    const uint32_t ins3 =
        ((uint32_t)oc_blocks & 0x7fu) |
        (((uint32_t)(packed_W_pitch / lanes) & 0x7fu) << 8) |
        (((uint32_t)(out_W_pitch / lanes) & 0x7fu) << 16);
    const uint32_t ins4 =
        ((uint32_t)kernel_points & 0xffu) |
        (((uint32_t)padded_H & 0xffu) << 8) |
        (((uint32_t)out_H & 0xffu) << 16);

    kuiloong_ace_sau_wait_idle();
    __kuiloong_ace_msetins2(ins3, ins4);

    const int ic_step = stride == 2 ? 8 : 16;
    const int ic_blocks = (in_C + ic_step - 1) / ic_step;
    const int ic_main_blocks = ic_blocks - 1;
    const int ic_tail_times = in_C - ic_main_blocks * ic_step;
    const uintptr_t input_ic_stride =
        (uintptr_t)padded_H * packed_W_pitch * ic_step;
    const uintptr_t kernel_ic_stride =
        (uintptr_t)kernel_points * out_C * ic_step;
    const uintptr_t output_oc_stride =
        (uintptr_t)lanes * out_H * out_W_pitch;
    // The explicit top/bottom zero border is part of packed_input. `ih`
    // indexes valid output windows, whereas packed_input retains padded_H rows.
    const int ih_limit = out_H;
    const int iw_limit = out_W_pitch / lanes;
    const uintptr_t a_ih_stride = (uintptr_t)stride * packed_W_pitch;
    const uintptr_t a_iw_stride = (uintptr_t)lanes * stride;

    for (int oc_block = 0; oc_block < oc_blocks; ++oc_block)
    {
        int8_t *output_oc_base =
            npu_output + (uintptr_t)oc_block * output_oc_stride;
        for (int ih = 0; ih < ih_limit; ++ih)
        {
            const int8_t *a_ih_base = packed_input +
                (uintptr_t)ih * a_ih_stride;
            int8_t *output_row_base =
                output_oc_base + (uintptr_t)ih * out_W_pitch;
            for (int iw = 0; iw < iw_limit; ++iw)
            {
                const int8_t *input_base = a_ih_base +
                    (uintptr_t)iw * a_iw_stride;
                int8_t *output_base =
                    output_row_base + (uintptr_t)iw * lanes;

                for (int ic_block = 0; ic_block < ic_main_blocks; ++ic_block)
                {
                    const uint32_t a_addr = (uint32_t)(uintptr_t)(
                        input_base + (uintptr_t)ic_block * input_ic_stride);
                    const uint32_t k_addr = (uint32_t)(uintptr_t)(
                        kernel + (uintptr_t)ic_block * kernel_ic_stride +
                        (uintptr_t)oc_block * lanes);
                    const uint32_t d_addr = (uint32_t)(uintptr_t)output_base;
                    const uint32_t ins2 = ins2_base;
                    const uint32_t ins5 = k_addr & 0xfffffu;
                    const uint32_t ins6 = a_addr & 0xfffffu;
                    const uint32_t ins7 = 1u | ((d_addr & 0xfffffu) << 9);
                    const uint32_t ins8 =
                        ((0u & 0x3u) << 20) |
                        ((2u & 0x3u) << 22) |
                        (((uint32_t)ic_step & 0x3fu) << 24);
                    kuiloong_ace_sau_wait_idle();
                    __kuiloong_ace_msetins1(ins1, ins2);
                    __kuiloong_ace_msetins3(ins5, ins6);
                    __kuiloong_ace_msetins4(ins7, ins8);
                }

                const int tail = ic_main_blocks;
                const uint32_t a_addr = (uint32_t)(uintptr_t)(
                    input_base + (uintptr_t)tail * input_ic_stride);
                const uint32_t k_addr = (uint32_t)(uintptr_t)(
                    kernel + (uintptr_t)tail * kernel_ic_stride +
                    (uintptr_t)oc_block * lanes);
                const uint32_t d_addr = (uint32_t)(uintptr_t)output_base;
                const uint32_t bias_addr = (uint32_t)(uintptr_t)(
                    bias + (uintptr_t)oc_block * lanes);
                const uint32_t ins2 = ins2_base | (1u << 7);
                const uint32_t ins5 = k_addr & 0xfffffu;
                const uint32_t ins6 = a_addr & 0xfffffu;
                const uint32_t ins7 = 1u | ((d_addr & 0xfffffu) << 9);
                const uint32_t ins8 =
                    (bias_addr & 0xfffffu) |
                    ((2u & 0x3u) << 20) |
                    ((1u & 0x3u) << 22) |
                    (((uint32_t)ic_tail_times & 0x3fu) << 24);
                kuiloong_ace_sau_wait_idle();
                __kuiloong_ace_msetins1(ins1, ins2);
                __kuiloong_ace_msetins3(ins5, ins6);
                __kuiloong_ace_msetins4(ins7, ins8);
            }
        }
    }

    kuiloong_ace_sau_wait_idle();
    CompactUnalignedOutput(
        npu_output, output, out_C, out_H, out_W, out_W_pitch);
    free(npu_output);
    free(packed_input);
    return output;
}

} // namespace conv_unaligned_p1
} // namespace operator_task

#endif // KUILOONG_NN_ACENN_OPERATOR_TASK_CONV_UNALIGNED_P1_HPP
