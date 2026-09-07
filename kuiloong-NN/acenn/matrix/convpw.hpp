#ifndef __CONVPW_HPP__
#define __CONVPW_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "gemm.hpp"
#include "padding.hpp"

static inline int32_t PwconvFloorShift(int32_t value, int32_t cutbit)
{
    if (cutbit <= 0)
    {
        return value;
    }
    if (cutbit >= 31)
    {
        return value < 0 ? -1 : 0;
    }
    return value >> cutbit;
}

static inline int8_t PwconvSaturate(int32_t value)
{
    if (value > 127)
    {
        return 127;
    }
    if (value < -128)
    {
        return -128;
    }
    return (int8_t)value;
}

static inline bool PwconvOutputShape(int32_t in_H, int32_t in_W,
                                     int32_t stride, int32_t pad_H, int32_t pad_W,
                                     int32_t *out_H, int32_t *out_W)
{
    if (in_H <= 0 || in_W <= 0 || stride <= 0 || pad_H < 0 || pad_W < 0 ||
        out_H == NULL || out_W == NULL)
    {
        return false;
    }
    *out_H = (in_H + 2 * pad_H - 1) / stride + 1;
    *out_W = (in_W + 2 * pad_W - 1) / stride + 1;
    return *out_H > 0 && *out_W > 0;
}

// Complete semantic fallback for 1x1 convolution.  It deliberately supports
// padding as well as stride 1/2; the SAU fast paths below are selected only for
// the layouts that the simulator decodes natively.
int8_t *PwconvScalar2d(int8_t *input_blockA, int8_t *kernel_block,
                       int out_C, int in_C, int in_H, int in_W,
                       int16_t *bias, int Stride, int pad_H, int pad_W,
                       int cutbit)
{
    const int us = 16;
    int out_H = 0;
    int out_W = 0;
    if (input_blockA == NULL || kernel_block == NULL || out_C <= 0 || in_C <= 0 ||
        !PwconvOutputShape(in_H, in_W, Stride, pad_H, pad_W, &out_H, &out_W))
    {
        ACENN_DEBUG("PW conv scalar invalid parameters");
        return NULL;
    }

    const int out_C_pad = ((out_C + us - 1) / us) * us;
    const uintptr_t output_bytes = (uintptr_t)out_C_pad * out_H * out_W;
    int8_t *output = (int8_t *)malloc(output_bytes);
    if (output == NULL)
    {
        ACENN_DEBUG_LITE("PW conv scalar malloc failed, need %d bytes", (int)output_bytes);
        return NULL;
    }
    for (uintptr_t i = 0; i < output_bytes; ++i)
    {
        output[i] = 0;
    }

    for (int oc = 0; oc < out_C; ++oc)
    {
        for (int oh = 0; oh < out_H; ++oh)
        {
            const int ih = oh * Stride - pad_H;
            for (int ow = 0; ow < out_W; ++ow)
            {
                const int iw = ow * Stride - pad_W;
                int32_t acc = bias ? (int32_t)bias[oc] : 0;
                if (ih >= 0 && ih < in_H && iw >= 0 && iw < in_W)
                {
                    for (int ic = 0; ic < in_C; ++ic)
                    {
                        const int8_t a = input_blockA[(uintptr_t)ic * in_H * in_W +
                                                       (uintptr_t)ih * in_W + iw];
                        // PW kernel layout is [in_C][out_C] (C x OC), matching
                        // the SAU B matrix consumed by the p0s1 fast path.
                        const int8_t b = kernel_block[(uintptr_t)ic * out_C + oc];
                        acc += (int32_t)a * (int32_t)b;
                    }
                }
                output[(uintptr_t)oc * out_H * out_W + (uintptr_t)oh * out_W + ow] =
                    PwconvSaturate(PwconvFloorShift(acc, cutbit));
            }
        }
    }
    return output;
}

static int8_t *PwconvStride2Scalar(int8_t *input_blockA, int8_t *kernel_block,
                                   int out_C, int in_C, int in_H, int in_W,
                                   int16_t *bias, int cutbit)
{
    const int us = 16;
    const int out_H = (in_H - 1) / 2 + 1;
    const int out_W = (in_W - 1) / 2 + 1;
    const int out_C_pad = ((out_C + us - 1) / us) * us;
    const int output_bytes = out_C_pad * out_H * out_W * sizeof(int8_t);

    int8_t *output_blockD = (int8_t *)malloc((uintptr_t)output_bytes);
    if (output_blockD == NULL)
    {
        ACENN_DEBUG_LITE("PW conv stride2 scalar malloc failed, need %d bytes", output_bytes);
        return NULL;
    }

    for (int i = 0; i < output_bytes; ++i)
    {
        output_blockD[i] = 0;
    }

    for (int oc = 0; oc < out_C; ++oc)
    {
        for (int oh = 0; oh < out_H; ++oh)
        {
            const int ih = oh * 2;
            for (int ow = 0; ow < out_W; ++ow)
            {
                const int iw = ow * 2;
                int32_t acc = bias ? (int32_t)bias[oc] : 0;
                for (int ic = 0; ic < in_C; ++ic)
                {
                    const int8_t a = input_blockA[(uintptr_t)ic * in_H * in_W + (uintptr_t)ih * in_W + iw];
                    const int8_t b = kernel_block[(uintptr_t)ic * out_C + oc];
                    acc += (int32_t)a * (int32_t)b;
                }
                output_blockD[(uintptr_t)oc * out_H * out_W + (uintptr_t)oh * out_W + ow] =
                    PwconvSaturate(PwconvFloorShift(acc, cutbit));
            }
        }
    }

    return output_blockD;
}

// 【汇报重点：PW 卷积就是矩阵乘】
// 1x1 卷积没有空间卷积核，可把每个输出像素视为 GEMM 的一行：
// A[输出位置, C] x B[C, OC] = D[输出位置, OC]。
// stride=2 只改变 A 的采样位置 (ih,iw)=(2*oh,2*ow)，不改变权重布局。
static int8_t *PwconvStride2GemmTile(int8_t *input_blockA, int8_t *kernel_block,
                                     int out_C, int in_C, int in_H, int in_W,
                                     int16_t *bias, int cutbit)
{
    const int us = 16;
    const int out_H = (in_H - 1) / 2 + 1;
    const int out_W = (in_W - 1) / 2 + 1;
    const int out_HW = out_H * out_W;
    const int in_HW = in_H * in_W;
    const int K_pad = ((in_C + us - 1) / us) * us;
    const int out_C_pad = ((out_C + us - 1) / us) * us;
    const uintptr_t output_bytes = (uintptr_t)out_C_pad * out_HW * sizeof(int8_t);

    if (out_C <= 0 || in_C <= 0 || in_H <= 0 || in_W <= 0 || out_HW <= 0)
    {
        ACENN_DEBUG("PW conv stride2 GEMM invalid shape");
        return NULL;
    }
    if ((K_pad / us) > 63)
    {
        ACENN_DEBUG("PW conv stride2 GEMM K too large for SAU tile, fallback scalar");
        return PwconvStride2Scalar(input_blockA, kernel_block, out_C, in_C, in_H, in_W, bias, cutbit);
    }

    int8_t *output_blockD = (int8_t *)malloc(output_bytes);
    int8_t *mat_a = (int8_t *)malloc((uintptr_t)us * K_pad * sizeof(int8_t));
    int8_t *mat_b = (int8_t *)malloc((uintptr_t)K_pad * us * sizeof(int8_t));
    int16_t *bias_tile = (int16_t *)malloc((uintptr_t)us * sizeof(int16_t));
    int8_t *tile_output = (int8_t *)malloc((uintptr_t)us * us * sizeof(int8_t));
    if (output_blockD == NULL || mat_a == NULL || mat_b == NULL || bias_tile == NULL || tile_output == NULL)
    {
        ACENN_DEBUG_LITE("PW conv stride2 GEMM tile malloc failed, fallback scalar");
        if (output_blockD != NULL) free(output_blockD);
        if (mat_a != NULL) free(mat_a);
        if (mat_b != NULL) free(mat_b);
        if (bias_tile != NULL) free(bias_tile);
        if (tile_output != NULL) free(tile_output);
        return PwconvStride2Scalar(input_blockA, kernel_block, out_C, in_C, in_H, in_W, bias, cutbit);
    }

    for (uintptr_t i = 0; i < output_bytes; ++i)
    {
        output_blockD[i] = 0;
    }

    for (int m_base = 0; m_base < out_HW; m_base += us)
    {
        int valid_m = out_HW - m_base;
        if (valid_m > us)
        {
            valid_m = us;
        }

        for (int mr = 0; mr < us; ++mr)
        {
            int8_t *a_row = mat_a + mr * K_pad;
            if (mr < valid_m)
            {
                const int m = m_base + mr;
                const int oh = m / out_W;
                const int ow = m - oh * out_W;
                const int ih = oh * 2;
                const int iw = ow * 2;
                const int input_spatial = ih * in_W + iw;
                for (int ic = 0; ic < in_C; ++ic)
                {
                    a_row[ic] = input_blockA[(uintptr_t)ic * in_HW + input_spatial];
                }
                for (int ic = in_C; ic < K_pad; ++ic)
                {
                    a_row[ic] = 0;
                }
            }
            else
            {
                for (int ic = 0; ic < K_pad; ++ic)
                {
                    a_row[ic] = 0;
                }
            }
        }

        for (int oc_base = 0; oc_base < out_C; oc_base += us)
        {
            int valid_n = out_C - oc_base;
            if (valid_n > us)
            {
                valid_n = us;
            }

            for (int ic = 0; ic < K_pad; ++ic)
            {
                int8_t *b_row = mat_b + ic * us;
                if (ic < in_C)
                {
                    for (int nr = 0; nr < valid_n; ++nr)
                    {
                        b_row[nr] = kernel_block[(uintptr_t)ic * out_C + oc_base + nr];
                    }
                    for (int nr = valid_n; nr < us; ++nr)
                    {
                        b_row[nr] = 0;
                    }
                }
                else
                {
                    for (int nr = 0; nr < us; ++nr)
                    {
                        b_row[nr] = 0;
                    }
                }
            }

            for (int nr = 0; nr < us; ++nr)
            {
                bias_tile[nr] = (bias != NULL && nr < valid_n) ? bias[oc_base + nr] : 0;
            }

            if (!Gemm_i8_run_tile(mat_a, mat_b, bias_tile, tile_output, K_pad, cutbit))
            {
                ACENN_DEBUG("PW conv stride2 GEMM tile SAU failed, fallback scalar");
                free(tile_output);
                free(bias_tile);
                free(mat_b);
                free(mat_a);
                free(output_blockD);
                return PwconvStride2Scalar(input_blockA, kernel_block, out_C, in_C, in_H, in_W, bias, cutbit);
            }

            kuiloong_ace_sau_wait_idle();

            for (int mr = 0; mr < valid_m; ++mr)
            {
                const int m = m_base + mr;
                int8_t *tile_row = tile_output + mr * us;
                for (int nr = 0; nr < valid_n; ++nr)
                {
                    output_blockD[(uintptr_t)(oc_base + nr) * out_HW + m] = tile_row[nr];
                }
            }
        }
    }

    free(tile_output);
    free(bias_tile);
    free(mat_b);
    free(mat_a);
    return output_blockD;
}

int8_t *Pwconv(int8_t *input_blockA, int8_t *kernel_block, int out_C, int in_C, int in_H, int in_W, int16_t *bias, int Stride, int cutbit)
{
    const int us = 16;
    ACENN_DEBUG("Get in PW conv");
    if (input_blockA == NULL || kernel_block == NULL ||
        out_C <= 0 || in_C <= 0 || in_H <= 0 || in_W <= 0 ||
        cutbit < 0 || cutbit > 31)
    {
        ACENN_DEBUG("❌ PW conv invalid input: input=%p, kernel=%p", (void *)input_blockA, (void *)kernel_block);
        return NULL;
    }
    if (Stride != 1 && Stride != 2)
    {
        ACENN_DEBUG("❌ PW conv unsupported stride: %d", Stride);
        return NULL;
    }
    if (Stride == 2)
    {
        return PwconvStride2GemmTile(input_blockA, kernel_block, out_C, in_C, in_H, in_W, bias, cutbit);
    }
    int out_H = (in_H - 1) / Stride + 1;
    int out_W = (in_W - 1) / Stride + 1;
    const int oc_blocks = (out_C + us - 1) / us;
    const int out_W_pitch = PaddingNpuOutputPitch(out_W, us);
    const int input_W_pitch = PaddingNpuInputPitch(in_W, out_W_pitch, 1, Stride, 0, us);
    const int out_w_blocks = out_W_pitch / us;
    if ((input_W_pitch / us) > 127 || out_w_blocks > 127 || oc_blocks > 127 ||
        out_H > 255 || in_C <= 0 || out_C <= 0)
    {
        ACENN_DEBUG("❌ PW conv hardware shape error: input_W_pitch=%d, out_W_pitch=%d, oc_blocks=%d, out_H=%d",
                    input_W_pitch, out_W_pitch, oc_blocks, out_H);
        return NULL;
    }
    ACENN_DEBUG("Output size: out_C=%d, out_H=%d, out_W=%d, stride=%d", out_C, out_H, out_W, Stride);
    int8_t *output_blockD = (int8_t *)malloc((uintptr_t)oc_blocks * us * out_H * out_W * sizeof(int8_t));
    if (output_blockD == NULL)
    {
        ACENN_DEBUG_LITE("❌ PW conv malloc failed, need %d bytes", (oc_blocks * us * out_H * out_W * sizeof(int8_t)));
        return NULL;
    }
    int8_t *padded_input_row = (int8_t *)malloc((uintptr_t)in_C * input_W_pitch * sizeof(int8_t));
    if (padded_input_row == NULL)
    {
        ACENN_DEBUG_LITE("❌ PW conv padded input malloc failed, need %d bytes", (in_C * input_W_pitch * sizeof(int8_t)));
        free(output_blockD);
        return NULL;
    }
    int8_t *padded_output_row = (int8_t *)malloc((uintptr_t)oc_blocks * us * out_W_pitch * sizeof(int8_t));
    if (padded_output_row == NULL)
    {
        ACENN_DEBUG_LITE("❌ PW conv padded output malloc failed, need %d bytes", (oc_blocks * us * out_W_pitch * sizeof(int8_t)));
        free(padded_input_row);
        free(output_blockD);
        return NULL;
    }

    // 【汇报重点：PW 的 SAU 配置】
    // conv_kernel=1、register_mode=0 选择 pointwise/GEMM 数据通路；
    // flow_times=ceil(C/16) 表示一次输出需要累加多少个输入通道块。
    // 权重按 [C][OC] 存储，因此 K 方向沿输入通道累加，OC 按 16 路并行输出。
    uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
    uint32_t a_addr, b_addr, d_addr;
    uint32_t a_ch, k_ch, d_ch, a_x, k_x, d_x;
    a_ch = 1, a_x = input_W_pitch / us, k_ch = us, k_x = oc_blocks, d_ch = 1, d_x = out_w_blocks;
    int32_t id = 0;
    uint32_t bias_address = 0;
    int32_t transpose_mode = 0, conv_kernel = 1;
    int32_t shift_mode = 0;
    int32_t register_mode = 0;
    int32_t work_mode = bias ? 2 : 0;
    int32_t flow_times = ((in_C + us - 1) / us), flow_mode = 1;
    int32_t stride_mode = Stride - 1;
    ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
    ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
    ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
    ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
    __kuiloong_ace_msetins1(ins1, ins2);
    __kuiloong_ace_msetins2(ins3, ins4);

    for (int oh = 0; oh < out_H; oh++)
    {
        PaddingTile(input_blockA, padded_input_row, in_C, in_H, in_W,
                    oh * Stride, 1, 0, input_W_pitch);
        for (int j = 0; j < oc_blocks; j++)
        {
            bias_address = bias ? (uint32_t)(uintptr_t)(bias + j * us) : 0;
            ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
            for (int owb = 0; owb < out_w_blocks; owb++)
            {
                const int input_offset = owb * us * Stride;
                const int output_offset = owb * us;
                a_addr = (int32_t)(uintptr_t)(padded_input_row + input_offset);
                b_addr = (int32_t)(uintptr_t)(kernel_block + j * us);
                d_addr = (int32_t)(uintptr_t)(padded_output_row + output_offset + j * out_W_pitch * us);
                // ACENN_DEBUG("Loop info (oh=%d, owb=%d, j=%d, a_addr=%p, b_addr=%p, d_addr=%p)", oh, owb, j, (void*)a_addr, (void*)b_addr, (void*)d_addr);
                ins6 = a_addr & 0xFFFFF;
                ins5 = b_addr & 0xFFFFF;
                ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                // ins1/2 和 ins3/4 是整层复用的几何配置；循环内只更新地址，
                // 最后写含 start 位的 ins7/8，启动当前 (oh, oc-block, ow-block)。
                kuiloong_ace_sau_wait_idle();
                __kuiloong_ace_msetins3(ins5, ins6);
                __kuiloong_ace_msetins4(ins7, ins8);
            }
        }
        kuiloong_ace_sau_wait_idle();
        PaddingCompactOutputRowPitch(padded_output_row, output_blockD,
                                     out_C, out_H, out_W, out_W_pitch, oh, us);
    }

    free(padded_output_row);
    free(padded_input_row);
    return output_blockD;
}

// 【汇报重点：PW 快慢路径的边界】
// 无 padding 时走上面的 SAU/GEMM 快路径；有 padding 时，1x1 卷积边界位置
// 应只输出 bias（输入落在补零区）。当前 SAU 地址生成不能凭空合成这圈 halo，
// 因而统一走语义完整的标量路径，优先保证对齐/非对齐尺寸下结果正确。
int8_t *Pwconv2d(int8_t *input_blockA, int8_t *kernel_block,
                  int out_C, int in_C, int in_H, int in_W,
                  int16_t *bias, int Stride, int pad_H, int pad_W,
                  int cutbit)
{
    if (Stride != 1 && Stride != 2)
    {
        ACENN_DEBUG("PW conv unsupported stride: %d", Stride);
        return NULL;
    }
    if (pad_H < 0 || pad_W < 0)
    {
        ACENN_DEBUG("PW conv invalid padding: (%d,%d)", pad_H, pad_W);
        return NULL;
    }
    if (cutbit < 0 || cutbit > 31)
    {
        ACENN_DEBUG("PW conv invalid cutbit: %d", cutbit);
        return NULL;
    }
    if (pad_H == 0 && pad_W == 0)
    {
        return Pwconv(input_blockA, kernel_block, out_C, in_C, in_H, in_W,
                      bias, Stride, cutbit);
    }
    return PwconvScalar2d(input_blockA, kernel_block, out_C, in_C, in_H, in_W,
                          bias, Stride, pad_H, pad_W, cutbit);
}

#endif
