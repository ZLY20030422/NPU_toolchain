
#ifndef __MATRIX_PADDING_HPP__
#define __MATRIX_PADDING_HPP__

#include "stdint.h"
#include <stdlib.h>
#include "common/common.hpp"
#include "common/xcvnn.hpp"

// PaddingNpuOutputPitch       算硬件输出 pitch
// PaddingNpuInputPitch        算硬件安全输入 padded pitch
// PaddingTile                 生成按这个 pitch 补零后的输入 tile
// PaddingCompactOutputPitch   把硬件 padded 输出还原成逻辑输出
static inline int32_t PaddingRoundUp(int32_t value, int32_t align)
{
    return ((value + align - 1) / align) * align;
}

static inline int32_t PaddingMaxInt(int32_t a, int32_t b)
{
    return (a > b) ? a : b;
}

static inline int32_t PaddingNpuOutputPitch(int32_t out_W, int32_t align)
{
    return PaddingRoundUp(out_W, align);
}

static inline int32_t PaddingNpuInputPitch(int32_t in_W, int32_t out_W_pitch,
                                           int32_t kernel_W, int32_t stride,
                                           int32_t padding, int32_t align)
{
    const int32_t logical_padded_W = in_W + 2 * padding;
    const int32_t npu_required_W = (out_W_pitch - 1) * stride + kernel_W;
    return PaddingRoundUp(PaddingMaxInt(logical_padded_W, npu_required_W), align);
}

// 【汇报重点：两类 padding 不要混淆】
// Padding2d 是用户可见的“逻辑 padding”：输出仍是紧凑 NCHW，四周填指定值。
// PaddingTile 是卷积内部的“物理 staging”：除逻辑 halo 外，还把每行 pitch
// 补齐到硬件要求的 16 字节，供 SAU/VEU 安全、连续地访问。
static inline bool Padding2dOutputShape(int32_t in_H, int32_t in_W,
                                        int32_t pad_top, int32_t pad_bottom,
                                        int32_t pad_left, int32_t pad_right,
                                        int32_t *out_H, int32_t *out_W)
{
    if (in_H <= 0 || in_W <= 0 || pad_top < 0 || pad_bottom < 0 ||
        pad_left < 0 || pad_right < 0 || out_H == NULL || out_W == NULL)
    {
        return false;
    }
    *out_H = in_H + pad_top + pad_bottom;
    *out_W = in_W + pad_left + pad_right;
    return *out_H > 0 && *out_W > 0;
}

bool Padding2d(const int8_t *input, int8_t *output,
               int32_t in_C, int32_t in_H, int32_t in_W,
               int32_t pad_top, int32_t pad_bottom,
               int32_t pad_left, int32_t pad_right,
               int8_t value)
{
    int32_t out_H = 0;
    int32_t out_W = 0;
    if (input == NULL || output == NULL || in_C <= 0 ||
        !Padding2dOutputShape(in_H, in_W, pad_top, pad_bottom,
                              pad_left, pad_right, &out_H, &out_W))
    {
        return false;
    }

    // 先把整个输出平面填成 padding 值，再把输入复制到 (pad_top,pad_left)。
    // 这样天然支持上下左右不同的非对称 padding。
    for (int32_t c = 0; c < in_C; ++c)
    {
        int8_t *out_ch = output + (uintptr_t)c * out_H * out_W;
        for (int32_t i = 0; i < out_H * out_W; ++i)
        {
            out_ch[i] = value;
        }
        const int8_t *in_ch = input + (uintptr_t)c * in_H * in_W;
        for (int32_t h = 0; h < in_H; ++h)
        {
            const int8_t *in_row = in_ch + (uintptr_t)h * in_W;
            int8_t *out_row = out_ch + (uintptr_t)(h + pad_top) * out_W + pad_left;
            for (int32_t w = 0; w < in_W; ++w)
            {
                out_row[w] = in_row[w];
            }
        }
    }
    return true;
}

int8_t *Padding2dAlloc(const int8_t *input,
                       int32_t in_C, int32_t in_H, int32_t in_W,
                       int32_t pad_top, int32_t pad_bottom,
                       int32_t pad_left, int32_t pad_right,
                       int8_t value)
{
    int32_t out_H = 0;
    int32_t out_W = 0;
    if (input == NULL || in_C <= 0 ||
        !Padding2dOutputShape(in_H, in_W, pad_top, pad_bottom,
                              pad_left, pad_right, &out_H, &out_W))
    {
        return NULL;
    }
    int8_t *output = (int8_t *)malloc((uintptr_t)in_C * out_H * out_W);
    if (output == NULL)
    {
        return NULL;
    }
    if (!Padding2d(input, output, in_C, in_H, in_W,
                   pad_top, pad_bottom, pad_left, pad_right, value))
    {
        free(output);
        return NULL;
    }
    return output;
}

void Padding(int8_t *input_block, int8_t *output_vector, int in_C, int in_H, int in_W)
{
    int W = in_W + 16;
    int H = in_H + 2;

    uint32_t raddr1 = (uint32_t)(uintptr_t)input_block;
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

    kuiloong_ace_veu_wait_idle();
    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) |
            WRITE_BACK(1) |
            CLEAR_OB(1) |
            MODE(CFG_I8) |
            SHIFT(0) |
            RESET(0),
        VEUCFG);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    for (int j = 0; j < in_C; ++j)
    {
        int8_t *out_ch_base = output_vector + j * W * H;
        int8_t *out_bottom = out_ch_base + W * (in_H + 1);

        waddr = (uint32_t)(uintptr_t)out_ch_base;
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(8 * W, VEUVLEN);
        __kuiloong_ace_vsetcsr((waddr), VEUWADDR);
        __kuiloong_ace_vsub(raddr1, raddr1);

        waddr = (uint32_t)(uintptr_t)out_bottom;
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(8 * W, VEUVLEN);
        __kuiloong_ace_vsetcsr((waddr), VEUWADDR);
        __kuiloong_ace_vsub(raddr1, raddr1);
    }

    kuiloong_ace_veu_wait_idle();
    __kuiloong_ace_vsetcsr(
        SCALAR_EN(1) |
            WRITE_BACK(1) |
            CLEAR_OB(1) |
            MODE(CFG_I8) |
            SHIFT(0) |
            RESET(0),
        VEUCFG);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    for (int j = 0; j < in_C; ++j)
    {
        int8_t *in_row = input_block + j * in_H * in_W;
        int8_t *out_row = output_vector + j * W * H + W;

        for (int i = 0; i < in_H; i++)
        {
            raddr1 = (uint32_t)(uintptr_t)in_row;
            waddr = (uint32_t)(uintptr_t)out_row;
            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(8 * in_W, VEUVLEN);
            __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
            __kuiloong_ace_vslideup(1, raddr1);
            kuiloong_ace_veu_wait_idle();
            out_row[in_W] = in_row[in_W - 1];
            out_row[in_W + 1] = 0;
            in_row += in_W;
            out_row += W;
        }
    }

    kuiloong_ace_veu_wait_idle();
}


static inline void PaddingTileCpuRow(int8_t *input_block, int8_t *out_row,
                                     int in_H, int in_W, int j, int input_y,
                                     int padding, int tile_W_pitch)
{
    for (int x = 0; x < tile_W_pitch; ++x)
    {
        out_row[x] = 0;
    }

    if (input_y < 0 || input_y >= in_H)
    {
        return;
    }

    int8_t *in_row = input_block + (uintptr_t)j * in_H * in_W + (uintptr_t)input_y * in_W;
    int copy_start = padding;
    if (copy_start < 0)
    {
        copy_start = 0;
    }
    int copy_len = in_W;
    if (copy_start + copy_len > tile_W_pitch)
    {
        copy_len = tile_W_pitch - copy_start;
    }
    for (int x = 0; x < copy_len; ++x)
    {
        out_row[copy_start + x] = in_row[x];
    }
}

void PaddingTile(int8_t *input_block, int8_t *output_vector, int in_C, int in_H, int in_W,
                 int padded_row_start, int tile_H, int padding, int tile_W_pitch)
{
    // 【汇报重点：非对齐宽度为什么单独处理】
    // 当 in_W 不是 16 的倍数时，相邻行/通道在向量寄存器中的起始 lane 不同。
    // 显式逐行复制并清零尾部，避免向量读越过本行，把下一行数据误带入卷积窗。
    if ((in_W & 15) != 0 || (padding != 0 && padding != 1))
    {
        for (int j = 0; j < in_C; ++j)
        {
            for (int tile_y = 0; tile_y < tile_H; ++tile_y)
            {
                int padded_y = padded_row_start + tile_y;
                int input_y = padded_y - padding;
                int8_t *out_row = output_vector + j * tile_W_pitch * tile_H + tile_y * tile_W_pitch;

                PaddingTileCpuRow(input_block, out_row, in_H, in_W, j, input_y,
                                  padding, tile_W_pitch);
            }
        }
        return;
    }

    const uint32_t cfg_base = WRITE_BACK(1) | CLEAR_OB(1) | MODE(CFG_I8);
    const uint32_t zero_raddr = (uint32_t)(uintptr_t)input_block;
    const int out_vlen = tile_W_pitch << 3;
    bool scalar_cfg = false;

    kuiloong_ace_veu_wait_idle();
    __kuiloong_ace_vsetcsr(cfg_base, VEUCFG);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

    for (int j = 0; j < in_C; ++j)
    {
        for (int tile_y = 0; tile_y < tile_H; ++tile_y)
        {
            int padded_y = padded_row_start + tile_y;
            int input_y = padded_y - padding;
            int8_t *out_row = output_vector + j * tile_W_pitch * tile_H + tile_y * tile_W_pitch;

            if (input_y < 0 || input_y >= in_H)
            {
                if (scalar_cfg)
                {
                    kuiloong_ace_veu_wait_idle();
                    __kuiloong_ace_vsetcsr(cfg_base, VEUCFG);
                    scalar_cfg = false;
                }
                kuiloong_ace_veu_wait_idle();
                __kuiloong_ace_vsetcsr(out_vlen, VEUVLEN);
                __kuiloong_ace_vsetcsr((uint32_t)(uintptr_t)out_row, VEUWADDR);
                __kuiloong_ace_vsub(zero_raddr, zero_raddr);
                continue;
            }

            if (!scalar_cfg)
            {
                kuiloong_ace_veu_wait_idle();
                __kuiloong_ace_vsetcsr(cfg_base | SCALAR_EN(1), VEUCFG);
                scalar_cfg = true;
            }

            // VEU 地址向下对齐到 16 字节，misalign 记录真实行首位于哪个 lane；
            // slideup/slidedown 再把有效数据移动到“左 halo + 数据”的目标位置。
            const int row_offset = (j * in_H + input_y) * in_W;
            const int misalign = row_offset & 15;
            const int aligned_offset = row_offset - misalign;
            int8_t *const aligned_src = input_block + aligned_offset;
            int data_elems = 0;

            kuiloong_ace_veu_wait_idle();
            if (padding == 1)
            {
                data_elems = (misalign == 0)
                                 ? PaddingRoundUp(in_W + 1, 16)
                                 : PaddingRoundUp(in_W + misalign, 16);
                if (data_elems > tile_W_pitch)
                {
                    PaddingTileCpuRow(input_block, out_row, in_H, in_W, j, input_y,
                                      padding, tile_W_pitch);
                    continue;
                }
                __kuiloong_ace_vsetcsr(data_elems << 3, VEUVLEN);
                __kuiloong_ace_vsetcsr((uint32_t)(uintptr_t)out_row, VEUWADDR);
                if (misalign == 0)
                {
                    __kuiloong_ace_vslideup(1, (uint32_t)(uintptr_t)aligned_src);
                }
                else
                {
                    __kuiloong_ace_vslidedown(misalign - 1, (uint32_t)(uintptr_t)aligned_src);
                }

                kuiloong_ace_veu_wait_idle();
                out_row[0] = 0;
                out_row[in_W + 1] = 0;
            }
            else
            {
                data_elems = (misalign == 0)
                                 ? PaddingRoundUp(in_W, 16)
                                 : PaddingRoundUp(in_W + misalign, 16);
                if (data_elems > tile_W_pitch)
                {
                    PaddingTileCpuRow(input_block, out_row, in_H, in_W, j, input_y,
                                      padding, tile_W_pitch);
                    continue;
                }
                __kuiloong_ace_vsetcsr(data_elems << 3, VEUVLEN);
                __kuiloong_ace_vsetcsr((uint32_t)(uintptr_t)out_row, VEUWADDR);
                if (misalign == 0)
                {
                    __kuiloong_ace_vslideup(0, (uint32_t)(uintptr_t)aligned_src);
                }
                else
                {
                    __kuiloong_ace_vslidedown(misalign, (uint32_t)(uintptr_t)aligned_src);
                }
            }
        }
    }

    kuiloong_ace_veu_wait_idle();
}

void PaddingCompactOutputPitch(int8_t *src, int8_t *dst,
                               int32_t out_C, int32_t out_H,
                               int32_t out_W, int32_t out_W_pitch,
                               int32_t channel_align)
{
    const int32_t oc_blocks = (out_C + channel_align - 1) / channel_align;
    for (int oc = 0; oc < oc_blocks; ++oc)
    {
        int8_t *src_oc = src + oc * channel_align * out_H * out_W_pitch;
        int8_t *dst_oc = dst + oc * channel_align * out_H * out_W;
        for (int lane = 0; lane < channel_align; ++lane)
        {
            int8_t *src_lane = src_oc + lane * out_H * out_W_pitch;
            int8_t *dst_lane = dst_oc + lane * out_H * out_W;
            for (int h = 0; h < out_H; ++h)
            {
                int8_t *src_row = src_lane + h * out_W_pitch;
                int8_t *dst_row = dst_lane + h * out_W;
                for (int w = 0; w < out_W; ++w)
                {
                    dst_row[w] = src_row[w];
                }
            }
        }
    }
}

void PaddingCompactOutputRowPitch(int8_t *src, int8_t *dst,
                                  int32_t out_C, int32_t out_H,
                                  int32_t out_W, int32_t out_W_pitch,
                                  int32_t output_h, int32_t channel_align)
{
    const int32_t oc_blocks = (out_C + channel_align - 1) / channel_align;
    for (int oc = 0; oc < oc_blocks; ++oc)
    {
        int8_t *src_oc = src + oc * channel_align * out_W_pitch;
        int8_t *dst_oc = dst + oc * channel_align * out_H * out_W;
        for (int lane = 0; lane < channel_align; ++lane)
        {
            int8_t *src_row = src_oc + lane * out_W_pitch;
            int8_t *dst_row = dst_oc + lane * out_H * out_W + output_h * out_W;
            for (int w = 0; w < out_W; ++w)
            {
                dst_row[w] = src_row[w];
            }
        }
    }
}

#endif
