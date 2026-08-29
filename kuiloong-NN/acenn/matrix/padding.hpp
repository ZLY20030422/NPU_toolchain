
#ifndef __MATRIX_PADDING_HPP__
#define __MATRIX_PADDING_HPP__

#include "stdint.h"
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
    if (padding != 0 && padding != 1)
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

            // The vector copy below only writes the rounded source width.  For
            // stride-2 the NPU input pitch can be much wider, and the kernel
            // legitimately reads the right-hand halo for the final output.
            // Clear the complete row first so that halo is always zero rather
            // than data left behind by a previous tile/allocation.
            for (int x = 0; x < tile_W_pitch; ++x)
            {
                out_row[x] = 0;
            }

            if (!scalar_cfg)
            {
                kuiloong_ace_veu_wait_idle();
                __kuiloong_ace_vsetcsr(cfg_base | SCALAR_EN(1), VEUCFG);
                scalar_cfg = true;
            }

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
