#ifndef __CONVDW_HPP__
#define __CONVDW_HPP__

#include "stdint.h"
#include <stdlib.h>
#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "padding.hpp"

#ifndef ACENN_DWCONV_NPU_SCRATCH_LIMIT
#define ACENN_DWCONV_NPU_SCRATCH_LIMIT (32 * 1024)
#endif

#ifndef KUILOONG_DWCONV_TILE_OUT_H
#define KUILOONG_DWCONV_TILE_OUT_H 2
#endif

#ifndef KUILOONG_DWCONV_TILE_C
#define KUILOONG_DWCONV_TILE_C 32
#endif

// -----------------------------------------------------------------------------
// Common helpers
// -----------------------------------------------------------------------------

static inline int8_t DwconvSaturateI8(int32_t value)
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

static inline int32_t DwconvFloorShift(int32_t value, int32_t cutbit)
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

static inline bool DwconvOutputShape(int32_t in_H, int32_t in_W,
                                     int32_t Stride, int32_t padding,
                                     int32_t *out_H, int32_t *out_W)
{
    const int32_t kernel_H = 3;
    const int32_t kernel_W = 3;
    if (in_H <= 0 || in_W <= 0 || Stride <= 0 || padding < 0)
    {
        return false;
    }

    const int32_t numerator_H = in_H + 2 * padding - kernel_H;
    const int32_t numerator_W = in_W + 2 * padding - kernel_W;
    if (numerator_H < 0 || numerator_W < 0)
    {
        return false;
    }

    *out_H = numerator_H / Stride + 1;
    *out_W = numerator_W / Stride + 1;
    return true;
}

static inline void DwconvCompactOutputTilePitch(int8_t *src, int8_t *dst,
                                                int32_t channels, int32_t out_H,
                                                int32_t out_W, int32_t out_W_pitch,
                                                int32_t tile_out_H,
                                                int32_t output_h_start,
                                                int32_t tile_H_pitch)
{
    for (int c = 0; c < channels; ++c)
    {
        int8_t *src_c = src + c * tile_H_pitch * out_W_pitch;
        int8_t *dst_c = dst + c * out_H * out_W + output_h_start * out_W;
        for (int h = 0; h < tile_out_H; ++h)
        {
            int8_t *src_row = src_c + h * out_W_pitch;
            int8_t *dst_row = dst_c + h * out_W;
            for (int w = 0; w < out_W; ++w)
            {
                dst_row[w] = src_row[w];
            }
        }
    }
}

// 【汇报重点：DW 权重为什么要重排】
// 模型给出的逻辑布局是 [C][3][3]，每个通道的每个 tap 只有一个权重；
// SAU 的计算单元一次消费 us=16 个 lane，所以这里把 [C][9] 重排为
// [9][C][us]，并将同一个标量复制到 16 个 lane。tap 放在最外层可让
// SAU 依次读取 9 个卷积位置时地址连续；该操作只改变物理布局，不改变数值。
static inline void DwconvReplicateKernelByVeu(int8_t *kernel_compact,
                                              int8_t *kernel_packed,
                                              int32_t channels,
                                              int32_t us)
{
    static int8_t zero_vec[16] __attribute__((aligned(16))) = {0};
    const int32_t kernel_taps = 9;
    const uint32_t zero_addr = (uint32_t)(uintptr_t)zero_vec;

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

    for (int32_t tap = 0; tap < kernel_taps; ++tap)
    {
        for (int32_t c = 0; c < channels; ++c)
        {
            const int32_t scalar = (int32_t)kernel_compact[c * kernel_taps + tap];
            int8_t *dst = kernel_packed + (uintptr_t)tap * channels * us + (uintptr_t)c * us;

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(8 * us, VEUVLEN);
            __kuiloong_ace_vsetcsr((uint32_t)(uintptr_t)dst, VEUWADDR);
            __kuiloong_ace_vadd(scalar, zero_addr);
        }
    }

    kuiloong_ace_veu_wait_idle();
}

static inline void DwconvPackBiasTile(const int16_t *bias,
                                      int16_t *bias_packed,
                                      int32_t channels,
                                      int32_t us)
{
    for (int32_t c = 0; c < channels; ++c)
    {
        const int16_t scalar = bias[c];
        int16_t *dst = bias_packed + (uintptr_t)c * us;
        for (int32_t lane = 0; lane < us; ++lane)
        {
            dst[lane] = scalar;
        }
    }
}

// -----------------------------------------------------------------------------
// CPU fallback path
// -----------------------------------------------------------------------------

int8_t *Dwconv3x3CpuFallback(int8_t *input_blockA, int in_C, int in_H, int in_W,
                             int8_t *kernel_block, int16_t *bias,
                             int Stride, int padding, int Cutbit,
                             bool free_input = true)
{
    if (input_blockA == NULL || kernel_block == NULL ||
        in_C <= 0 || in_H <= 0 || in_W <= 0 || Stride <= 0 || padding < 0 ||
        Cutbit < 0 || Cutbit > 31)
    {
        ACENN_DEBUG("Dwconv3x3CpuFallback: invalid parameters");
        return NULL;
    }

    int out_H = 0;
    int out_W = 0;
    if (!DwconvOutputShape(in_H, in_W, Stride, padding, &out_H, &out_W) ||
        out_H <= 0 || out_W <= 0)
    {
        ACENN_DEBUG("Dwconv3x3CpuFallback: invalid output size (%d,%d)", out_H, out_W);
        return NULL;
    }

    int8_t *output = (int8_t *)malloc((uintptr_t)in_C * out_H * out_W * sizeof(int8_t));
    if (output == NULL)
    {
        ACENN_DEBUG_LITE("Dwconv3x3CpuFallback: MALLOC FAILED for %d bytes", in_C * out_H * out_W);
        return NULL;
    }

    ACENN_DEBUG("Dwconv3x3CpuFallback: C=%d in=(%d,%d) out=(%d,%d) stride=%d pad=%d cutbit=%d",
                in_C, in_H, in_W, out_H, out_W, Stride, padding, Cutbit);

    const int kernel_H = 3;
    const int kernel_W = 3;
    for (int c = 0; c < in_C; c++)
    {
        const int8_t *kernel = kernel_block + c * kernel_H * kernel_W;
        int8_t *out = output + c * out_H * out_W;
        const int8_t *input = input_blockA + c * in_H * in_W;
        const int32_t bias_val = (bias != NULL) ? (int32_t)bias[c] : 0;

        for (int oh = 0; oh < out_H; oh++)
        {
            for (int ow = 0; ow < out_W; ow++)
            {
                int32_t acc = bias_val;
                for (int kh = 0; kh < kernel_H; kh++)
                {
                    const int ih = oh * Stride + kh - padding;
                    if (ih < 0 || ih >= in_H)
                    {
                        continue;
                    }
                    for (int kw = 0; kw < kernel_W; kw++)
                    {
                        const int iw = ow * Stride + kw - padding;
                        if (iw < 0 || iw >= in_W)
                        {
                            continue;
                        }
                        acc += (int32_t)input[ih * in_W + iw] *
                               (int32_t)kernel[kh * kernel_W + kw];
                    }
                }
                out[oh * out_W + ow] = DwconvSaturateI8(DwconvFloorShift(acc, Cutbit));
            }
        }
    }

    ACENN_DEBUG("Dwconv3x3CpuFallback done: output=%p", (void *)output);
    if (free_input)
    {
        free(input_blockA);
    }
    return output;
}

// -----------------------------------------------------------------------------
// NPU path selection helpers
// -----------------------------------------------------------------------------

static inline int DwconvCalcNpuScratchBytesForTileC(int in_C, int in_H, int in_W,
                                                    int Stride, int padding,
                                                    int tile_C)
{
    const int us = 16;
    const bool stride2 = (Stride == 2);
    int out_H = 0;
    int out_W = 0;
    if (tile_C <= 0 ||
        !DwconvOutputShape(in_H, in_W, Stride, padding, &out_H, &out_W))
    {
        return ACENN_DWCONV_NPU_SCRATCH_LIMIT + 1;
    }

    const int out_W_pitch = PaddingNpuOutputPitch(out_W, us);
    const int input_W_pitch = PaddingNpuInputPitch(in_W, out_W_pitch, 3, Stride, padding, us);
    const int row_step = stride2 ? (us / 2) : us;
    int max_tile_out_H = KUILOONG_DWCONV_TILE_OUT_H;
    if (max_tile_out_H <= 0)
    {
        return ACENN_DWCONV_NPU_SCRATCH_LIMIT + 1;
    }
    if (max_tile_out_H > out_H)
    {
        max_tile_out_H = out_H;
    }
    const int max_tile_input_H = (max_tile_out_H - 1) * Stride + 3;
    const int tile_H_pitch = PaddingRoundUp(max_tile_out_H, row_step) + us;

    const int padded_bytes = tile_C * max_tile_input_H * input_W_pitch;
    const int output_tmp_bytes = tile_C * tile_H_pitch * out_W_pitch;
    const int kernel_tile_bytes = 9 * tile_C * us;
    const int bias_tile_bytes = tile_C * us * (int)sizeof(int16_t);
    const int output_compact_bytes = in_C * out_H * out_W;
    return padded_bytes + output_tmp_bytes + kernel_tile_bytes + bias_tile_bytes + output_compact_bytes;
}

static inline int DwconvSelectNpuTileC(int in_C, int in_H, int in_W,
                                       int Stride, int padding)
{
    if (in_C <= 0)
    {
        return 0;
    }

    int preferred_tile_C = (in_C <= 32) ? in_C : KUILOONG_DWCONV_TILE_C;
    if (preferred_tile_C > 32)
    {
        preferred_tile_C = 32;
    }
    if (preferred_tile_C > in_C)
    {
        preferred_tile_C = in_C;
    }
    if (preferred_tile_C <= 0)
    {
        return 0;
    }

    if (DwconvCalcNpuScratchBytesForTileC(in_C, in_H, in_W, Stride, padding,
                                          preferred_tile_C) <=
        ACENN_DWCONV_NPU_SCRATCH_LIMIT)
    {
        return preferred_tile_C;
    }

    if (preferred_tile_C > 16 && in_C > 16 &&
        DwconvCalcNpuScratchBytesForTileC(in_C, in_H, in_W, Stride, padding, 16) <=
            ACENN_DWCONV_NPU_SCRATCH_LIMIT)
    {
        return 16;
    }

    return 0;
}

static inline int DwconvCalcNpuScratchBytes(int in_C, int in_H, int in_W,
                                            int Stride, int padding)
{
    const int tile_C = DwconvSelectNpuTileC(in_C, in_H, in_W, Stride, padding);
    if (tile_C <= 0)
    {
        return ACENN_DWCONV_NPU_SCRATCH_LIMIT + 1;
    }
    return DwconvCalcNpuScratchBytesForTileC(in_C, in_H, in_W, Stride, padding, tile_C);
}

static inline bool DwconvUseCpuFallback(int in_C, int in_H, int in_W,
                                        int Stride, int padding)
{
    if (padding != 0 && padding != 1)
    {
        return true;
    }
    if (Stride != 1 && Stride != 2)
    {
        return true;
    }
    return DwconvCalcNpuScratchBytes(in_C, in_H, in_W, Stride, padding) >
           ACENN_DWCONV_NPU_SCRATCH_LIMIT;
}

// -----------------------------------------------------------------------------
// NPU execution path
// -----------------------------------------------------------------------------

static inline int8_t *DwconvImpl(int8_t *input_blockA, int in_C, int in_H, int in_W,
                                   int8_t *kernel_block, int16_t *bias,
                                   int Stride, int padding, int Cutbit,
                                   bool free_input,
                                   bool free_kernel,
                                   bool kernel_is_packed)
{
    const int us = 16;
    const bool stride2 = (Stride == 2);
    ACENN_DEBUG("get in DW conv");

    if (input_blockA == NULL || kernel_block == NULL ||
        in_C <= 0 || in_H <= 0 || in_W <= 0 ||
        (Stride != 1 && Stride != 2) || (padding != 0 && padding != 1) ||
        Cutbit < 0 || Cutbit > 31)
    {
        ACENN_DEBUG("Dwconv: invalid parameters");
        return NULL;
    }

    int out_H = 0;
    int out_W = 0;
    const int out_C = in_C;
    if (!DwconvOutputShape(in_H, in_W, Stride, padding, &out_H, &out_W))
    {
        ACENN_DEBUG("Dwconv: invalid output size for in=(%d,%d), stride=%d, padding=%d",
                    in_H, in_W, Stride, padding);
        return NULL;
    }

    const int out_W_pitch = PaddingNpuOutputPitch(out_W, us);
    const int input_W_pitch = PaddingNpuInputPitch(in_W, out_W_pitch, 3, Stride, padding, us);
    const int row_step = stride2 ? (us / 2) : us;
    const int max_tile_out_H = KUILOONG_DWCONV_TILE_OUT_H;
    const int max_tile_input_H = (max_tile_out_H - 1) * Stride + 3;
    const int tile_H_pitch = PaddingRoundUp(max_tile_out_H, row_step) + us;
    const int max_tile_C = DwconvSelectNpuTileC(in_C, in_H, in_W, Stride, padding);

    if (max_tile_out_H <= 0 || max_tile_input_H > 255 ||
        (input_W_pitch / us) > 127 || (out_W_pitch / us) > 127 ||
        max_tile_C <= 0 || max_tile_C > 127 || out_H > 255)
    {
        ACENN_DEBUG("Dwconv: hardware/scratch shape error input_W_pitch=%d out_W_pitch=%d tile_C=%d tile_H=%d out_H=%d",
                    input_W_pitch, out_W_pitch, max_tile_C, max_tile_input_H, out_H);
        if (kernel_is_packed)
        {
            if (free_input)
            {
                free(input_blockA);
            }
            return NULL;
        }
        return Dwconv3x3CpuFallback(input_blockA, in_C, in_H, in_W,
                                    kernel_block, bias, Stride, padding, Cutbit,
                                    free_input);
    }

    int8_t *output_blockD = (int8_t *)malloc((uintptr_t)out_C * out_H * out_W * sizeof(int8_t));
    if (output_blockD == NULL)
    {
        ACENN_DEBUG_LITE("Dwconv: output malloc failed");
        return NULL;
    }

    int8_t *padded_tile = (int8_t *)malloc((uintptr_t)max_tile_C * max_tile_input_H * input_W_pitch * sizeof(int8_t));
    if (padded_tile == NULL)
    {
        ACENN_DEBUG_LITE("Dwconv: padded tile malloc failed");
        free(output_blockD);
        return NULL;
    }

    int8_t *output_tile = (int8_t *)malloc((uintptr_t)max_tile_C * tile_H_pitch * out_W_pitch * sizeof(int8_t));
    if (output_tile == NULL)
    {
        ACENN_DEBUG_LITE("Dwconv: output tile malloc failed");
        free(padded_tile);
        free(output_blockD);
        return NULL;
    }

    int8_t *kernel_tile = NULL;
    if (!kernel_is_packed)
    {
        kernel_tile = (int8_t *)malloc((uintptr_t)9 * max_tile_C * us * sizeof(int8_t));
        if (kernel_tile == NULL)
        {
            ACENN_DEBUG_LITE("Dwconv: kernel tile malloc failed");
            free(output_tile);
            free(padded_tile);
            free(output_blockD);
            return NULL;
        }
    }

    int16_t *bias_tile = NULL;
    if (bias != NULL)
    {
        bias_tile = (int16_t *)malloc((uintptr_t)max_tile_C * us * sizeof(int16_t));
        if (bias_tile == NULL)
        {
            ACENN_DEBUG_LITE("Dwconv: bias tile malloc failed");
            if (kernel_tile != NULL)
            {
                free(kernel_tile);
            }
            free(output_tile);
            free(padded_tile);
            free(output_blockD);
            return NULL;
        }
    }

    // 【汇报重点：DW 的 SAU 配置】
    // W 方向以 16 个 int8 为一个硬件块；stride=2 时输入地址每次跨 32 字节。
    // register_mode=2 选择 depthwise 数据通路，conv_kernel=3 表示 3x3，
    // stride_mode 用 0/1 编码 stride 1/2；只有存在 bias 时才启用 work_mode=2。
    int iw_bound = out_W_pitch / us;
    int a_iw_mul = stride2 ? 2 * us : us;
    int d_ih_mul = row_step;

    uint32_t a_ch = 1, a_x = input_W_pitch / us, k_ch = 0;
    uint32_t d_ch = 1, d_x = out_W_pitch / us;
    int32_t id = 0;
    int32_t transpose_mode = 0, conv_kernel = 3;
    int32_t shift_mode = 0;
    int32_t register_mode = 2, work_mode = bias ? 2 : 0;
    int32_t cutbit = Cutbit;
    int32_t stride_mode = Stride - 1;

    // 两级切块：C 维切块限制片上临时空间，H 维切块限制一次滑窗高度；
    // W 维则天然按照 us=16 的向量块发射。每个 tile 最终再压回紧凑 CHW。
    uintptr_t packed_kernel_offset = 0;
    for (int tile_c = 0; tile_c < in_C; tile_c += max_tile_C)
    {
        int current_tile_C = max_tile_C;
        if (tile_c + current_tile_C > in_C)
        {
            current_tile_C = in_C - tile_c;
        }
        const uint32_t k_x = current_tile_C;
        int8_t *input_tile_base = input_blockA + (uintptr_t)tile_c * in_H * in_W;
        const int8_t *kernel_tile_compact_base = kernel_block + (uintptr_t)tile_c * 9;
        const int8_t *kernel_tile_base = kernel_is_packed
                                             ? kernel_block + packed_kernel_offset
                                             : kernel_tile;
        const int16_t *bias_compact_base = bias ? (bias + tile_c) : NULL;
        int8_t *output_tile_base = output_blockD + (uintptr_t)tile_c * out_H * out_W;

        if (!kernel_is_packed)
        {
            DwconvReplicateKernelByVeu((int8_t *)kernel_tile_compact_base, kernel_tile,
                                       current_tile_C, us);
        }
        packed_kernel_offset += (uintptr_t)9 * current_tile_C * us;
        if (bias_compact_base != NULL)
        {
            DwconvPackBiasTile(bias_compact_base, bias_tile, current_tile_C, us);
        }

        for (int tile_h = 0; tile_h < out_H; tile_h += max_tile_out_H)
        {
            int current_tile_out_H = max_tile_out_H;
            if (tile_h + current_tile_out_H > out_H)
            {
                current_tile_out_H = out_H - tile_h;
            }
            const int ih_bound = (current_tile_out_H + row_step - 1) / row_step;

            PaddingTile(input_tile_base, padded_tile, current_tile_C, in_H, in_W,
                        tile_h * Stride, max_tile_input_H, padding, input_W_pitch);

            for (int ic = 0; ic < current_tile_C; ic++)
            {
                for (int iw = 0; iw < iw_bound; iw++)
                {
                    for (int ih = 0; ih < ih_bound; ih++)
                    {
                        int32_t flow_times = current_tile_out_H - ih * row_step;
                        if (flow_times > row_step)
                        {
                            flow_times = row_step;
                        }
                        if (flow_times <= 0)
                        {
                            continue;
                        }
                        int32_t flow_mode = 1;

                        uint32_t a_addr = (uint32_t)(uintptr_t)(padded_tile + ih * row_step * Stride * input_W_pitch + iw * a_iw_mul + ic * input_W_pitch * max_tile_input_H);
                        uint32_t k_addr = (uint32_t)(uintptr_t)(kernel_tile_base + ic * us);
                        uint32_t b_addr = bias_tile ? (uint32_t)(uintptr_t)(bias_tile + (uintptr_t)ic * us) : 0;
                        uint32_t d_addr = (uint32_t)(uintptr_t)(output_tile + ih * d_ih_mul * out_W_pitch + iw * us + ic * out_W_pitch * tile_H_pitch);

                        // 8 个字段共同描述一次 SAU 任务：
                        // ins1/2：算子模式、卷积核、步幅与定点截位；
                        // ins3/4：K/A/D 三路的步长；ins5/6：权重与输入地址；
                        // ins7/8：start、输出/偏置地址以及流水次数。
                        uint32_t ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
                        uint32_t ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
                        uint32_t ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
                        uint32_t ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
                        uint32_t ins6 = a_addr & 0xFFFFF;
                        uint32_t ins5 = k_addr & 0xFFFFF;
                        uint32_t ins8 = (b_addr & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                        uint32_t ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                        // msetins4 中含 start 位，写入它才真正启动计算；因此必须先
                        // 等待上一任务结束，再按“配置 -> 地址 -> 启动”的顺序发射。
                        kuiloong_ace_sau_wait_idle();
                        __kuiloong_ace_msetins1(ins1, ins2);
                        __kuiloong_ace_msetins2(ins3, ins4);
                        __kuiloong_ace_msetins3(ins5, ins6);
                        __kuiloong_ace_msetins4(ins7, ins8);
                    }
                }
            }

            kuiloong_ace_sau_wait_idle();
            DwconvCompactOutputTilePitch(output_tile, output_tile_base, current_tile_C,
                                         out_H, out_W, out_W_pitch,
                                         current_tile_out_H, tile_h,
                                         tile_H_pitch);
        }
    }

    if (free_kernel)
    {
        free(kernel_block);
    }
    if (bias_tile != NULL)
    {
        free(bias_tile);
    }
    if (kernel_tile != NULL)
    {
        free(kernel_tile);
    }
    free(output_tile);
    free(padded_tile);

    if (free_input)
    {
        free(input_blockA);
    }
    return output_blockD;
}

int8_t *Dwconv(int8_t *input_blockA, int in_C, int in_H, int in_W,
               int8_t *kernel_block, int16_t *bias,
               int Stride, int padding, int Cutbit,
               bool free_input = true,
               bool free_kernel = false)
{
    return DwconvImpl(input_blockA, in_C, in_H, in_W, kernel_block, bias,
                      Stride, padding, Cutbit, free_input, free_kernel, false);
}

int8_t *DwconvPackedKernel(int8_t *input_blockA, int in_C, int in_H, int in_W,
                           int8_t *kernel_block, int16_t *bias,
                           int Stride, int padding, int Cutbit,
                           bool free_input = true)
{
    return DwconvImpl(input_blockA, in_C, in_H, in_W, kernel_block, bias,
                      Stride, padding, Cutbit, free_input, false, true);
}

#endif
