//////////////////////////////////////////////////////////////////////////////////
// File Name:       conv1d.hpp
//////////////////////////////////////////////////////////////////////////////////
#ifndef __MATRIX_CONV1D_HPP__
#define __MATRIX_CONV1D_HPP__

#include "stdint.h"
#include "stdlib.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"  /* VEU instructions */
#include "gemm.hpp"          /* Gemm_i8 (SAU) */

#ifndef ACENN_ENABLE_DW1D_SAU_BLOCK_GEMM
#define ACENN_ENABLE_DW1D_SAU_BLOCK_GEMM 1
#endif

#ifndef KUILOONG_CONV1D_VMAC_TILE_L
#define KUILOONG_CONV1D_VMAC_TILE_L 16
#endif

static inline __attribute__((always_inline)) int8_t Conv1dSaturateI8(int32_t value)
{
    if (value > 127) return 127;
    if (value < -128) return -128;
    return (int8_t)value;
}

static inline __attribute__((always_inline)) int8_t Conv1dShiftSaturateI8(int32_t value, int16_t cutbit)
{
    value >>= cutbit;
    return Conv1dSaturateI8(value);
}

#if ACENN_ENABLE_DW1D_SAU_BLOCK_GEMM
static int8_t *DepthwiseConv1d_sau_block_gemm(int8_t *input, int8_t *kernel,
                                              int32_t channels, int32_t in_L,
                                              int32_t kernel_L, int32_t stride,
                                              int32_t padding, int16_t cutbit)
{
    if (stride != 1 || padding != 0 || kernel_L <= 0 || kernel_L > 16 ||
        channels <= 0 || in_L <= 0) {
        return NULL;
    }

    const int32_t us = 16;
    const int32_t out_L = in_L - kernel_L + 1;
    if (out_L <= 0) {
        return NULL;
    }

    const int32_t K_pad = ((kernel_L + us - 1) / us) * us;
    const int32_t max_block_C = us;
    const int32_t max_M = max_block_C * out_L;
    const int32_t max_M_pad = ((max_M + us - 1) / us) * us;

    ACENN_DEBUG("DepthwiseConv1d_sau_block_gemm: channels=%d, in_L=%d, kernel_L=%d, out_L=%d, cutbit=%d",
                channels, in_L, kernel_L, out_L, cutbit);

    int8_t *output = (int8_t *)malloc((uintptr_t)channels * out_L);
    int8_t *mat_a = (int8_t *)malloc((uintptr_t)max_M_pad * K_pad);
    int8_t *mat_b = (int8_t *)malloc((uintptr_t)K_pad * us);
    int16_t *bias = (int16_t *)malloc((uintptr_t)us * sizeof(int16_t));
    if (!output || !mat_a || !mat_b || !bias) {
        ACENN_DEBUG_LITE("DepthwiseConv1d_sau_block_gemm: MALLOC FAILED");
        if (output) free(output);
        if (mat_a) free(mat_a);
        if (mat_b) free(mat_b);
        if (bias) free(bias);
        return NULL;
    }

    for (int32_t n = 0; n < us; n++) {
        bias[n] = 0;
    }

    for (int32_t c_base = 0; c_base < channels; c_base += us) {
        const int32_t block_C = ((channels - c_base) < us) ? (channels - c_base) : us;
        const int32_t M = block_C * out_L;
        const int32_t M_pad = ((M + us - 1) / us) * us;

        for (int32_t row = 0; row < M_pad; row++) {
            int8_t *dst = mat_a + row * K_pad;
            if (row < M) {
                const int32_t local_c = row / out_L;
                const int32_t ol = row - local_c * out_L;
                const int8_t *win = input + (c_base + local_c) * in_L + ol;
                for (int32_t k = 0; k < kernel_L; k++) {
                    dst[k] = win[k];
                }
                for (int32_t k = kernel_L; k < K_pad; k++) {
                    dst[k] = 0;
                }
            } else {
                for (int32_t k = 0; k < K_pad; k++) {
                    dst[k] = 0;
                }
            }
        }

        for (int32_t k = 0; k < K_pad; k++) {
            int8_t *dst = mat_b + k * us;
            if (k < kernel_L) {
                for (int32_t n = 0; n < block_C; n++) {
                    dst[n] = kernel[(c_base + n) * kernel_L + k];
                }
                for (int32_t n = block_C; n < us; n++) {
                    dst[n] = 0;
                }
            } else {
                for (int32_t n = 0; n < us; n++) {
                    dst[n] = 0;
                }
            }
        }

        int8_t *gemm_out = Gemm_i8_keep_a(mat_a, mat_b, bias, M, kernel_L, block_C, cutbit);
        if (!gemm_out) {
            ACENN_DEBUG("DepthwiseConv1d_sau_block_gemm: Gemm_i8 failed at c_base=%d", c_base);
            free(bias);
            free(mat_b);
            free(mat_a);
            free(output);
            return NULL;
        }

        kuiloong_ace_sau_wait_idle();

        for (int32_t local_c = 0; local_c < block_C; local_c++) {
            int8_t *out = output + (c_base + local_c) * out_L;
            for (int32_t ol = 0; ol < out_L; ol++) {
                const int32_t row = local_c * out_L + ol;
                out[ol] = gemm_out[row * us + local_c];
            }
        }

        free(gemm_out);
    }

    free(bias);
    free(mat_b);
    free(mat_a);

    ACENN_DEBUG("DepthwiseConv1d_sau_block_gemm: done, output=%p", (void*)output);
    return output;
}
#endif

int8_t *Conv1d(int8_t *input, int8_t *kernel, int16_t *bias,
               int32_t out_C, int32_t in_C, int32_t in_L,
               int32_t kernel_L, int32_t stride, int32_t padding,
               int16_t cutbit)
{
    ACENN_DEBUG("Get in Conv1d");
    ACENN_DEBUG("Conv1d Info: in_C=%d, in_L=%d, out_C=%d, kernel_L=%d, stride=%d, padding=%d, cutbit=%d",
                in_C, in_L, out_C, kernel_L, stride, padding, cutbit);

    if (stride <= 0 || kernel_L <= 0 || in_C <= 0 || out_C <= 0 || in_L <= 0) {
        ACENN_DEBUG("Conv1d: invalid parameters");
        return NULL;
    }

    int32_t out_L = (in_L + 2 * padding - kernel_L) / stride + 1;
    if (out_L <= 0) {
        ACENN_DEBUG("Conv1d: invalid output length %d", out_L);
        return NULL;
    }

    ACENN_DEBUG("Conv1d: out_C=%d, out_L=%d", out_C, out_L);

    /* Allocate zero-padded input: [in_C][in_L + 2*padding] */
    int32_t padded_L = in_L + 2 * padding;
    int8_t *padded = NULL;
    if (padding > 0) {
        padded = (int8_t *)malloc((uintptr_t)in_C * padded_L * sizeof(int8_t));
        if (padded == NULL) {
            ACENN_DEBUG_LITE("Conv1d: MALLOC FAILED for padded input (%d bytes)", in_C * padded_L);
            return NULL;
        }
        /* zero-fill padding regions, copy original data */
        for (int32_t c = 0; c < in_C; c++) {
            int8_t *dst = padded + c * padded_L;
            int8_t *src = input  + c * in_L;
            for (int32_t i = 0; i < padding; i++)       dst[i] = 0;
            for (int32_t i = 0; i < in_L; i++)           dst[padding + i] = src[i];
            for (int32_t i = 0; i < padding; i++)       dst[padding + in_L + i] = 0;
        }
    } else {
        padded = input;
    }

    /* Allocate output buffer: [out_C][out_L] */
    int8_t *output = (int8_t *)malloc((uintptr_t)out_C * out_L * sizeof(int8_t));
    if (output == NULL) {
        ACENN_DEBUG_LITE("Conv1d: MALLOC FAILED for output (%d bytes)", out_C * out_L);
        if (padding > 0) free(padded);
        return NULL;
    }

    ACENN_DEBUG("Conv1d: loop dims: out_C=%d, out_L=%d, in_C=%d, kernel_L=%d", out_C, out_L, in_C, kernel_L);
    for (int32_t oc = 0; oc < out_C; oc++) {
        // ACENN_DEBUG("Conv1d: processing output channel %d/%d", oc + 1, out_C);
        int32_t bias_val = (bias != NULL) ? (int32_t)bias[oc] : 0;
        for (int32_t ol = 0; ol < out_L; ol++) {
            int32_t acc = bias_val;
            for (int32_t ic = 0; ic < in_C; ic++) {
                const int8_t *in_ptr  = padded + ic * padded_L + ol * stride;
                const int8_t *ker_ptr = kernel + (oc * in_C + ic) * kernel_L;
                for (int32_t k = 0; k < kernel_L; k++) {
                    acc += (int32_t)in_ptr[k] * (int32_t)ker_ptr[k];
                }
            }
            /* quantization: arithmetic right shift by cutbit */
            acc = acc >> cutbit;
            /* saturate to int8 range */
            if      (acc >  127) acc =  127;
            else if (acc < -128) acc = -128;
            output[oc * out_L + ol] = (int8_t)acc;
        }
    }

    if (padding > 0) free(padded);

    ACENN_DEBUG("Conv1d: done, output=%p", (void*)output);
    return output;
}


/*
 * SAU GEMM Conv1D with fixed 16xK input and 16x16 output tiles. The padded
 * kernel matrix is cached once so each input window tile is packed only once
 * and reused across every output-channel tile.
 */
int8_t *Conv1d_gemm_tiled(int8_t *input, int8_t *kernel, int16_t *bias,
                          int32_t out_C, int32_t in_C, int32_t in_L,
                          int32_t kernel_L, int32_t stride, int32_t padding,
                          int16_t cutbit)
{
    if (input == NULL || kernel == NULL || stride <= 0 || kernel_L <= 0 ||
        in_C <= 0 || out_C <= 0 || in_L <= 0) {
        return NULL;
    }

    const int32_t us = 16;
    const int32_t out_L = (in_L + 2 * padding - kernel_L) / stride + 1;
    const int32_t K = in_C * kernel_L;
    const int32_t K_pad = ((K + us - 1) / us) * us;
    const int32_t out_C_pad = ((out_C + us - 1) / us) * us;
    if (out_L <= 0 || K_pad <= 0 || (K_pad / us) > 63 ||
        (out_C_pad / us) > 127) {
        return NULL;
    }

    int8_t *output = (int8_t *)malloc((uintptr_t)out_C * out_L);
    int8_t *mat_a = (int8_t *)malloc((uintptr_t)us * K_pad);
    int8_t *mat_b = (int8_t *)malloc((uintptr_t)K_pad * out_C_pad);
    int16_t *bias_tile = (int16_t *)malloc((uintptr_t)us * sizeof(int16_t));
    int8_t *tile_output = (int8_t *)malloc((uintptr_t)us * us);
    if (output == NULL || mat_a == NULL || mat_b == NULL ||
        bias_tile == NULL || tile_output == NULL) {
        if (output != NULL) free(output);
        if (mat_a != NULL) free(mat_a);
        if (mat_b != NULL) free(mat_b);
        if (bias_tile != NULL) free(bias_tile);
        if (tile_output != NULL) free(tile_output);
        return NULL;
    }

    ACENN_DEBUG("Conv1d_gemm_tiled: out_L=%d K=%d K_pad=%d out_C=%d out_C_pad=%d",
                out_L, K, K_pad, out_C, out_C_pad);

    Gemm_i8_zero_i8(mat_b, K_pad * out_C_pad);
    for (int32_t ic = 0; ic < in_C; ic++) {
        for (int32_t k = 0; k < kernel_L; k++) {
            int8_t *dst = mat_b + (ic * kernel_L + k) * out_C_pad;
            for (int32_t oc = 0; oc < out_C; oc++) {
                dst[oc] = kernel[(oc * in_C + ic) * kernel_L + k];
            }
        }
    }

    for (int32_t ol_base = 0; ol_base < out_L; ol_base += us) {
        int32_t valid_m = out_L - ol_base;
        if (valid_m > us) valid_m = us;

        Gemm_i8_zero_i8(mat_a, us * K_pad);
        for (int32_t m = 0; m < valid_m; m++) {
            const int32_t ol = ol_base + m;
            int8_t *row = mat_a + m * K_pad;
            const int32_t window_start = ol * stride - padding;
            const bool full_window =
                window_start >= 0 && window_start + kernel_L <= in_L;

            if (full_window && kernel_L == 3) {
                const int8_t *src = input + window_start;
                int8_t *dst = row;
                for (int32_t ic = 0; ic < in_C; ic++) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    src += in_L;
                    dst += 3;
                }
            } else if (full_window && kernel_L == 5) {
                const int8_t *src = input + window_start;
                int8_t *dst = row;
                for (int32_t ic = 0; ic < in_C; ic++) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst[3] = src[3];
                    dst[4] = src[4];
                    src += in_L;
                    dst += 5;
                }
            } else {
                int32_t k_begin = 0;
                int32_t k_end = kernel_L;
                if (window_start < 0) k_begin = -window_start;
                if (window_start + k_end > in_L) k_end = in_L - window_start;

                for (int32_t ic = 0; ic < in_C; ic++) {
                    int8_t *dst = row + ic * kernel_L + k_begin;
                    const int8_t *src =
                        input + ic * in_L + window_start + k_begin;
                    for (int32_t k = k_begin; k < k_end; k++) {
                        *dst++ = *src++;
                    }
                }
            }
        }

        for (int32_t oc_base = 0; oc_base < out_C; oc_base += us) {
            int32_t valid_n = out_C - oc_base;
            if (valid_n > us) valid_n = us;
            for (int32_t n = 0; n < us; n++) {
                bias_tile[n] =
                    (bias != NULL && n < valid_n) ? bias[oc_base + n] : 0;
            }

            if (!Gemm_i8_run_tile(mat_a, mat_b + oc_base, bias_tile,
                                  tile_output, K_pad, cutbit,
                                  out_C_pad / us)) {
                free(tile_output);
                free(bias_tile);
                free(mat_b);
                free(mat_a);
                free(output);
                return NULL;
            }
            kuiloong_ace_sau_wait_idle();

            for (int32_t m = 0; m < valid_m; m++) {
                for (int32_t n = 0; n < valid_n; n++) {
                    output[(oc_base + n) * out_L + ol_base + m] =
                        tile_output[m * us + n];
                }
            }
        }
    }

    free(tile_output);
    free(bias_tile);
    free(mat_b);
    free(mat_a);
    return output;
}


int8_t *DepthwiseConv1d(int8_t *input, int8_t *kernel,
                        int32_t channels, int32_t in_L,
                        int32_t kernel_L, int32_t stride, int32_t padding,
                        int16_t cutbit)
{
    ACENN_DEBUG("Get in DepthwiseConv1d");
    ACENN_DEBUG("DWConv1d Info: channels=%d, in_L=%d, kernel_L=%d, stride=%d, padding=%d, cutbit=%d",
                channels, in_L, kernel_L, stride, padding, cutbit);

    if (stride <= 0 || kernel_L <= 0 || channels <= 0 || in_L <= 0) {
        ACENN_DEBUG("DepthwiseConv1d: invalid parameters");
        return NULL;
    }

    int32_t out_L = (in_L + 2 * padding - kernel_L) / stride + 1;
    if (out_L <= 0) {
        ACENN_DEBUG("DepthwiseConv1d: invalid output length %d", out_L);
        return NULL;
    }

    ACENN_DEBUG("DepthwiseConv1d: channels=%d, out_L=%d", channels, out_L);

    if (kernel_L == 3 && stride == 1 && padding == 1 && in_L >= 2) {
        int8_t *output = (int8_t *)malloc((uintptr_t)channels * out_L);
        if (output == NULL) {
            ACENN_DEBUG_LITE("DepthwiseConv1d: MALLOC FAILED for output (%d bytes)",
                             channels * out_L);
            return NULL;
        }

        for (int32_t c = 0; c < channels; c++) {
            const int8_t *src = input + c * in_L;
            const int8_t *ker = kernel + c * kernel_L;
            int8_t *dst = output + c * out_L;
            const int32_t k0 = ker[0];
            const int32_t k1 = ker[1];
            const int32_t k2 = ker[2];
            int32_t x0 = src[0];
            int32_t x1 = src[1];

            int32_t acc = x0 * k1 + x1 * k2;
            dst[0] = Conv1dShiftSaturateI8(acc, cutbit);
            for (int32_t ol = 1; ol < out_L - 1; ol++) {
                const int32_t x2 = src[ol + 1];
                acc = x0 * k0 + x1 * k1 + x2 * k2;
                dst[ol] = Conv1dShiftSaturateI8(acc, cutbit);
                x0 = x1;
                x1 = x2;
            }
            acc = x0 * k0 + x1 * k1;
            dst[out_L - 1] = Conv1dShiftSaturateI8(acc, cutbit);
        }
        return output;
    }

    int32_t padded_L = in_L + 2 * padding;
    int8_t *padded = NULL;
    if (padding > 0) {
        padded = (int8_t *)malloc((uintptr_t)channels * padded_L * sizeof(int8_t));
        if (padded == NULL) {
            ACENN_DEBUG_LITE("DepthwiseConv1d: MALLOC FAILED for padded input (%d bytes)", channels * padded_L);
            return NULL;
        }
        for (int32_t c = 0; c < channels; c++) {
            int8_t *dst = padded + c * padded_L;
            int8_t *src = input  + c * in_L;
            for (int32_t i = 0; i < padding; i++)  dst[i] = 0;
            for (int32_t i = 0; i < in_L; i++)      dst[padding + i] = src[i];
            for (int32_t i = 0; i < padding; i++)  dst[padding + in_L + i] = 0;
        }
    } else {
        padded = input;
    }

    int8_t *output = (int8_t *)malloc((uintptr_t)channels * out_L * sizeof(int8_t));
    if (output == NULL) {
        ACENN_DEBUG_LITE("DepthwiseConv1d: MALLOC FAILED for output (%d bytes)", channels * out_L);
        if (padding > 0) free(padded);
        return NULL;
    }

    /* Depthwise: each channel processed independently
       kernel layout: [channels][kernel_L] */
    for (int32_t c = 0; c < channels; c++) {
        const int8_t *ker_ptr = kernel + c * kernel_L;
        for (int32_t ol = 0; ol < out_L; ol++) {
            int32_t acc = 0;
            const int8_t *in_ptr = padded + c * padded_L + ol * stride;
            for (int32_t k = 0; k < kernel_L; k++) {
                acc += (int32_t)in_ptr[k] * (int32_t)ker_ptr[k];
            }
            acc = acc >> cutbit;
            if      (acc >  127) acc =  127;
            else if (acc < -128) acc = -128;
            output[c * out_L + ol] = (int8_t)acc;
        }
    }

    if (padding > 0) free(padded);

    ACENN_DEBUG("DepthwiseConv1d: done, output=%p", (void*)output);
    return output;
}

/*
 * DepthwiseConv1d_vmac — depthwise Conv1d accelerated by SAU/VEU.
 *
 * Each channel is processed independently:
 *   output[c][ol] = sum_k( input[c][ol*stride+k] * kernel[c][k] ) >> cutbit
 *
 * kernel layout: [channels][kernel_L]
 *
 * Fast paths:
 *   1. SAU block GEMM for no-pad/stride-1 small kernels.
 *   2. VEU vmul + vredsum for the general depthwise path.
 *
 * VEU path keeps one reusable input window instead of materializing a full
 * im2col buffer, so memory stays bounded by channels*K_pad plus small temps.
 */
int8_t *DepthwiseConv1d_vmac(int8_t *input, int8_t *kernel,
                              int32_t channels, int32_t in_L,
                              int32_t kernel_L, int32_t stride, int32_t padding,
                              int16_t cutbit)
{
    ACENN_DEBUG("DepthwiseConv1d_vmac: channels=%d, in_L=%d, kernel_L=%d, stride=%d, padding=%d, cutbit=%d",
                channels, in_L, kernel_L, stride, padding, cutbit);
    const int16_t effective_cutbit = cutbit;
    ACENN_DEBUG("DepthwiseConv1d_vmac: SAU/VEU fast path, effective cutbit=%d", effective_cutbit);

    if (stride <= 0 || kernel_L <= 0 || channels <= 0 || in_L <= 0) {
        ACENN_DEBUG("DepthwiseConv1d_vmac: invalid parameters");
        return NULL;
    }

    const int32_t out_L   = (in_L + 2 * padding - kernel_L) / stride + 1;
    if (out_L <= 0) { ACENN_DEBUG("DepthwiseConv1d_vmac: invalid out_L %d", out_L); return NULL; }

    ACENN_DEBUG("DepthwiseConv1d_vmac: out_L=%d", out_L);

#if ACENN_ENABLE_DW1D_SAU_BLOCK_GEMM
    if (padding == 0 && stride == 1 && kernel_L <= 16 && channels >= 16) {
        int8_t *sau_output = DepthwiseConv1d_sau_block_gemm(input, kernel, channels,
                                                            in_L, kernel_L, stride,
                                                            padding, effective_cutbit);
        if (sau_output != NULL) {
            ACENN_DEBUG("DepthwiseConv1d_vmac: using SAU block GEMM path");
            return sau_output;
        }
        ACENN_DEBUG("DepthwiseConv1d_vmac: SAU block GEMM failed, fallback VEU");
    }
#endif

    const int32_t K_pad = ((kernel_L + 15) / 16) * 16;

    int8_t *output      = (int8_t *)malloc((uintptr_t)channels * out_L);
    int8_t *ker_aligned = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *win_buf     = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *temp_mac    = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *temp_scalar = (int8_t *)malloc((uintptr_t)16);
    if (!output || !ker_aligned || !win_buf || !temp_mac || !temp_scalar) {
        ACENN_DEBUG_LITE("DepthwiseConv1d_vmac: MALLOC FAILED VEU buffers");
        if (output)      free(output);
        if (ker_aligned) free(ker_aligned);
        if (win_buf)     free(win_buf);
        if (temp_mac)    free(temp_mac);
        if (temp_scalar) free(temp_scalar);
        return NULL;
    }

    for (int32_t k = kernel_L; k < K_pad; k++) ker_aligned[k] = 0;
    for (int32_t k = kernel_L; k < K_pad; k++) win_buf[k] = 0;

    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
        MODE(CFG_I8)  | SHIFT(0)     | RESET(0),
        VEUCFG);
    __kuiloong_ace_vsetcsr((uint32_t)(8 * K_pad), VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

    const uint32_t win_buf_addr     = (uint32_t)(uintptr_t)win_buf;
    const uint32_t temp_mac_addr    = (uint32_t)(uintptr_t)temp_mac;
    const uint32_t temp_scalar_addr = (uint32_t)(uintptr_t)temp_scalar;

    ACENN_DEBUG("DepthwiseConv1d_vmac: VEU loop: channels=%d, out_L=%d, K_pad=%d",
                channels, out_L, K_pad);

    for (int32_t c = 0; c < channels; c++) {
        const int8_t *ker_src = kernel + c * kernel_L;
        for (int32_t k = 0; k < kernel_L; k++) ker_aligned[k] = ker_src[k];

        const uint32_t ker_addr = (uint32_t)(uintptr_t)ker_aligned;
        const int8_t *ch_input = input + c * in_L;
        int8_t *out = output + c * out_L;

        for (int32_t ol = 0; ol < out_L; ol++) {
            const int32_t base = ol * stride - padding;
            for (int32_t k = 0; k < kernel_L; k++) {
                const int32_t idx = base + k;
                win_buf[k] = (idx >= 0 && idx < in_L) ? ch_input[idx] : 0;
            }

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_mac_addr, VEUWADDR);
            __kuiloong_ace_vmul(win_buf_addr, ker_addr);

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_scalar_addr, VEUWADDR);
            __kuiloong_ace_vredsum(temp_mac_addr);

            kuiloong_ace_veu_wait_idle();
            out[ol] = Conv1dShiftSaturateI8((int32_t)temp_scalar[0], effective_cutbit);
        }
    }

    free(temp_scalar);
    free(temp_mac);
    free(win_buf);
    free(ker_aligned);

    ACENN_DEBUG("DepthwiseConv1d_vmac: done, output=%p", (void*)output);
    return output;
}

/*
 * Conv1d_vmac — inner dot product via VEU vmac + vredsum
 *
 * 对 padded 输入做 im2col，使每个输出位置 (ol) 的感受野在内存中连续
 * (长度 K = in_C × kernel_L，补零到 K_pad = ceil(K/16)×16)。
 * 对每个 (oc, ol) 发射两条 VEU 指令：
 *   1. vmac(in_row, ker_row) → temp_mac[K_pad]  元素乘
 *   2. vredsum(temp_mac)    → temp_scalar[0]    水平求和
 * CPU 再做 bias 加法、右移 cutbit、饱和裁剪。
 *
 * 注意：vmac/vredsum 以 CFG_I8 模式运行；若硬件内部累加器不超过 int8，
 * 则当乘积或累加和超出 [-128,127] 时结果将溢出。
 * 典型 NPU 设计会在内部使用更宽的累加器，请以实测结果为准。
 */
int8_t *Conv1d_vmac(int8_t *input, int8_t *kernel, int16_t *bias,
                    int32_t out_C, int32_t in_C, int32_t in_L,
                    int32_t kernel_L, int32_t stride, int32_t padding,
                    int16_t cutbit)
{
    ACENN_DEBUG("Conv1d_vmac: in_C=%d, in_L=%d, out_C=%d, kernel_L=%d, stride=%d, padding=%d, cutbit=%d",
                in_C, in_L, out_C, kernel_L, stride, padding, cutbit);

    if (stride <= 0 || kernel_L <= 0 || in_C <= 0 || out_C <= 0 || in_L <= 0) {
        ACENN_DEBUG("Conv1d_vmac: invalid parameters");
        return NULL;
    }

    const int32_t K     = in_C * kernel_L;
    const int32_t K_pad = ((K + 15) / 16) * 16;   /* 对齐到 16，VEU 向量宽度 */
    const int32_t out_L = (in_L + 2 * padding - kernel_L) / stride + 1;
    if (out_L <= 0) { ACENN_DEBUG("Conv1d_vmac: invalid out_L %d", out_L); return NULL; }

    ACENN_DEBUG("Conv1d_vmac: out_L=%d, K=%d, K_pad=%d", out_L, K, K_pad);

    {
        const int32_t tile_L_cfg = KUILOONG_CONV1D_VMAC_TILE_L;
        const int32_t tile_L_max = (tile_L_cfg > 0) ? tile_L_cfg : 1;

        int8_t *output      = (int8_t *)malloc((uintptr_t)out_C * out_L);
        int8_t *im2col_tile = (int8_t *)malloc((uintptr_t)tile_L_max * K_pad);
        int8_t *ker_buf     = (int8_t *)malloc((uintptr_t)K_pad);
        int8_t *temp_mac    = (int8_t *)malloc((uintptr_t)K_pad);
        int8_t *temp_scalar = (int8_t *)malloc((uintptr_t)16);
        if (!output || !im2col_tile || !ker_buf || !temp_mac || !temp_scalar) {
            ACENN_DEBUG_LITE("Conv1d_vmac: MALLOC FAILED tiled buffers");
            if (output)      free(output);
            if (im2col_tile) free(im2col_tile);
            if (ker_buf)     free(ker_buf);
            if (temp_mac)    free(temp_mac);
            if (temp_scalar) free(temp_scalar);
            return NULL;
        }

        __kuiloong_ace_vsetcsr(
            SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
            MODE(CFG_I8)  | SHIFT(0)     | RESET(0),
            VEUCFG);
        __kuiloong_ace_vsetcsr((uint32_t)(8 * K_pad), VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

        const uint32_t ker_buf_addr     = (uint32_t)(uintptr_t)ker_buf;
        const uint32_t temp_mac_addr    = (uint32_t)(uintptr_t)temp_mac;
        const uint32_t temp_scalar_addr = (uint32_t)(uintptr_t)temp_scalar;

        ACENN_DEBUG("Conv1d_vmac: tiled im2col VEU loop: out_C=%d, out_L=%d, K_pad=%d, tile_L=%d",
                    out_C, out_L, K_pad, tile_L_max);

        for (int32_t ol_base = 0; ol_base < out_L; ol_base += tile_L_max) {
            const int32_t tile_L = ((out_L - ol_base) < tile_L_max) ? (out_L - ol_base) : tile_L_max;

            for (int32_t tl = 0; tl < tile_L; tl++) {
                int8_t *row = im2col_tile + tl * K_pad;
                int32_t dst_idx = 0;
                const int32_t in_base = (ol_base + tl) * stride - padding;
                for (int32_t ic = 0; ic < in_C; ic++) {
                    const int8_t *src_ch = input + ic * in_L;
                    for (int32_t k = 0; k < kernel_L; k++) {
                        const int32_t in_idx = in_base + k;
                        row[dst_idx++] = (in_idx >= 0 && in_idx < in_L) ? src_ch[in_idx] : 0;
                    }
                }
                for (int32_t k = K; k < K_pad; k++) row[k] = 0;
            }

            for (int32_t oc = 0; oc < out_C; oc++) {
                const int32_t bias_val = (bias != NULL) ? (int32_t)bias[oc] : 0;
                const int8_t *ker_src = kernel + oc * K;
                for (int32_t k = 0; k < K; k++)     ker_buf[k] = ker_src[k];
                for (int32_t k = K; k < K_pad; k++) ker_buf[k] = 0;

                for (int32_t tl = 0; tl < tile_L; tl++) {
                    const uint32_t in_addr = (uint32_t)(uintptr_t)(im2col_tile + tl * K_pad);

                    kuiloong_ace_veu_wait_idle();
                    __kuiloong_ace_vsetcsr(temp_mac_addr, VEUWADDR);
                    __kuiloong_ace_vmul(in_addr, ker_buf_addr);

                    kuiloong_ace_veu_wait_idle();
                    __kuiloong_ace_vsetcsr(temp_scalar_addr, VEUWADDR);
                    __kuiloong_ace_vredsum(temp_mac_addr);

                    kuiloong_ace_veu_wait_idle();
                    output[oc * out_L + ol_base + tl] =
                        Conv1dShiftSaturateI8((int32_t)temp_scalar[0] + bias_val, cutbit);
                }
            }
        }

        free(temp_scalar);
        free(temp_mac);
        free(ker_buf);
        free(im2col_tile);

        ACENN_DEBUG("Conv1d_vmac: done, output=%p", (void*)output);
        return output;
    }

    /* ---- 零填充输入 [in_C][padded_L] ---- */
    int32_t padded_L = in_L + 2 * padding;
    int8_t *padded   = NULL;
    if (padding > 0) {
        padded = (int8_t *)malloc((uintptr_t)in_C * padded_L);
        if (!padded) { ACENN_DEBUG_LITE("Conv1d_vmac: MALLOC FAILED padded"); return NULL; }
        for (int32_t c = 0; c < in_C; c++) {
            int8_t *dst = padded + c * padded_L;
            int8_t *src = input  + c * in_L;
            for (int32_t i = 0; i < padding; i++) dst[i] = 0;
            for (int32_t i = 0; i < in_L; i++)    dst[padding + i] = src[i];
            for (int32_t i = 0; i < padding; i++) dst[padding + in_L + i] = 0;
        }
    } else {
        padded = input;
    }

    /* ---- im2col: [out_L][K_pad] ----
     * im2col[ol * K_pad + ic * kernel_L + k] = padded[ic][ol*stride + k]
     * 尾部补零到 K_pad */
    int8_t *im2col = (int8_t *)malloc((uintptr_t)out_L * K_pad);
    if (!im2col) {
        ACENN_DEBUG_LITE("Conv1d_vmac: MALLOC FAILED im2col");
        if (padding > 0) free(padded);
        return NULL;
    }
    for (int32_t ol = 0; ol < out_L; ol++) {
        int8_t *row = im2col + ol * K_pad;
        for (int32_t ic = 0; ic < in_C; ic++) {
            const int8_t *src = padded + ic * padded_L + ol * stride;
            for (int32_t k = 0; k < kernel_L; k++)
                row[ic * kernel_L + k] = src[k];
        }
        for (int32_t k = K; k < K_pad; k++) row[k] = 0;
    }

    /* ---- kernel 对齐: [out_C][K_pad]，每行补零到 K_pad ---- */
    int8_t *ker_aligned = (int8_t *)malloc((uintptr_t)out_C * K_pad);
    if (!ker_aligned) {
        ACENN_DEBUG_LITE("Conv1d_vmac: MALLOC FAILED ker_aligned");
        free(im2col);
        if (padding > 0) free(padded);
        return NULL;
    }
    for (int32_t oc = 0; oc < out_C; oc++) {
        int8_t *dst       = ker_aligned + oc * K_pad;
        const int8_t *src = kernel + oc * K;
        for (int32_t k = 0; k < K; k++)     dst[k] = src[k];
        for (int32_t k = K; k < K_pad; k++) dst[k] = 0;
    }

    /* ---- 输出 & 临时 buffer ---- */
    int8_t *output      = (int8_t *)malloc((uintptr_t)out_C * out_L);
    int8_t *temp_mac    = (int8_t *)malloc((uintptr_t)K_pad); /* vmac 结果: K_pad 个元素 */
    int8_t *temp_scalar = (int8_t *)malloc((uintptr_t)16);   /* vredsum 结果: 硬件写 16 字节，[0] 为 sum */
    if (!output || !temp_mac || !temp_scalar) {
        ACENN_DEBUG_LITE("Conv1d_vmac: MALLOC FAILED output/temp");
        if (output)      free(output);
        if (temp_mac)    free(temp_mac);
        if (temp_scalar) free(temp_scalar);
        free(ker_aligned); free(im2col);
        if (padding > 0) free(padded);
        return NULL;
    }

    /* ---- VEU 全局配置（只需设置一次）---- */
    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
        MODE(CFG_I8)  | SHIFT(0)     | RESET(0),
        VEUCFG);
    __kuiloong_ace_vsetcsr((uint32_t)(8 * K_pad), VEUVLEN); /* 向量长度（bit） */
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

    const uint32_t temp_mac_addr    = (uint32_t)(uintptr_t)temp_mac;
    const uint32_t temp_scalar_addr = (uint32_t)(uintptr_t)temp_scalar;

    ACENN_DEBUG("Conv1d_vmac: VEU loop: out_C=%d, out_L=%d, K_pad=%d", out_C, out_L, K_pad);

    /* ---- 主循环：每个 (oc, ol) 用 VEU 做点积 ---- */
    for (int32_t oc = 0; oc < out_C; oc++) {
        const int32_t  bias_val = (bias != NULL) ? (int32_t)bias[oc] : 0;
        const uint32_t ker_addr = (uint32_t)(uintptr_t)(ker_aligned + oc * K_pad);

        for (int32_t ol = 0; ol < out_L; ol++) {
            const uint32_t in_addr = (uint32_t)(uintptr_t)(im2col + ol * K_pad);

            /* Step 1: vmac — 元素乘，结果写入 temp_mac[K_pad] */
            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_mac_addr, VEUWADDR);
            __kuiloong_ace_vmul(in_addr, ker_addr);

            /* Step 2: vredsum — 水平累加 K_pad 个元素 → temp_scalar[0] */
            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_scalar_addr, VEUWADDR);
            __kuiloong_ace_vredsum(temp_mac_addr);

            /* Step 3: CPU 后处理：bias + 右移 + 饱和 */
            kuiloong_ace_veu_wait_idle();
            int32_t acc = (int32_t)temp_scalar[0] + bias_val;
            acc >>= cutbit;
            if      (acc >  127) acc =  127;
            else if (acc < -128) acc = -128;
            output[oc * out_L + ol] = (int8_t)acc;
        }
    }

    free(temp_scalar);
    free(temp_mac);
    free(ker_aligned);
    free(im2col);
    if (padding > 0) free(padded);

    ACENN_DEBUG("Conv1d_vmac: done, output=%p", (void*)output);
    return output;
}

/*
 * PointwiseConv1d_vmac — 1D pointwise Conv (kernel_L=1) with VEU vmul + vredsum
 *
 * Input layout : [in_C][in_L]
 * Kernel layout: [out_C][in_C]
 * Output layout: [out_C][in_L]
 *
 * Inner product for each output point:
 *   out[oc][ol] = sum_ic( input[ic][ol] * kernel[oc][ic] ) + bias[oc]
 *
 * Loop unrolling:
 *   Unroll ol by 2. Each iteration computes (ol, ol+1) for the same oc.
 *   This reduces loop overhead and improves kernel row reuse in registers/cache.
 */
int8_t *PointwiseConv1d_vmac(int8_t *input, int8_t *kernel, int16_t *bias,
                             int32_t out_C, int32_t in_C, int32_t in_L,
                             int16_t cutbit)
{
    /* Step 0: 参数检查与基础信息打印 */
    ACENN_DEBUG("PointwiseConv1d_vmac: out_C=%d, in_C=%d, in_L=%d, cutbit=%d",
                out_C, in_C, in_L, cutbit);

    if (out_C <= 0 || in_C <= 0 || in_L <= 0) {
        ACENN_DEBUG("PointwiseConv1d_vmac: invalid parameters");
        return NULL;
    }

    /* Step 1: 计算对齐后的向量长度，并申请所有工作缓冲区 */
    const int32_t K_pad = ((in_C + 15) / 16) * 16;

    int8_t *ker_buf     = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *output      = (int8_t *)malloc((uintptr_t)out_C * in_L);
    int8_t *x_buf0      = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *x_buf1      = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *temp_mac0   = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *temp_mac1   = (int8_t *)malloc((uintptr_t)K_pad);
    int8_t *sum_buf0    = (int8_t *)malloc((uintptr_t)16);
    int8_t *sum_buf1    = (int8_t *)malloc((uintptr_t)16);
    if (!ker_buf || !output || !x_buf0 || !x_buf1 || !temp_mac0 || !temp_mac1 || !sum_buf0 || !sum_buf1) {
        ACENN_DEBUG_LITE("PointwiseConv1d_vmac: MALLOC FAILED");
        if (ker_buf)     free(ker_buf);
        if (output)      free(output);
        if (x_buf0)      free(x_buf0);
        if (x_buf1)      free(x_buf1);
        if (temp_mac0)   free(temp_mac0);
        if (temp_mac1)   free(temp_mac1);
        if (sum_buf0)    free(sum_buf0);
        if (sum_buf1)    free(sum_buf1);
        return NULL;
    }

    /* Step 2: 一次性补零尾部；每次迭代仅覆盖有效区 [0, in_C) */
    for (int32_t ic = in_C; ic < K_pad; ic++) {
        ker_buf[ic] = 0;
        x_buf0[ic] = 0;
        x_buf1[ic] = 0;
    }

    /* Step 4: 配置 VEU 全局模式（I8、写回、清 OB、向量长度与掩码） */
    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
        MODE(CFG_I8)  | SHIFT(0)     | RESET(0),
        VEUCFG);
    __kuiloong_ace_vsetcsr((uint32_t)(8 * K_pad), VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

    /* Step 5: 预取常用缓冲区地址，减少循环内重复转换 */
    const uint32_t x_buf0_addr   = (uint32_t)(uintptr_t)x_buf0;
    const uint32_t x_buf1_addr   = (uint32_t)(uintptr_t)x_buf1;
    const uint32_t ker_buf_addr  = (uint32_t)(uintptr_t)ker_buf;
    const uint32_t temp_mac0_addr = (uint32_t)(uintptr_t)temp_mac0;
    const uint32_t temp_mac1_addr = (uint32_t)(uintptr_t)temp_mac1;
    const uint32_t sum_buf0_addr  = (uint32_t)(uintptr_t)sum_buf0;
    const uint32_t sum_buf1_addr  = (uint32_t)(uintptr_t)sum_buf1;

    /* Step 6: 主循环，按输出通道处理；ol 维度 2 路展开 */
    for (int32_t oc = 0; oc < out_C; oc++) {
        /* Step 6.0: 装载当前 oc 对应 kernel 行到可复用 ker_buf */
        const int8_t *ker_src = kernel + oc * in_C;
        for (int32_t ic = 0; ic < in_C; ic++) ker_buf[ic] = ker_src[ic];

        const uint32_t ker_addr = ker_buf_addr;
        const int32_t bias_val = (bias != NULL) ? (int32_t)bias[oc] : 0;

        int32_t ol = 0;
        for (; ol + 1 < in_L; ol += 2) {
            /* Step 6.1: 组装同一 oc 下相邻两个时刻 (ol, ol+1) 的输入向量 */
            for (int32_t ic = 0; ic < in_C; ic++) {
                const int32_t base = ic * in_L;
                x_buf0[ic] = input[base + ol];
                x_buf1[ic] = input[base + ol + 1];
            }

            /* Step 6.2: 路0执行 vmul + vredsum，得到位置 ol 的点积和 */
            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_mac0_addr, VEUWADDR);
            __kuiloong_ace_vmul(x_buf0_addr, ker_addr);

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(sum_buf0_addr, VEUWADDR);
            __kuiloong_ace_vredsum(temp_mac0_addr);

            /* Step 6.3: 路1执行 vmul + vredsum，得到位置 ol+1 的点积和 */
            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_mac1_addr, VEUWADDR);
            __kuiloong_ace_vmul(x_buf1_addr, ker_addr);

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(sum_buf1_addr, VEUWADDR);
            __kuiloong_ace_vredsum(temp_mac1_addr);

            /* Step 6.4: CPU 后处理（加 bias、右移 cutbit、int8 饱和）并写回 */
            kuiloong_ace_veu_wait_idle();
            int32_t acc0 = (int32_t)sum_buf0[0] + bias_val;
            int32_t acc1 = (int32_t)sum_buf1[0] + bias_val;
            acc0 >>= cutbit;
            acc1 >>= cutbit;
            if      (acc0 > 127)  acc0 = 127;
            else if (acc0 < -128) acc0 = -128;
            if      (acc1 > 127)  acc1 = 127;
            else if (acc1 < -128) acc1 = -128;
            output[oc * in_L + ol]     = (int8_t)acc0;
            output[oc * in_L + ol + 1] = (int8_t)acc1;
        }

        /* Step 7: 处理展开后剩余的尾元素（仅 1 个位置） */
        if (ol < in_L) {
            for (int32_t ic = 0; ic < in_C; ic++) x_buf0[ic] = input[ic * in_L + ol];

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(temp_mac0_addr, VEUWADDR);
            __kuiloong_ace_vmul(x_buf0_addr, ker_addr);

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(sum_buf0_addr, VEUWADDR);
            __kuiloong_ace_vredsum(temp_mac0_addr);

            kuiloong_ace_veu_wait_idle();
            int32_t acc = (int32_t)sum_buf0[0] + bias_val;
            acc >>= cutbit;
            if      (acc > 127)  acc = 127;
            else if (acc < -128) acc = -128;
            output[oc * in_L + ol] = (int8_t)acc;
        }
    }

    /* Step 8: 释放临时资源，输出 buffer 作为返回值保留给调用方 */
    free(sum_buf1);
    free(sum_buf0);
    free(temp_mac1);
    free(temp_mac0);
    free(x_buf1);
    free(x_buf0);
    free(ker_buf);

    ACENN_DEBUG("PointwiseConv1d_vmac: done, output=%p", (void*)output);
    return output;
}

/*
 * PointwiseConv1d_gemm -- 1D pointwise Conv (kernel_L=1) through SAU GEMM.
 *
 * Input  : [in_C][in_L]
 * Kernel : [out_C][in_C]
 * Output : [out_C][in_L]
 *
 * GEMM view:
 *   A[ol][ic] = input[ic][ol]       -> [in_L_pad][in_C_pad]
 *   B[ic][oc] = kernel[oc][ic]      -> [in_C_pad][out_C_pad]
 *   D = A * B + bias                -> [in_L_pad][out_C_pad]
 *
 * This replaces per-output-point VEU vmul/vredsum dispatch with coarser
 * SAU tiles, so the CPU mostly packs input/kernel and trims the padded result.
 */
int8_t *PointwiseConv1d_gemm(int8_t *input, int8_t *kernel, int16_t *bias,
                             int32_t out_C, int32_t in_C, int32_t in_L,
                             int16_t cutbit)
{
    ACENN_DEBUG("PointwiseConv1d_gemm: out_C=%d, in_C=%d, in_L=%d, cutbit=%d",
                out_C, in_C, in_L, cutbit);
    const int16_t effective_cutbit = cutbit;
    ACENN_DEBUG("PointwiseConv1d_gemm: effective cutbit=%d", effective_cutbit);

    if (out_C <= 0 || in_C <= 0 || in_L <= 0) {
        ACENN_DEBUG("PointwiseConv1d_gemm: invalid parameters");
        return NULL;
    }

    const int32_t us = 16;
    const int32_t M = in_L;
    const int32_t K = in_C;
    const int32_t N = out_C;
    const int32_t M_pad = ((M + us - 1) / us) * us;
    const int32_t K_pad = ((K + us - 1) / us) * us;
    const int32_t N_pad = ((N + us - 1) / us) * us;

    int8_t *output = (int8_t *)malloc((uintptr_t)out_C * in_L * sizeof(int8_t));
    if (!output) {
        ACENN_DEBUG_LITE("PointwiseConv1d_gemm: MALLOC FAILED output");
        return NULL;
    }

    /*
     * Keep the packed B tile small enough for the constrained lkssfull heap.
     * For K_pad=128, tile_OC=64 needs an 8192-byte mat_b buffer and tile_OC=32
     * still needs 4096 bytes, which can fail in later slices after other live
     * buffers fragment the heap. A 16-column tile keeps mat_b at 2048 bytes.
     */
    const int32_t tile_OC = (K_pad <= 64 && out_C >= 128) ? 128 :
                            (K_pad <= 64 && out_C >= 64)  ? 64  :
                            16;

    ACENN_DEBUG("PointwiseConv1d_gemm: M=%d K=%d N=%d M_pad=%d K_pad=%d N_pad=%d tile_N=%d",
                M, K, N, M_pad, K_pad, N_pad, tile_OC);

    int8_t *mat_a = (int8_t *)malloc((uintptr_t)M_pad * K_pad * sizeof(int8_t));
    int8_t *mat_b = (int8_t *)malloc((uintptr_t)K_pad * tile_OC * sizeof(int8_t));
    int16_t *bias_pad = (int16_t *)malloc((uintptr_t)tile_OC * sizeof(int16_t));
    if (!mat_a || !mat_b || !bias_pad) {
        ACENN_DEBUG_LITE("PointwiseConv1d_gemm: MALLOC FAILED tile buffers");
        if (mat_a) free(mat_a);
        if (mat_b) free(mat_b);
        if (bias_pad) free(bias_pad);
        free(output);
        return NULL;
    }

    for (int32_t ol = 0; ol < M_pad; ol++) {
        int8_t *row = mat_a + ol * K_pad;
        if (ol < in_L) {
            for (int32_t ic = 0; ic < in_C; ic++) {
                row[ic] = input[ic * in_L + ol];
            }
            for (int32_t ic = in_C; ic < K_pad; ic++) {
                row[ic] = 0;
            }
        } else {
            for (int32_t ic = 0; ic < K_pad; ic++) {
                row[ic] = 0;
            }
        }
    }

    for (int32_t oc_base = 0; oc_base < out_C; oc_base += tile_OC) {
        const int32_t tile_N = (out_C - oc_base) < tile_OC ? (out_C - oc_base) : tile_OC;
        const int32_t tile_N_pad = ((tile_N + us - 1) / us) * us;

        for (int32_t ic = 0; ic < K_pad; ic++) {
            int8_t *row = mat_b + ic * tile_N_pad;
            if (ic < in_C) {
                for (int32_t n = 0; n < tile_N; n++) {
                    row[n] = kernel[(oc_base + n) * in_C + ic];
                }
                for (int32_t n = tile_N; n < tile_N_pad; n++) {
                    row[n] = 0;
                }
            } else {
                for (int32_t n = 0; n < tile_N_pad; n++) {
                    row[n] = 0;
                }
            }
        }

        for (int32_t n = 0; n < tile_N_pad; n++) {
            bias_pad[n] = (bias != NULL && n < tile_N) ? bias[oc_base + n] : 0;
        }

        int8_t *gemm_out = Gemm_i8_keep_a(mat_a, mat_b, bias_pad, M, K, tile_N, effective_cutbit);
        if (!gemm_out) {
            free(mat_a);
            free(mat_b);
            free(bias_pad);
            free(output);
            ACENN_DEBUG("PointwiseConv1d_gemm: Gemm_i8 returned NULL for oc_base=%d", oc_base);
            return NULL;
        }

        kuiloong_ace_sau_wait_idle();

        for (int32_t n = 0; n < tile_N; n++) {
            const int32_t oc = oc_base + n;
            for (int32_t ol = 0; ol < in_L; ol++) {
                output[oc * in_L + ol] = gemm_out[ol * tile_N_pad + n];
            }
        }

        free(gemm_out);
    }

    free(mat_a);
    free(mat_b);
    free(bias_pad);

    ACENN_DEBUG("PointwiseConv1d_gemm: done, output=%p", (void*)output);
    return output;
}

int8_t *PointwiseConv1d_gemm_packedB(int8_t *input, int8_t *kernel_packed, int16_t *bias,
                                     int32_t out_C, int32_t in_C, int32_t in_L,
                                     int16_t cutbit)
{
    ACENN_DEBUG("PointwiseConv1d_gemm_packedB: out_C=%d, in_C=%d, in_L=%d, cutbit=%d",
                out_C, in_C, in_L, cutbit);
    const int16_t effective_cutbit = cutbit;

    if (out_C <= 0 || in_C <= 0 || in_L <= 0) {
        ACENN_DEBUG("PointwiseConv1d_gemm_packedB: invalid parameters");
        return NULL;
    }

    const int32_t us = 16;
    const int32_t M = in_L;
    const int32_t K = in_C;
    const int32_t N = out_C;
    const int32_t M_pad = ((M + us - 1) / us) * us;
    const int32_t K_pad = ((K + us - 1) / us) * us;
    const int32_t N_pad = ((N + us - 1) / us) * us;
    const int32_t tile_OC = (K_pad <= 64 && out_C >= 128) ? 128 :
                            (K_pad <= 64 && out_C >= 64)  ? 64  :
                            16;

    ACENN_DEBUG("PointwiseConv1d_gemm_packedB: M=%d K=%d N=%d M_pad=%d K_pad=%d N_pad=%d tile_N=%d",
                M, K, N, M_pad, K_pad, N_pad, tile_OC);

    int8_t *output = (int8_t *)malloc((uintptr_t)out_C * in_L * sizeof(int8_t));
    if (!output) {
        ACENN_DEBUG_LITE("PointwiseConv1d_gemm_packedB: MALLOC FAILED output");
        return NULL;
    }

    int8_t *mat_a = (int8_t *)malloc((uintptr_t)M_pad * K_pad * sizeof(int8_t));
    int16_t *bias_pad = (int16_t *)malloc((uintptr_t)tile_OC * sizeof(int16_t));
    if (!mat_a || !bias_pad) {
        ACENN_DEBUG_LITE("PointwiseConv1d_gemm_packedB: MALLOC FAILED tile buffers");
        if (mat_a) free(mat_a);
        if (bias_pad) free(bias_pad);
        free(output);
        return NULL;
    }

    for (int32_t ol = 0; ol < M_pad; ol++) {
        int8_t *row = mat_a + ol * K_pad;
        if (ol < in_L) {
            for (int32_t ic = 0; ic < in_C; ic++) {
                row[ic] = input[ic * in_L + ol];
            }
            for (int32_t ic = in_C; ic < K_pad; ic++) {
                row[ic] = 0;
            }
        } else {
            for (int32_t ic = 0; ic < K_pad; ic++) {
                row[ic] = 0;
            }
        }
    }

    uintptr_t packed_offset = 0;
    for (int32_t oc_base = 0; oc_base < out_C; oc_base += tile_OC) {
        const int32_t tile_N = (out_C - oc_base) < tile_OC ? (out_C - oc_base) : tile_OC;
        const int32_t tile_N_pad = ((tile_N + us - 1) / us) * us;
        int8_t *mat_b = kernel_packed + packed_offset;
        packed_offset += (uintptr_t)K_pad * tile_N_pad;

        for (int32_t n = 0; n < tile_N_pad; n++) {
            bias_pad[n] = (bias != NULL && n < tile_N) ? bias[oc_base + n] : 0;
        }

        int8_t *gemm_out = Gemm_i8_keep_a(mat_a, mat_b, bias_pad, M, K, tile_N, effective_cutbit);
        if (!gemm_out) {
            free(mat_a);
            free(bias_pad);
            free(output);
            ACENN_DEBUG("PointwiseConv1d_gemm_packedB: Gemm_i8 returned NULL for oc_base=%d", oc_base);
            return NULL;
        }

        kuiloong_ace_sau_wait_idle();

        for (int32_t n = 0; n < tile_N; n++) {
            const int32_t oc = oc_base + n;
            for (int32_t ol = 0; ol < in_L; ol++) {
                output[oc * in_L + ol] = gemm_out[ol * tile_N_pad + n];
            }
        }

        free(gemm_out);
    }

    free(mat_a);
    free(bias_pad);

    ACENN_DEBUG("PointwiseConv1d_gemm_packedB: done, output=%p", (void*)output);
    return output;
}


/*
 * Conv1d_gemm — 将 Conv1d 转化为 GEMM，由 SAU 硬件全量计算
 *
 * 数学等价：
 *   output[out_L][out_C] = im2col[out_L][K] × kernel_T[K][out_C] + bias[out_C]
 *
 * 其中 K = in_C × kernel_L，
 *      im2col[ol][ic*kernel_L+k]  = padded[ic][ol*stride+k]，
 *      kernel_T[ic*kernel_L+k][oc] = kernel[oc][ic*kernel_L+k]。
 *
 * A = im2col   [out_L_pad][K_pad]  ← Gemm_i8 的 input_blockA（会被内部 free）
 * B = kernel_T [K_pad][out_C_pad]  ← Gemm_i8 的 input_blockB（[K][N] row-major）
 *
 * Gemm_i8 在硬件内完成：偏置加法（bias 按 out_C 列索引）、cutbit 右移、int8 饱和。
 * 输出 gemm_out 是 [out_L_pad][out_C_pad] row-major，
 * 裁剪并转置为 [out_C][out_L] 后返回。
 *
 * 注意：若实测结果错误，说明 Gemm_i8 内部 transpose_mode=1 对 B 做了转置，
 * 此时将 kernel_T 改为不转置（直接 pad kernel[out_C][K] 到 [out_C_pad][K_pad]，
 * 并相应调整 im2col / kernel_T 的角色）即可。
 */
int8_t *Conv1d_gemm(int8_t *input, int8_t *kernel, int16_t *bias,
                    int32_t out_C, int32_t in_C, int32_t in_L,
                    int32_t kernel_L, int32_t stride, int32_t padding,
                    int16_t cutbit)
{
    ACENN_DEBUG("Conv1d_gemm: in_C=%d, in_L=%d, out_C=%d, kernel_L=%d, stride=%d, padding=%d, cutbit=%d",
                in_C, in_L, out_C, kernel_L, stride, padding, cutbit);

    if (stride <= 0 || kernel_L <= 0 || in_C <= 0 || out_C <= 0 || in_L <= 0) {
        ACENN_DEBUG("Conv1d_gemm: invalid parameters");
        return NULL;
    }

    const int32_t us    = 16;
    const int32_t K     = in_C * kernel_L;                        /* = 20 */
    const int32_t out_L = (in_L + 2 * padding - kernel_L) / stride + 1;
    if (out_L <= 0) { ACENN_DEBUG("Conv1d_gemm: invalid out_L %d", out_L); return NULL; }

    /* Gemm_i8 内部会对 M/K/N 分别做 ceil(x/16)*16，这里预先计算便于 buffer 分配 */
    const int32_t K_pad     = ((K     + us - 1) / us) * us;  /* = 32 */
    const int32_t out_L_pad = ((out_L + us - 1) / us) * us;  /* = 160 */
    const int32_t out_C_pad = ((out_C + us - 1) / us) * us;  /* = 32  */

    ACENN_DEBUG("Conv1d_gemm: out_L=%d K=%d K_pad=%d out_L_pad=%d out_C_pad=%d",
                out_L, K, K_pad, out_L_pad, out_C_pad);

    /* ---- 零填充输入 [in_C][padded_L] ---- */
    int32_t padded_L = in_L + 2 * padding;
    int8_t *padded   = NULL;
    if (padding > 0) {
        padded = (int8_t *)malloc((uintptr_t)in_C * padded_L);
        if (!padded) { ACENN_DEBUG_LITE("Conv1d_gemm: MALLOC FAILED padded"); return NULL; }
        for (int32_t c = 0; c < in_C; c++) {
            int8_t *dst = padded + c * padded_L;
            int8_t *src = input  + c * in_L;
            for (int32_t i = 0; i < padding; i++) dst[i] = 0;
            for (int32_t i = 0; i < in_L; i++)    dst[padding + i] = src[i];
            for (int32_t i = 0; i < padding; i++) dst[padding + in_L + i] = 0;
        }
    } else {
        padded = input;
    }

    /* ---- A = im2col: [out_L_pad][K_pad] row-major ----
     * A[ol][ic*kernel_L+k] = padded[ic][ol*stride+k]
     * 超出 out_L 的行及超出 K 的列全部补 0
     * Gemm_i8 会 free 此 buffer（它是 input_blockA） */
    int8_t *im2col = (int8_t *)malloc((uintptr_t)out_L_pad * K_pad);
    if (!im2col) {
        ACENN_DEBUG_LITE("Conv1d_gemm: MALLOC FAILED im2col");
        if (padding > 0) free(padded);
        return NULL;
    }
    for (int32_t ol = 0; ol < out_L; ol++) {
        int8_t *row = im2col + ol * K_pad;
        for (int32_t ic = 0; ic < in_C; ic++) {
            const int8_t *src = padded + ic * padded_L + ol * stride;
            for (int32_t k = 0; k < kernel_L; k++)
                row[ic * kernel_L + k] = src[k];
        }
        for (int32_t k = K; k < K_pad; k++) row[k] = 0;
    }
    /* 补零行 */
    for (int32_t ol = out_L; ol < out_L_pad; ol++)
        for (int32_t k = 0; k < K_pad; k++)
            im2col[ol * K_pad + k] = 0;

    /* ---- B = kernel_T: [K_pad][out_C_pad] row-major ----
     * B[k][oc] = kernel[oc][k]  （kernel 的转置，再补零对齐）
     * 这是 Gemm_i8 期望的 [K][N] 布局：
     *   b_addr = B + us*j 定位到第 j 组 16 列（第 0 行的偏移）
     *   SAU 以 N=out_C_pad 为行步长自动遍历后续 K 行 */
    int8_t *kernel_T = (int8_t *)malloc((uintptr_t)K_pad * out_C_pad);
    if (!kernel_T) {
        ACENN_DEBUG_LITE("Conv1d_gemm: MALLOC FAILED kernel_T");
        free(im2col);
        if (padding > 0) free(padded);
        return NULL;
    }
    for (int32_t k = 0; k < K_pad; k++) {
        int8_t *row = kernel_T + k * out_C_pad;
        if (k < K) {
            for (int32_t oc = 0; oc < out_C; oc++)
                row[oc] = kernel[oc * K + k];
            for (int32_t oc = out_C; oc < out_C_pad; oc++) row[oc] = 0;
        } else {
            for (int32_t oc = 0; oc < out_C_pad; oc++) row[oc] = 0;
        }
    }

    /* ---- SAU GEMM ----
     * Gemm_i8(A, B, bias, M, K, N, cutbit)
     *   M = out_L  → 内部 pad 到 out_L_pad
     *   K = K(20)  → 内部 pad 到 K_pad(32)，flow_loop_times = K_pad/16 = 2
     *   N = out_C  → 内部 pad 到 out_C_pad
     *   bias 按 N 列（= out_C）索引，与 bias[oc] 对应 ✓
     *   Gemm_i8 内部 free im2col；kernel_T 由本函数 free */
    int8_t *gemm_out = Gemm_i8(im2col, kernel_T, bias, out_L, K, out_C, cutbit);
    /* im2col 已被 Gemm_i8 释放 */

    /* 等待 SAU 最后一个 tile 完成 */
    kuiloong_ace_sau_wait_idle();

    free(kernel_T);
    if (padding > 0) free(padded);

    if (!gemm_out) {
        ACENN_DEBUG("Conv1d_gemm: Gemm_i8 returned NULL");
        return NULL;
    }

    /* ---- 裁剪 + 转置：[out_L_pad][out_C_pad] → [out_C][out_L] ----
     * gemm_out[ol * out_C_pad + oc] → output[oc * out_L + ol] */
    int8_t *output = (int8_t *)malloc((uintptr_t)out_C * out_L);
    if (!output) {
        ACENN_DEBUG_LITE("Conv1d_gemm: MALLOC FAILED output");
        free(gemm_out);
        return NULL;
    }
    for (int32_t oc = 0; oc < out_C; oc++)
        for (int32_t ol = 0; ol < out_L; ol++)
            output[oc * out_L + ol] = gemm_out[ol * out_C_pad + oc];

    free(gemm_out);

    ACENN_DEBUG("Conv1d_gemm: done, output=%p", (void*)output);
    return output;
}

#endif /* __MATRIX_CONV1D_HPP__ */
