
#ifndef __MATRIX_CONV_TEST_HPP__
#define __MATRIX_CONV_TEST_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "padding.hpp"
#include "matrix/gemm.hpp"

static void Conv2dRunNpuTile(int8_t *a_base, int8_t *kernel_block_p, int16_t *bias,
                             int8_t *d_base, int32_t out_C, int32_t in_C,
                             int32_t out_H_total, int32_t out_W_pitch,
                             int32_t a_H, int32_t a_W,
                             int32_t tile_out_H, int32_t output_h_start,
                             int32_t Stride, int32_t Cutbit, int32_t kernel_out_C_pitch)
{
    const int us = 16;
    const bool stride2 = (Stride == 2);

    uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
    uint32_t a_addr, k_addr, d_addr;
    int32_t id = 0, bias_address = bias ? (uint32_t)(uintptr_t)bias : 0;
    int32_t transpose_mode = 0, conv_kernel = 3;
    int32_t shift_mode = 0;
    int32_t register_mode = 0, work_mode = 1;
    int32_t flow_times, flow_mode;
    int32_t cutbit = Cutbit;
    int32_t stride_mode = Stride - 1;

    const int oc_blocks = (out_C + us - 1) / us;
    const int a_ch = a_H;
    const int a_x = (a_W + us - 1) / us;
    const int k_ch = conv_kernel * conv_kernel;
    const int k_x = (out_C + us - 1) / us;
    const int d_ch = out_H_total;
    const int d_x = (out_W_pitch + us - 1) / us;

    ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
    ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
    ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
    ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
    __kuiloong_ace_msetins1(ins1, ins2);
    __kuiloong_ace_msetins2(ins3, ins4);

    const int ih_limit = tile_out_H;
    const int iw_limit = (out_W_pitch + us - 1) / us;
    const int ic_step = stride2 ? 8 : 16;
    const int ic_blocks = (in_C + ic_step - 1) / ic_step;
    const int ic_main_blocks = ic_blocks - 1;
    const int ic_tail_times = in_C - ic_main_blocks * ic_step;

    const int a_ic_stride = a_H * a_W * ic_step;
    const int a_iw_stride = stride2 ? (us * 2) : us;
    const int a_ih_stride = stride2 ? (a_W * 2) : a_W;
    const int k_ic_stride = (k_ch * kernel_out_C_pitch * ic_step);
    const int d_oc_stride = out_W_pitch * out_H_total * us;
    const uintptr_t k_base = (uintptr_t)kernel_block_p;

    for (int oc = 0; oc < oc_blocks; ++oc)
    {
        int8_t *d_oc_base = d_base + oc * d_oc_stride + output_h_start * out_W_pitch;

        for (int ih = 0; ih < ih_limit; ++ih)
        {
            uint32_t d_addr_iw = (uint32_t)(uintptr_t)(d_oc_base + ih * out_W_pitch);
            int8_t *a_ih_base = a_base + ih * a_ih_stride;

            for (int iw = 0; iw < iw_limit; ++iw)
            {
                uint32_t d_addr_cur = d_addr_iw;
                int8_t *a_iw_base = a_ih_base + iw * a_iw_stride;

                for (int ic = 0; ic < ic_main_blocks; ++ic)
                {
                    flow_times = ic_step;
                    flow_mode = 2;
                    work_mode = 0;
                    a_addr = (uint32_t)(uintptr_t)(a_iw_base + ic * a_ic_stride);
                    k_addr = (uint32_t)(k_base + (uintptr_t)ic * k_ic_stride + (uintptr_t)oc * us);
                    d_addr = d_addr_cur;
                    ins6 = a_addr & 0xFFFFF;
                    ins5 = k_addr & 0xFFFFF;
                    ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                    ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                    kuiloong_ace_sau_wait_idle();
                    __kuiloong_ace_msetins3(ins5, ins6);
                    __kuiloong_ace_msetins4(ins7, ins8);
                }

                {
                    int ic = ic_main_blocks;
                    flow_times = ic_tail_times;
                    flow_mode = 1;
                    work_mode = 2;
                    a_addr = (uint32_t)(uintptr_t)(a_iw_base + ic * a_ic_stride);
                    k_addr = (uint32_t)(k_base + (uintptr_t)ic * k_ic_stride + (uintptr_t)oc * us);
                    d_addr = d_addr_cur;
                    uint32_t bias_address = bias ? (uint32_t)(uintptr_t)(bias + oc * us) : 0;
                    ins6 = a_addr & 0xFFFFF;
                    ins5 = k_addr & 0xFFFFF;
                    ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                    ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                    if (flow_times > 0)
                    {
                        kuiloong_ace_sau_wait_idle();
                        __kuiloong_ace_msetins3(ins5, ins6);
                        __kuiloong_ace_msetins4(ins7, ins8);
                    }
                }

                d_addr_iw += us;
            }
        }
    }
}

static bool Conv2dOutputShape(int32_t in_H, int32_t in_W, int32_t kernel_H,
                              int32_t Stride, int32_t padding,
                              int32_t *out_H, int32_t *out_W)
{
    if (in_H <= 0 || in_W <= 0 || kernel_H <= 0 || Stride <= 0 || padding < 0)
    {
        return false;
    }
    if (kernel_H == 3 && Stride == 2 && padding == 0)
    {
        *out_H = (in_H - 1) / Stride + 1;
        *out_W = (in_W - 1) / Stride + 1;
        return true;
    }

    const int numerator_H = in_H + 2 * padding - kernel_H;
    const int numerator_W = in_W + 2 * padding - kernel_H;
    if (numerator_H < 0 || numerator_W < 0)
    {
        return false;
    }
    *out_H = numerator_H / Stride + 1;
    *out_W = numerator_W / Stride + 1;
    return true;
}

static void Conv2dSaveInputRow(const int8_t *input_block, int8_t *saved_row,
                               int32_t in_C, int32_t in_H, int32_t in_W,
                               int32_t input_y)
{
    for (int c = 0; c < in_C; ++c)
    {
        const int8_t *src = input_block + (uintptr_t)c * in_H * in_W + (uintptr_t)input_y * in_W;
        int8_t *dst = saved_row + (uintptr_t)c * in_W;
        for (int x = 0; x < in_W; ++x)
        {
            dst[x] = src[x];
        }
    }
}

static void Conv2dPatchPaddedTileTopRow(int8_t *padded_tile, const int8_t *saved_row,
                                        int32_t in_C, int32_t in_W,
                                        int32_t tile_H, int32_t padding,
                                        int32_t tile_W_pitch)
{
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
    if (copy_len < 0)
    {
        copy_len = 0;
    }

    for (int c = 0; c < in_C; ++c)
    {
        int8_t *out_row = padded_tile + (uintptr_t)c * tile_W_pitch * tile_H;
        const int8_t *src = saved_row + (uintptr_t)c * in_W;
        for (int x = 0; x < tile_W_pitch; ++x)
        {
            out_row[x] = 0;
        }
        for (int x = 0; x < copy_len; ++x)
        {
            out_row[copy_start + x] = src[x];
        }
    }
}

int8_t *Conv2dTo(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
                 int8_t *output_blockD,
                 int32_t out_C, int32_t in_C, int32_t in_H, int32_t in_W, int32_t kernel_H,
                 int32_t Stride, int32_t padding, int32_t Cutbit, int32_t kernel_out_C_pitch = 0)
{
    if (input_block == NULL || kernel_block == NULL || output_blockD == NULL)
    {
        ACENN_DEBUG("❌ Conv invalid input: input=%p, kernel=%p, output=%p", (void*)input_block, (void*)kernel_block, (void*)output_blockD);
        return NULL;
    }
    if (!((padding == 0 || padding == 1) && (Stride == 1 || Stride == 2)) || kernel_H != 3)
    {
        ACENN_DEBUG("❌ Conv parameter error: kernel=%d, padding=%d, Stride=%d", kernel_H, padding, Stride);
        return NULL;
    }
	int8_t *input_block_p = input_block;
	int8_t *kernel_block_p = kernel_block;
	// ACENN_DEBUG("Opt:(input,kernel,bias)=(%p,%p,%p)", (void*)input_block, (void*)kernel_block, (void*)bias);
	// ACENN_DEBUG("Opt:(input,kernel,bias)=(%p,%p,%p)", (void*)input_block_p, (void*)kernel_block_p, (void*)bias);


    const int us = 16;
    if (kernel_out_C_pitch <= 0)
    {
        kernel_out_C_pitch = out_C;
    }
    if (kernel_out_C_pitch < out_C)
    {
        ACENN_DEBUG("❌ Conv packed kernel pitch error: pitch=%d, out_C=%d", kernel_out_C_pitch, out_C);
        return NULL;
    }
    int out_H = 0;
    int out_W = 0;
    if (!Conv2dOutputShape(in_H, in_W, kernel_H, Stride, padding, &out_H, &out_W))
    {
        ACENN_DEBUG("❌ Conv output shape error: in=(%d,%d), kernel=%d, padding=%d, Stride=%d",
                    in_H, in_W, kernel_H, padding, Stride);
        return NULL;
    }
    const int out_W_pitch = PaddingNpuOutputPitch(out_W, us);
    const int input_W_pitch = PaddingNpuInputPitch(in_W, out_W_pitch, kernel_H, Stride, padding, us);
    const int oc_blocks = (out_C + us - 1) / us;
    if ((input_W_pitch / us) > 127 || (out_W_pitch / us) > 127 || oc_blocks > 127)
    {
        ACENN_DEBUG("❌ Conv hardware shape error: input_W_pitch=%d, out_W_pitch=%d, oc_blocks=%d",
                    input_W_pitch, out_W_pitch, oc_blocks);
        return NULL;
    }
    const bool need_output_compact = (out_W_pitch != out_W);
    int8_t *npu_output = output_blockD;

#ifndef KUILOONG_CONV2D_PAD_TILE_OUT_H
#define KUILOONG_CONV2D_PAD_TILE_OUT_H 8
#endif

    const int max_tile_out_H = KUILOONG_CONV2D_PAD_TILE_OUT_H;
    const int max_tile_input_H_min = (max_tile_out_H - 1) * Stride + kernel_H;
    const int max_tile_input_H = (Stride == 2)
                                   ? PaddingRoundUp(max_tile_input_H_min, 2)
                                   : max_tile_input_H_min;
    if (max_tile_out_H <= 0 || max_tile_out_H > 255 || max_tile_input_H > 255)
    {
        ACENN_DEBUG("❌ Conv tile shape error: tile_out_H=%d, tile_input_H=%d",
                    max_tile_out_H, max_tile_input_H);
        return NULL;
    }
    int8_t *padded_tile = (int8_t *)malloc((uintptr_t)in_C * max_tile_input_H * input_W_pitch * sizeof(int8_t));
    if (padded_tile == NULL)
    {
        ACENN_DEBUG_LITE("❌ Conv MALLOC FAILED! Not enough memory for padded tile, need %d bytes",
                    (in_C * max_tile_input_H * input_W_pitch * sizeof(int8_t)));
        return NULL;
    }

    if (need_output_compact)
    {
        const int npu_output_bytes = ((out_C + us - 1) / us) * us * out_H * out_W_pitch * sizeof(int8_t);
        npu_output = (int8_t *)malloc(npu_output_bytes);
        if (npu_output == NULL)
        {
            ACENN_DEBUG_LITE("❌ Conv MALLOC FAILED! Not enough memory for padded output, need %d bytes",
                        npu_output_bytes);
            free(padded_tile);
            return NULL;
        }
        Gemm_i8_zero_i8(npu_output, npu_output_bytes);
    }

    const bool inplace_tiled_halo = (input_block_p == output_blockD &&
                                     npu_output == output_blockD &&
                                     Stride == 1 && padding == 1 &&
                                     kernel_H == 3 && max_tile_out_H < out_H);
    int8_t *saved_halo_row = NULL;
    if (inplace_tiled_halo)
    {
        saved_halo_row = (int8_t *)malloc((uintptr_t)in_C * in_W * sizeof(int8_t));
        if (saved_halo_row == NULL)
        {
            ACENN_DEBUG_LITE("❌ Conv MALLOC FAILED! Not enough memory for inplace halo row, need %d bytes",
                        (in_C * in_W * sizeof(int8_t)));
            free(padded_tile);
            if (need_output_compact)
            {
                free(npu_output);
            }
            return NULL;
        }
    }

    for (int tile_h = 0; tile_h < out_H; tile_h += max_tile_out_H)
    {
        int current_tile_out_H = max_tile_out_H;

        if (tile_h + current_tile_out_H > out_H)
        {
            current_tile_out_H = out_H - tile_h;
        }
        int current_tile_input_H = (current_tile_out_H - 1) * Stride + kernel_H;
        if (Stride == 2)
        {
            current_tile_input_H = PaddingRoundUp(current_tile_input_H, 2);
        }
        int padded_row_start = tile_h * Stride;

        PaddingTile(input_block_p, padded_tile, in_C, in_H, in_W,
                    padded_row_start, current_tile_input_H, padding,
                    input_W_pitch);

        if (saved_halo_row != NULL && tile_h > 0)
        {
            Conv2dPatchPaddedTileTopRow(padded_tile, saved_halo_row, in_C, in_W,
                                        current_tile_input_H, padding, input_W_pitch);
        }
        if (saved_halo_row != NULL && tile_h + current_tile_out_H < out_H)
        {
            Conv2dSaveInputRow(input_block_p, saved_halo_row, in_C, in_H, in_W,
                               tile_h + current_tile_out_H - 1);
        }
        Conv2dRunNpuTile(padded_tile, kernel_block_p, bias, npu_output,
                         out_C, in_C, out_H, out_W_pitch, current_tile_input_H, input_W_pitch,
                         current_tile_out_H, tile_h, Stride, Cutbit, kernel_out_C_pitch);
        kuiloong_ace_sau_wait_idle();
    }

    if (saved_halo_row != NULL)
    {
        free(saved_halo_row);
    }
    free(padded_tile);
    if (need_output_compact)
    {
        PaddingCompactOutputPitch(npu_output, output_blockD, out_C, out_H, out_W, out_W_pitch, us);
        free(npu_output);
    }
    return output_blockD;
}

int8_t *Conv2d(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
                    int32_t out_C, int32_t in_C, int32_t in_H, int32_t in_W, int32_t kernel_H,
                    int32_t Stride, int32_t padding, int32_t Cutbit)
{
    if (input_block == NULL || kernel_block == NULL)
    {
        ACENN_DEBUG("❌ Conv invalid input: input=%p, kernel=%p", (void*)input_block, (void*)kernel_block);
        return NULL;
    }
    if (!((padding == 0 || padding == 1) && (Stride == 1 || Stride == 2)) || kernel_H != 3)
    {
        ACENN_DEBUG("❌ Conv parameter error: kernel=%d, padding=%d, Stride=%d", kernel_H, padding, Stride);
        return NULL;
    }

    const int us = 16;
    int out_H = 0;
    int out_W = 0;
    if (!Conv2dOutputShape(in_H, in_W, kernel_H, Stride, padding, &out_H, &out_W))
    {
        ACENN_DEBUG("❌ Conv output shape error: in=(%d,%d), kernel=%d, padding=%d, Stride=%d",
                    in_H, in_W, kernel_H, padding, Stride);
        return NULL;
    }
    int oc_blocks = (out_C + us - 1) / us;
    int output_bytes = oc_blocks * us * out_H * out_W * sizeof(int8_t);

    int8_t *output_blockD = (int8_t *)malloc(output_bytes);
    if (output_blockD == NULL)
    {
        ACENN_DEBUG_LITE("❌ Conv MALLOC FAILED! Not enough memory for %d bytes", output_bytes);
        return NULL;
    }
    // Stride-2 edge lanes may use partial write masks, so recycled heap data
    // must be cleared before the first accumulation pass.
    Gemm_i8_zero_i8(output_blockD, output_bytes);

    int8_t *result = Conv2dTo(input_block, kernel_block, bias, output_blockD,
                              out_C, in_C, in_H, in_W, kernel_H, Stride, padding, Cutbit);
    if (result == NULL)
    {
        free(output_blockD);
    }
    return result;
}
int8_t *Conv2dPackedB(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
                       int32_t out_C, int32_t in_C, int32_t in_H, int32_t in_W, int32_t kernel_H,
                       int32_t Stride, int32_t padding, int32_t Cutbit)
{
    if (input_block == NULL || kernel_block == NULL)
    {
        ACENN_DEBUG("❌ Conv packed invalid input: input=%p, kernel=%p", (void*)input_block, (void*)kernel_block);
        return NULL;
    }

    const int us = 16;
    int out_H = 0;
    int out_W = 0;
    if (!Conv2dOutputShape(in_H, in_W, kernel_H, Stride, padding, &out_H, &out_W))
    {
        ACENN_DEBUG("❌ Conv packed output shape error: in=(%d,%d), kernel=%d, padding=%d, Stride=%d",
                    in_H, in_W, kernel_H, padding, Stride);
        return NULL;
    }

    const int out_C_pitch = PaddingRoundUp(out_C, us);
    const int output_bytes = out_C_pitch * out_H * out_W * sizeof(int8_t);
    int8_t *output_blockD = (int8_t *)malloc(output_bytes);
    if (output_blockD == NULL)
    {
        ACENN_DEBUG_LITE("❌ Conv packed MALLOC FAILED! Not enough memory for %d bytes", output_bytes);
        return NULL;
    }

    int8_t *result = Conv2dTo(input_block, kernel_block, bias, output_blockD,
                              out_C, in_C, in_H, in_W, kernel_H, Stride, padding, Cutbit,
                              out_C_pitch);
    if (result == NULL)
    {
        free(output_blockD);
    }
    return result;
}



int8_t *Conv2d_im2col(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
	                       int32_t out_C, int32_t kernel_C,
	                       int32_t in_H, int32_t in_W,
	                       int32_t kernel_H, int32_t kernel_W,
	                       int32_t stride, int32_t pad_H, int32_t pad_W,
	                       int32_t cutbit)
{
	const int16_t gemm_cutbit = (int16_t)(cutbit & 0x1f);
	ACENN_DEBUG("Conv2d_im2col: out_C=%d kC=%d in=(%d,%d) kH=%d kW=%d stride=%d pad=(%d,%d)",
	            out_C, kernel_C, in_H, in_W, kernel_H, kernel_W, stride, pad_H, pad_W);


	int out_H = (in_H + 2 * pad_H - kernel_H) / stride + 1;
	int out_W = (in_W + 2 * pad_W - kernel_W) / stride + 1;
	if (out_H <= 0 || out_W <= 0) {
		ACENN_DEBUG("❌ im2col: invalid output shape OH=%d OW=%d", out_H, out_W);
		return NULL;
	}
	const int us = 16;
	int K = kernel_C * kernel_H * kernel_W;
	int N = out_H * out_W;
	int K_pad = ((K + us - 1) / us) * us;
	int N_pad = ((N + us - 1) / us) * us;
	int out_C_pad = ((out_C + us - 1) / us) * us;

	ACENN_DEBUG("im2col: OH=%d OW=%d K=%d K_pad=%d N=%d N_pad=%d out_C_pad=%d",
	            out_H, out_W, K, K_pad, N, N_pad, out_C_pad);


	int in_H_p = in_H + 2 * pad_H;
	int in_W_p = in_W + 2 * pad_W;
	int pad_total = kernel_C * in_H_p * in_W_p;
	int8_t *padded_input = (int8_t *)malloc(pad_total * sizeof(int8_t));
	if (padded_input == NULL) {
		ACENN_DEBUG_LITE("❌ im2col: padded_input malloc failed, need %d bytes", pad_total);
		return NULL;
	}

	for (int i = 0; i < pad_total; i++) {
		padded_input[i] = 0;
	}
	int src_ch_stride = in_H * in_W;
	int dst_ch_stride = in_H_p * in_W_p;
	for (int ic = 0; ic < kernel_C; ic++) {
		for (int ih = 0; ih < in_H; ih++) {
			for (int iw = 0; iw < in_W; iw++) {
				int dst_idx = ic * dst_ch_stride + (ih + pad_H) * in_W_p + (iw + pad_W);
				padded_input[dst_idx] = input_block[ic * src_ch_stride + ih * in_W + iw];
			}
		}
	}

	// im2col: 构建 [N_pad, K_pad]，用 spatial 作为 GEMM 的 M 维。
	int8_t *im2col_A = (int8_t *)malloc(N_pad * K_pad * sizeof(int8_t));
	if (im2col_A == NULL) {
		ACENN_DEBUG_LITE("❌ im2col: im2col_A malloc failed, need %d bytes", N_pad * K_pad);
		free(padded_input);
		return NULL;
	}
	for (int oh = 0; oh < out_H; oh++) {
		for (int ow = 0; ow < out_W; ow++) {
			int n = oh * out_W + ow;  
			int8_t *row = im2col_A + n * K_pad;
			for (int ic = 0; ic < kernel_C; ic++) {
				for (int kh = 0; kh < kernel_H; kh++) {
					for (int kw = 0; kw < kernel_W; kw++) {
						int ih = oh * stride + kh;
						int iw = ow * stride + kw;
						int k = (ic * kernel_H + kh) * kernel_W + kw;  
						row[k] = padded_input[ic * dst_ch_stride + ih * in_W_p + iw];
					}
				}
			}
			for (int k = K; k < K_pad; k++) {
				row[k] = 0;
			}
		}
	}
	for (int n = N; n < N_pad; n++) {
		int8_t *row = im2col_A + n * K_pad;
		for (int k = 0; k < K_pad; k++) {
			row[k] = 0;
		}
	}
	free(padded_input);

	int8_t *output = (int8_t *)malloc(out_C_pad * N_pad * sizeof(int8_t));
	if (output == NULL) {
		ACENN_DEBUG_LITE("❌ im2col: output malloc failed, need %d bytes", out_C_pad * N_pad);
		free(im2col_A);
		return NULL;
	}
	for (int oc = 0; oc < out_C_pad; oc++) {
		int8_t *row = output + oc * N_pad;
		int start_n = (oc < out_C) ? N : 0;
		for (int n = start_n; n < N_pad; n++) {
			row[n] = 0;
		}
	}

	for (int oc_base = 0; oc_base < out_C_pad; oc_base += us) {
		int block_C = out_C - oc_base;
		if (block_C > us) {
			block_C = us;
		}
		if (block_C < 0) {
			block_C = 0;
		}

		int8_t *kernel_T = (int8_t *)malloc(K_pad * us * sizeof(int8_t));
		int16_t *bias_tile = (int16_t *)malloc((N_pad / us) * us * sizeof(int16_t));
		if (kernel_T == NULL || bias_tile == NULL) {
			ACENN_DEBUG_LITE("❌ im2col: block buffer malloc failed kernel_T=%p bias_tile=%p",
			            (void*)kernel_T, (void*)bias_tile);
			if (kernel_T) {
				free(kernel_T);
			}
			if (bias_tile) {
				free(bias_tile);
			}
			free(im2col_A);
			free(output);
			return NULL;
		}

		for (int i = 0; i < K_pad * us; i++) {
			kernel_T[i] = 0;
		}
		for (int k = 0; k < K; k++) {
			for (int oc = 0; oc < block_C; oc++) {
				kernel_T[k * us + oc] = kernel_block[(oc_base + oc) * K + k];
			}
		}

		for (int nb = 0; nb < N_pad / us; nb++) {
			for (int oc = 0; oc < us; oc++) {
				bias_tile[nb * us + oc] = (bias && oc < block_C) ? bias[oc_base + oc] : 0;
			}
		}

		int8_t *gemm_out = Gemm_i8_keep_a(im2col_A, kernel_T, bias_tile,
		                                  N, K, us, gemm_cutbit);
		kuiloong_ace_sau_wait_idle();
		free(kernel_T);
		free(bias_tile);
		if (gemm_out == NULL) {
			ACENN_DEBUG("❌ im2col: Gemm_i8 failed");
			free(im2col_A);
			free(output);
			return NULL;
		}

		for (int oc = 0; oc < block_C; oc++) {
			for (int n = 0; n < N; n++) {
				output[(oc_base + oc) * N_pad + n] = gemm_out[n * us + oc];
			}
		}
		free(gemm_out);
	}

	free(im2col_A);

	ACENN_DEBUG("Conv2d_im2col done: output [%d, %d]", out_C, N);
	return output;
}
// int8_t *Conv2d_im2col(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
//                        int32_t out_C, int32_t kernel_C,
//                        int32_t in_H, int32_t in_W,
//                        int32_t kernel_H, int32_t kernel_W,
//                        int32_t stride, int32_t pad_H, int32_t pad_W,
//                        int32_t cutbit)
// {
// 	ACENN_DEBUG("Conv2d_im2col: out_C=%d kC=%d in=(%d,%d) kH=%d kW=%d stride=%d pad=(%d,%d)",
// 	            out_C, kernel_C, in_H, in_W, kernel_H, kernel_W, stride, pad_H, pad_W);


// 	int out_H = (in_H + 2 * pad_H - kernel_H) / stride + 1;
// 	int out_W = (in_W + 2 * pad_W - kernel_W) / stride + 1;
// 	int K = kernel_C * kernel_H * kernel_W;  
// 	int M = out_C;                            
// 	int N = out_H * out_W;                    

// 	ACENN_DEBUG("im2col: OH=%d OW=%d K=%d M=%d N=%d", out_H, out_W, K, M, N);


// 	int in_H_p = in_H + 2 * pad_H;
// 	int in_W_p = in_W + 2 * pad_W;
// 	int pad_total = kernel_C * in_H_p * in_W_p;
// 	int8_t *padded_input = (int8_t *)malloc(pad_total * sizeof(int8_t));
// 	if (padded_input == NULL) {
// 		ACENN_DEBUG_LITE("❌ im2col: padded_input malloc failed, need %d bytes", pad_total);
// 		return NULL;
// 	}

// 	for (int i = 0; i < pad_total; i++) {
// 		padded_input[i] = 0;
// 	}
// 	int src_ch_stride = in_H * in_W;
// 	int dst_ch_stride = in_H_p * in_W_p;
// 	for (int ic = 0; ic < kernel_C; ic++) {
// 		for (int ih = 0; ih < in_H; ih++) {
// 			for (int iw = 0; iw < in_W; iw++) {
// 				int dst_idx = ic * dst_ch_stride + (ih + pad_H) * in_W_p + (iw + pad_W);
// 				padded_input[dst_idx] = input_block[ic * src_ch_stride + ih * in_W + iw];
// 			}
// 		}
// 	}

// 	//im2col: 构建 [K, N] 矩阵  B[k * N + n]
// 	int8_t *im2col_B = (int8_t *)malloc(K * N * sizeof(int8_t));
// 	if (im2col_B == NULL) {
// 		ACENN_DEBUG_LITE("❌ im2col: im2col_B malloc failed, need %d bytes", K * N);
// 		free(padded_input);
// 		return NULL;
// 	}
// 	for (int oh = 0; oh < out_H; oh++) {
// 		for (int ow = 0; ow < out_W; ow++) {
// 			int n = oh * out_W + ow;  
// 			for (int ic = 0; ic < kernel_C; ic++) {
// 				for (int kh = 0; kh < kernel_H; kh++) {
// 					for (int kw = 0; kw < kernel_W; kw++) {
// 						int ih = oh * stride + kh;
// 						int iw = ow * stride + kw;
// 						int k = (ic * kernel_H + kh) * kernel_W + kw;  
// 						im2col_B[k * N + n] = padded_input[ic * dst_ch_stride + ih * in_W_p + iw];
// 					}
// 				}
// 			}
// 		}
// 	}
// 	free(padded_input);

	
// 	int kernel_bytes = M * K * sizeof(int8_t);
// 	int8_t *kernel_copy = (int8_t *)malloc(kernel_bytes);
// 	if (kernel_copy == NULL) {
// 		ACENN_DEBUG_LITE("❌ im2col: kernel_copy malloc failed, need %d bytes", kernel_bytes);
// 		free(im2col_B);
// 		return NULL;
// 	}
// 	for (int i = 0; i < M * K; i++) {
// 		kernel_copy[i] = kernel_block[i];
// 	}

	

// 	int8_t *output = Gemm_i8_keep_a(kernel_copy, im2col_B, bias, M, K, N, cutbit);
// 	while (__kuiloong_ace_mgetins4lsb() & 0x80000000) {}
// 	free(kernel_copy);
// 	free(im2col_B);
// 	if (output == NULL) {
// 		ACENN_DEBUG("❌ im2col: Gemm_i8 failed");
// 		return NULL;
// 	}

// 	ACENN_DEBUG("Conv2d_im2col done: output [%d, %d]", M, N);
// 	return output;
// }

#endif
