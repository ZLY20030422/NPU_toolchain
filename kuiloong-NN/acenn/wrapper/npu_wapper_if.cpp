#ifndef __NPU_WRAPPER_HPP__
#define __NPU_WRAPPER_HPP__

#include "common/common.hpp"

#include "matrix/gemm.hpp"
#include "matrix/fc.hpp"
#include "matrix/matmul.hpp"
#include "matrix/conv2d.hpp"
#include "matrix/convpw.hpp"
#include "matrix/convdw.hpp"
#include "matrix/maxpool.hpp"
#include "matrix/gru.hpp"
#include "matrix/conv1d.hpp"
#include "vector/concat.hpp"
#include "vector/gather.hpp"
#include "vector/slice.hpp"
#include "vector/relu.hpp"
#include "vector/vecadd.hpp"
#include "vector/vecmul.hpp"
#include "vector/vecreducesum.hpp"
#include "vector/softmax.hpp"
#include "vector/vecclip.hpp"
#include "vector/sigmoid.hpp"
#include "vector/softplus.hpp"
#include "matrix/layernorm_clz.hpp"
#include "matrix/softmax_v.hpp"
#include <cstdarg>
#include <cstdint>

namespace {

inline int norm_dim(int x) {
	return x > 0 ? x : 1;
}

inline int8_t clamp_i8(int32_t v) {
	if (v > 127) {
		return 127;
	}
	if (v < -128) {
		return -128;
	}
	return static_cast<int8_t>(v);
}

inline int16_t clamp_i16(int32_t v) {
	if (v > 32767) {
		return 32767;
	}
	if (v < -32768) {
		return -32768;
	}
	return static_cast<int16_t>(v);
}

inline int32_t safe_divisor(int32_t v) {
	return v == 0 ? 1 : v;
}

inline int32_t int_sqrt_nonneg(int32_t x) {
	if (x <= 0) {
		return 0;
	}
	int32_t r = x;
	int32_t prev = 0;
	while (r != prev) {
		prev = r;
		r = (r + x / r) / 2;
	}
	return r;
}

inline int32_t int_pow_i32(int32_t base, int32_t exp) {
	if (exp < 0) {
		return 0;
	}
	int64_t acc = 1;
	int64_t b = base;
	while (exp > 0) {
		if (exp & 1) {
			acc *= b;
		}
		exp >>= 1;
		if (exp > 0) {
			b *= b;
		}
		if (acc > 32767) {
			acc = 32767;
			break;
		}
		if (acc < -32768) {
			acc = -32768;
			break;
		}
	}
	return static_cast<int32_t>(acc);
}

inline bool looks_like_pointer_arg(uintptr_t value) {
	return value > 4096U;
}

inline int compact_count_4d(int a, int b, int c, int d) {
	return norm_dim(a) * norm_dim(b) * norm_dim(c) * norm_dim(d);
}

inline int compact_count_3d(int a, int b, int c) {
	return norm_dim(a) * norm_dim(b) * norm_dim(c);
}

inline int compact_count_2d(int a, int b) {
	return norm_dim(a) * norm_dim(b);
}

inline int8_t* dispatch_dwconv2d(int8_t* input, int32_t in_C, int32_t in_H, int32_t in_W,
								 int8_t* kernel, int32_t kernel_H, int32_t kernel_W,
								 int16_t* bias, int32_t stride, int32_t padding, int16_t cutbit,
								 bool free_input = true) {
	if (kernel_H == 3 && kernel_W == 3 &&
		DwconvUseCpuFallback(in_C, in_H, in_W, stride, padding)) {
		ACENN_DEBUG("Depthwise Conv 3x3, using CPU fallback");
		return Dwconv3x3CpuFallback(input, in_C, in_H, in_W, kernel, bias, stride, padding, cutbit, free_input);
	}

	ACENN_DEBUG("Depthwise Conv %dx%d, using NPU Dwconv", kernel_H, kernel_W);
	return Dwconv(input, in_C, in_H, in_W, kernel, bias, stride, padding, cutbit, free_input);
}


} // namespace


extern "C" {
	// 为LLVM IR提供的C接口
	int8_t* Kui_Gemm(int8_t* MA, int8_t* MB, int16_t* MC, int16_t* Div, int M, int K, int N, int clip) {
		(void)clip;
		if (MA == nullptr || MB == nullptr || MC == nullptr || Div == nullptr) {
			return nullptr;
		}
		int16_t cutbit = (int16_t)(*Div);
		ACENN_DEBUG("Get in Gemm");
		ACENN_DEBUG("Compute size-- M:%d, K:%d, N:%d", M, K, N);
		ACENN_DEBUG("Output size-- M:%d, N:%d", M, N);
		return Gemm_i8_unpadded(MA, MB, MC, M, K, N, cutbit);
	}

	int8_t* Kui_Gemm_Aligned(int8_t* MA, int8_t* MB, int16_t* MC, int16_t* Div, int M, int K, int N, int clip) {
		(void)clip;
		if (MA == nullptr || MB == nullptr || MC == nullptr || Div == nullptr) {
			return nullptr;
		}
		int16_t cutbit = (int16_t)(*Div);
		ACENN_DEBUG("Get in Gemm_Aligned");
		ACENN_DEBUG("Compute size-- M:%d, K:%d, N:%d", M, K, N);
		ACENN_DEBUG("Output size-- M:%d, N:%d", M, N);
		return Gemm_i8(MA, MB, MC, M, K, N, cutbit);
	}

	int8_t* Kui_Gemm_PackedB(int8_t* MA, int8_t* MB, int16_t* MC, int16_t* Div, int M, int K, int N, int clip) {
		(void)clip;
		if (MA == nullptr || MB == nullptr || MC == nullptr || Div == nullptr) {
			return nullptr;
		}
		int16_t cutbit = (int16_t)(*Div);
		ACENN_DEBUG("Get in Gemm_PackedB");
		ACENN_DEBUG("Compute size-- M:%d, K:%d, N:%d", M, K, N);
		ACENN_DEBUG("Output size-- M:%d, N:%d", M, N);
		return Gemm_i8_unpadded_packedB(MA, MB, MC, M, K, N, cutbit);
	}

	int8_t* Kui_Gemm_NoBias(int8_t* MA, int8_t* MB, int16_t* Div, int M, int K, int N, int clip) {
		(void)clip;
		if (MA == nullptr || MB == nullptr || Div == nullptr) {
			return MA;
		}

		const int us = 16;
		int padded_n = ((N + us - 1) / us) * us;
		int16_t* zero_bias = (int16_t*)malloc((size_t)padded_n * sizeof(int16_t));
		if (zero_bias == nullptr) {
			return nullptr;
		}
		for (int i = 0; i < padded_n; ++i) {
			zero_bias[i] = 0;
		}

		int16_t cutbit = (int16_t)(*Div);
		ACENN_DEBUG("Get in Gemm_NoBias");
		ACENN_DEBUG("Compute size-- M:%d, K:%d, N:%d", M, K, N);

		int8_t* result = Gemm_i8_unpadded_keep_a(MA, MB, zero_bias, M, K, N, cutbit);
		free(zero_bias);
		return result;
	}

	int8_t* Kui_Conv( int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W, 
					  int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
					  int16_t* bias, int32_t bias_len,
					  int32_t stride, int32_t pad_H, int32_t pad_W,
					  int16_t* scale, int32_t scale_n) {
		int16_t cutbit = (int16_t)(*scale);
		ACENN_DEBUG("Get in Kui_Conv");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d)", batch, in_C, in_H, in_W);
		ACENN_DEBUG("Kernel:(O,I,K,K)=(%d,%d,%d,%d)", out_C, kernel_C, kernel_H, kernel_W);
		ACENN_DEBUG("Bias:(O)=(%d)", bias_len);
		ACENN_DEBUG("Comp:(stride,pad_H,pad_W,scale)=(%d,%d,%d,%d)", stride, pad_H, pad_W, cutbit);
		ACENN_DEBUG("Addr:(input,kernel,bias)=(%p,%p,%p)", (void*)input, (void*)kernel, (void*)bias);

		if (kernel_H == 1 && kernel_W == 1){
			// 【汇报重点：wrapper 负责“按形状选实现”】
			// 只有 H=1 且无 padding 才能安全复用 1D 专用快路径；否则必须把
			// pad_H/pad_W 原样交给 Pwconv2d，避免展平后静默丢失二维边界语义。
			if (in_H == 1 && pad_H == 0 && pad_W == 0) {
				if (in_C >= 16 && out_C >= 16) {
					ACENN_DEBUG("Conv kernel is 1x1 on 1D input, using PointwiseConv1d_gemm");
					int8_t *result = PointwiseConv1d_gemm(input, kernel, bias, out_C, in_C, in_W, cutbit);
					if (result != nullptr) {
						return result;
					}
					ACENN_DEBUG("PointwiseConv1d_gemm failed, fallback to Conv1d");
				}
				ACENN_DEBUG("Conv kernel is 1x1 on 1D input, using Conv1d");
				int8_t *result = Conv1d(input, kernel, bias, out_C, in_C, in_W, 1, 1, 0, cutbit);
				return result;
			}
			ACENN_DEBUG("Conv kernel is 1x1, using PWfunc");
			// 对于1x1卷积，可以转换为Gemm操作
			int8_t *result = Pwconv2d(input, kernel, out_C, in_C, in_H, in_W,
			                             bias, stride, pad_H, pad_W, cutbit);
			return result;
		}
		else if (kernel_H == 1 && kernel_W > 1){
			ACENN_DEBUG("Conv kernel is 1x%d, using Conv1dfunc", kernel_W);
			// 对于1D卷积，kernel_H=1，只在W方向滑动
			int32_t in_L = in_H * in_W; // 将H*W展平为序列长度
			int8_t *result = Conv1d_gemm_tiled(input, kernel, bias, out_C, in_C, in_L, kernel_W, stride, pad_H, cutbit);
			return result != nullptr ? result : Conv1d(input, kernel, bias, out_C, in_C, in_L, kernel_W, stride, pad_H, cutbit);
		}
		else if (kernel_H == kernel_W){
			if (kernel_C == 1 && out_C == in_C) {
				// Depthwise 判据：每个输入通道只有一组独立权重，且输出通道数不变；
				// 满足该判据才分派到 DW，普通卷积不能误走此路径。
				ACENN_DEBUG("Depthwise Conv %dx%d", kernel_H, kernel_W);
				int8_t *result = dispatch_dwconv2d(input, in_C, in_H, in_W, kernel, kernel_H, kernel_W, bias, stride, pad_H, cutbit);
				return result;
			}
			ACENN_DEBUG("Conv kernel is %dx%d, using Conv2dfunc", kernel_H, kernel_W);
			int8_t *result = Conv2d(input, kernel, bias, out_C, kernel_C, in_H, in_W, kernel_H, stride, pad_H, cutbit);
			return result;
		}
		else{
			// 非正方形卷积核（如 10x4），使用 im2col + GEMM 路径
			ACENN_DEBUG("Conv kernel non-square (%dx%d), using im2col+GEMM", kernel_H, kernel_W);
			int8_t *result = Conv2d_im2col(input, kernel, bias, out_C, kernel_C,
			                                in_H, in_W, kernel_H, kernel_W,
			                                stride, pad_H, pad_W, cutbit);
			if (result == nullptr) {
				ACENN_DEBUG("❌ Conv2d_im2col failed for kernel %dx%d", kernel_H, kernel_W);
			}
			return result;
		}
	}

	int8_t* Kui_Conv_NoFree( int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
					  int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
					  int16_t* bias, int32_t bias_len,
					  int32_t stride, int32_t pad_H, int32_t pad_W,
					  int16_t* scale, int32_t scale_n) {
		int16_t cutbit = (int16_t)(*scale);
		ACENN_DEBUG("Get in Kui_Conv_NoFree");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d)", batch, in_C, in_H, in_W);
		ACENN_DEBUG("Kernel:(O,I,K,K)=(%d,%d,%d,%d)", out_C, kernel_C, kernel_H, kernel_W);
		ACENN_DEBUG("Bias:(O)=(%d)", bias_len);
		ACENN_DEBUG("Comp:(stride,pad_H,pad_W,scale)=(%d,%d,%d,%d)", stride, pad_H, pad_W, cutbit);
		ACENN_DEBUG("Addr:(input,kernel,bias)=(%p,%p,%p)", (void*)input, (void*)kernel, (void*)bias);

		if (kernel_H == kernel_W && kernel_C == 1 && out_C == in_C) {
			ACENN_DEBUG("Depthwise Conv %dx%d borrow input", kernel_H, kernel_W);
			return dispatch_dwconv2d(input, in_C, in_H, in_W, kernel, kernel_H, kernel_W, bias, stride, pad_H, cutbit, false);
		}

		ACENN_DEBUG("❌ Kui_Conv_NoFree unsupported non-depthwise path");
		return NULL;
	}

	int8_t* Kui_Conv_NoFree_PackedW( int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
					  int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
					  int16_t* bias, int32_t bias_len,
					  int32_t stride, int32_t pad_H, int32_t pad_W,
					  int16_t* scale, int32_t scale_n) {
		int16_t cutbit = (int16_t)(*scale);
		(void)batch; (void)kernel_H; (void)kernel_W; (void)bias_len; (void)pad_W; (void)scale_n;
		ACENN_DEBUG("Get in Kui_Conv_NoFree_PackedW");
		if (kernel_C == 1 && out_C == in_C) {
			return DwconvPackedKernel(input, in_C, in_H, in_W, kernel, bias, stride, pad_H, cutbit, false);
		}
		ACENN_DEBUG("❌ Kui_Conv_NoFree_PackedW unsupported non-depthwise path");
		return NULL;
	}

	int8_t* Kui_Conv_To(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
						int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
						int16_t* bias, int32_t bias_len,
						int32_t stride, int32_t pad_H, int32_t pad_W,
						int16_t* scale, int32_t scale_n,
						int8_t* output) {
		int16_t cutbit = (int16_t)(*scale);
		ACENN_DEBUG("Get in Kui_Conv_To");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d)", batch, in_C, in_H, in_W);
		ACENN_DEBUG("Kernel:(O,I,K,K)=(%d,%d,%d,%d)", out_C, kernel_C, kernel_H, kernel_W);
		ACENN_DEBUG("Comp:(stride,pad_H,pad_W,scale)=(%d,%d,%d,%d)", stride, pad_H, pad_W, cutbit);
		ACENN_DEBUG("Addr:(input,kernel,bias,output)=(%p,%p,%p,%p)", (void*)input, (void*)kernel, (void*)bias, (void*)output);

		if (kernel_H == kernel_W && !(kernel_C == 1 && out_C == in_C)) {
			ACENN_DEBUG("Conv kernel is %dx%d, using Conv2dTo", kernel_H, kernel_W);
			return Conv2dTo(input, kernel, bias, output, out_C, kernel_C, in_H, in_W, kernel_H, stride, pad_H, cutbit);
		}

		ACENN_DEBUG("❌ Kui_Conv_To unsupported kernel/path");
		return NULL;
	}

    // blocks_3_dw_Conv_output_0 = Kui_Conv_NoBias(blocks_2_act_Relu_output_0, 1, 32, 48, 48, KuiConv_model_Conv_26_blocks_3_dw_weight_quant_1, 32, 1, 3, 3, 1, 0, KuiConv_model_Conv_26_model_Conv_26_scale_1, 1)
	int8_t* Kui_Conv_NoBias(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
							int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
							int32_t stride, int32_t pad_H, int32_t pad_W,
							int16_t* scale, int32_t scale_n) {
		int16_t cutbit = scale[0];
		ACENN_DEBUG("Get in Kui_Conv_NoBias");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d)", batch, in_C, in_H, in_W);
		ACENN_DEBUG("Kernel:(O,I,K,K)=(%d,%d,%d,%d)", out_C, kernel_C, kernel_H, kernel_W);
		ACENN_DEBUG("Comp:(stride,pad_H,pad_W,scale)=(%d,%d,%d,%d)", stride, pad_H, pad_W, cutbit);
		ACENN_DEBUG("Addr:(input,kernel)=(%p,%p)", (void*)input, (void*)kernel);

		if (kernel_H == 1 && kernel_W == 1){
			if (in_H == 1 && pad_H == 0 && pad_W == 0) {
				if (in_C >= 16 && out_C >= 16) {
					ACENN_DEBUG("Conv kernel is 1x1 on 1D input, using PointwiseConv1d_gemm");
					int8_t *result = PointwiseConv1d_gemm(input, kernel, nullptr, out_C, in_C, in_W, cutbit);
					if (result != nullptr) {
						return result;
					}
					ACENN_DEBUG("PointwiseConv1d_gemm failed, fallback to Conv1d");
				}
				ACENN_DEBUG("Conv kernel is 1x1 on 1D input, using Conv1d");
				int8_t *result = Conv1d(input, kernel, nullptr, out_C, in_C, in_W, 1, 1, 0, cutbit);
				return result;
			}
			ACENN_DEBUG("Conv kernel is 1x1, using PWfunc");
			// 对于1x1卷积，可以转换为Gemm操作
			int8_t *result = Pwconv2d(input, kernel, out_C, in_C, in_H, in_W,
			                             nullptr, stride, pad_H, pad_W, cutbit);
			return result;
		}
		else if (kernel_H == 1 && kernel_W > 1){
			int32_t in_L = in_H * in_W; // 将H*W展平为序列长度
			if (kernel_C == 1 && out_C == in_C) {
				// Depthwise 1D 卷积：每个通道独立处理，kernel 布局 [channels][kernel_L]
				ACENN_DEBUG("Conv kernel is 1x%d (depthwise), using DepthwiseConv1d", kernel_W);
				int8_t *result = DepthwiseConv1d(input, kernel, out_C, in_L, kernel_W, stride, pad_H, cutbit);
				return result;
			} else {
				// 普通 1D 卷积
				ACENN_DEBUG("Conv kernel is 1x%d, using tiled SAU GEMM", kernel_W);
				int8_t *result = Conv1d_gemm_tiled(input, kernel, nullptr, out_C, kernel_C, in_L, kernel_W, stride, pad_H, cutbit);
				return result != nullptr ? result : Conv1d(input, kernel, nullptr, out_C, kernel_C, in_L, kernel_W, stride, pad_H, cutbit);
			}
		}
		else if (kernel_H == kernel_W){
			if (kernel_C == 1 && out_C == in_C) {
				// Depthwise 2D 卷积
				ACENN_DEBUG("Depthwise Conv %dx%d (no bias)", kernel_H, kernel_W);
				int8_t *result = dispatch_dwconv2d(input, in_C, in_H, in_W, kernel, kernel_H, kernel_W, nullptr, stride, pad_H, cutbit);
				return result;
			}
			ACENN_DEBUG("Conv kernel is %dx%d, using Conv2dfunc", kernel_H, kernel_W);
			int8_t *result = Conv2d(input, kernel, nullptr, out_C, kernel_C, in_H, in_W, kernel_W, stride, pad_H, cutbit);
			return result;
		}
		else{
			// 非正方形卷积核（如 10x4），使用 im2col + GEMM 路径
			ACENN_DEBUG("Conv kernel non-square (%dx%d), using im2col+GEMM", kernel_H, kernel_W);
			int8_t *result = Conv2d_im2col(input, kernel, nullptr, out_C, kernel_C,
			                                in_H, in_W, kernel_H, kernel_W,
			                                stride, pad_H, pad_W, cutbit);
			if (result == nullptr) {
				ACENN_DEBUG("❌ Conv2d_im2col failed for kernel %dx%d", kernel_H, kernel_W);
			}
			return result;
		}
	}

	int8_t* Kui_Conv_NoBias_NoFree(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
							int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
							int32_t stride, int32_t pad_H, int32_t pad_W,
							int16_t* scale, int32_t scale_n) {
		int16_t cutbit = scale[0];
		ACENN_DEBUG("Get in Kui_Conv_NoBias_NoFree");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d)", batch, in_C, in_H, in_W);
		ACENN_DEBUG("Kernel:(O,I,K,K)=(%d,%d,%d,%d)", out_C, kernel_C, kernel_H, kernel_W);
		ACENN_DEBUG("Comp:(stride,pad_H,pad_W,scale)=(%d,%d,%d,%d)", stride, pad_H, pad_W, cutbit);
		ACENN_DEBUG("Addr:(input,kernel)=(%p,%p)", (void*)input, (void*)kernel);

		if (kernel_H == kernel_W && kernel_C == 1 && out_C == in_C) {
			ACENN_DEBUG("Depthwise Conv %dx%d no bias borrow input", kernel_H, kernel_W);
			return dispatch_dwconv2d(input, in_C, in_H, in_W, kernel, kernel_H, kernel_W, nullptr, stride, pad_H, cutbit, false);
		}

		ACENN_DEBUG("❌ Kui_Conv_NoBias_NoFree unsupported non-depthwise path");
		return NULL;
	}

	int8_t* Kui_Conv_NoBias_NoFree_PackedW(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
								int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
								int32_t stride, int32_t pad_H, int32_t pad_W,
								int16_t* scale, int32_t scale_n) {
		int16_t cutbit = scale[0];
		(void)batch; (void)kernel_H; (void)kernel_W; (void)pad_W; (void)scale_n;
		ACENN_DEBUG("Get in Kui_Conv_NoBias_NoFree_PackedW");
		if (kernel_C == 1 && out_C == in_C) {
			return DwconvPackedKernel(input, in_C, in_H, in_W, kernel, nullptr, stride, pad_H, cutbit, false);
		}
		ACENN_DEBUG("❌ Kui_Conv_NoBias_NoFree_PackedW unsupported non-depthwise path");
		return NULL;
	}

	int8_t* Kui_MaxPool(int8_t* input, int C, int H, int W) {
		ACENN_DEBUG("Get in MaxPool");
		ACENN_DEBUG("Input: C=%d, H=%d, W=%d", C, H, W);

		int8_t *result = NULL;
		if (C == 1 && H > 1 && W >= 2) {
			ACENN_DEBUG("MaxPool dispatch: 1D k2s2 lightweight path");
			result = MaxPooling1d_k2s2(input, H, W);
		} else {
			result = MaxPooling_2x2(input, C, H, W);
		}
		return result;
	}

	int8_t* Kui_AveragePool(int8_t* input, int C, int H, int W) {
		ACENN_DEBUG("Get in AveragePool");
		ACENN_DEBUG("Input: C=%d, H=%d, W=%d", C, H, W);

		int8_t *result = MaxPooling_2x2(input, C, H, W);
		return result;
	}

	// Supports both 2D calls (input,batch,C,H,W) and legacy 1D calls
	// (input,batch,C,W), where the ABI leaves the final W argument undefined.
	int8_t* Kui_GlobalAveragePool(int8_t* input, int batch, int C, int H, int W) {
		ACENN_DEBUG("Get in GlobalAveragePool");
		ACENN_DEBUG("Input: batch=%d, C=%d, H=%d, W=%d", batch, C, H, W);

		if (input == nullptr || batch <= 0 || C <= 0 || H <= 0) {
			return input;
		}

		const int spatial = (W <= 0 || W > 4096) ? H : H * W;
		if (spatial <= 0) {
			return input;
		}

		int8_t *result = (int8_t*)malloc((uintptr_t)C * sizeof(int8_t));
		if (result == nullptr) {
			ACENN_DEBUG_LITE("GlobalAveragePool malloc failed, bytes=%d", C);
			return nullptr;
		}

		for (int c = 0; c < C; ++c) {
			int32_t sum = 0;
			const int8_t *channel = input + c * spatial;
			for (int i = 0; i < spatial; ++i) {
				sum += (int32_t)channel[i];
			}
			result[c] = clamp_i8(sum / spatial);
		}

		free(input);
		return result;
	}

	
	int8_t* Kui_Reshape(int8_t* input, int batch, int C, int H, int W, 
						int16_t* new_shape, int shape_n) {
		ACENN_DEBUG("Get in Reshape");
		ACENN_DEBUG("Input: batch=%d, C=%d, H=%d, W=%d", batch, C, H, W);
		ACENN_DEBUG("New shape elements: %d", shape_n);
		
		// Reshape操作不改变数据内容，只是改变数据的逻辑组织形式
		// 在一维连续内存中，直接返回输入指针即可
		// 数据的重新解释由后续操作根据新的shape参数处理
		return input;
	}

	// Slice_output_0 = Kui_Slice(input, outer, axis_dim, inner, 1, starts, starts_n, ends, ends_n, axes, axes_n, steps, steps_n)
	int8_t* Kui_Slice(int8_t* input, int D0, int D1, int D2, int D3,
					   int8_t* starts, int starts_n, int8_t* ends, int ends_n,
					   int8_t* axes, int axes_n, int8_t* steps, int steps_n) {
		return Slice(input, D0, D1, D2, D3, starts, starts_n, ends, ends_n, axes, axes_n, steps, steps_n);
	}

	int8_t* Kui_Unsqueeze(int8_t* input, int D0, int D1, int D2, int D3, int16_t* axes, int axes_n) {
		ACENN_DEBUG("Get in Kui_Unsqueeze");
		(void)D0;
		(void)D1;
		(void)D2;
		(void)D3;
		(void)axes;
		(void)axes_n;
		return input;
	}

	int8_t* Kui_Squeeze(int8_t* input, int D0, int D1, uintptr_t arg3, uintptr_t arg4, ...) {
		ACENN_DEBUG("Get in Kui_Squeeze");
		int D2 = 1;
		int D3 = 1;
		int D4 = 1;
		void* axes = nullptr;
		int axes_n = 0;

		if (looks_like_pointer_arg(arg3)) {
			axes = (void*)arg3;
			axes_n = (int)arg4;
		} else {
			D2 = (int)arg3;
			D3 = (int)arg4;
			va_list args;
			va_start(args, arg4);
			D4 = va_arg(args, int);
			axes = va_arg(args, void*);
			axes_n = va_arg(args, int);
			va_end(args);
		}

		(void)D0;
		(void)D1;
		(void)D2;
		(void)D3;
		(void)D4;
		(void)axes;
		(void)axes_n;
		return input;
	}

	int8_t* Kui_FC(int8_t* MA, int M1, int K1, int8_t* MB, int K2, int N2, int16_t* Div, int DivN) {
		int16_t cutbit = (int16_t)(*Div);

		// 调用模板函数 - 这里使用int8_t作为示例
		ACENN_DEBUG("Get in FC");
		ACENN_DEBUG("malloc size-- M:%d, K:%d, N:%d", M1, K1, N2);
		int8_t *result = nullptr;
		if(N2 < 16){
			result = Fc_i8_tiny(MA, MB, M1, K1, N2, cutbit);
		}else{
			result = Fc_i8(MA, MB, M1, K1, N2, cutbit);
		}

		return result;
	}

	int8_t* Kui_FC_PackedB(int8_t* MA, int M1, int K1, int8_t* MB, int K2, int N2, int16_t* Div, int DivN) {
		(void)K2;
		(void)DivN;
		int16_t cutbit = (int16_t)(*Div);
		ACENN_DEBUG("Get in FC_PackedB");
		ACENN_DEBUG("malloc size-- M:%d, K:%d, N:%d", M1, K1, N2);
		if (N2 < 16) {
			return Fc_i8_tiny_packedB(MA, MB, M1, K1, N2, cutbit);
		}
		return Fc_i8(MA, MB, M1, K1, N2, cutbit);
	}

	int8_t* Kui_MatMul(int8_t* MA, int M1, int K1, int H1, int W1, int8_t* MB, int M2, int K2, int H2, int W2) {
		ACENN_DEBUG("Get in Kui_MatMul");
		if (MA == nullptr || MB == nullptr) {
			return MA;
		}

		int batch_a = norm_dim(M1) * norm_dim(K1);
		int batch_b = norm_dim(M2) * norm_dim(K2);
		int batch = batch_a < batch_b ? batch_a : batch_b;
		int rows = norm_dim(H1);
		int inner_a = norm_dim(W1);
		int inner_b = norm_dim(H2);
		int cols = norm_dim(W2);
		int inner = inner_a < inner_b ? inner_a : inner_b;

		int out_size = batch * rows * cols;
		int8_t* out = (int8_t*)malloc((size_t)out_size * sizeof(int8_t));
		if (out == nullptr) {
			return MA;
		}

		for (int b = 0; b < batch; ++b) {
			int base_a = b * rows * inner_a;
			int base_b = b * inner_b * cols;
			int base_o = b * rows * cols;
			for (int r = 0; r < rows; ++r) {
				for (int c = 0; c < cols; ++c) {
					int32_t sum = 0;
					for (int k = 0; k < inner; ++k) {
						int a_idx = base_a + r * inner_a + k;
						int b_idx = base_b + k * cols + c;
						sum += (int32_t)MA[a_idx] * (int32_t)MB[b_idx];
					}
					out[base_o + r * cols + c] = clamp_i8(sum >> 7);
				}
			}
		}

		return out;
	}

	int8_t* Kui_Mul(int8_t* MA, int M1, int K1, int N1, int8_t* MB, int M2, int K2, int N2) {

		// 调用模板函数 - 这里使用int8_t作为示例
		ACENN_DEBUG("Get in Kui_VecMul");
		ACENN_DEBUG("malloc size-- M:%d, K:%d, N:%d", M1, K1, N1);
		int8_t *result = VecMul_mmoe(MA, MB, M1, K1, N1);

		return result;
	}

	int8_t* Kui_Mul_NCHW(int8_t* input, int N, int C, int H, int W, int8_t* rhs, int rhs_n) {
		ACENN_DEBUG("Get in Kui_Mul_NCHW");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d), rhs_n=%d", N, C, H, W, rhs_n);
		return VecMul_NCHW(input, N, C, H, W, rhs, rhs_n);
	}

	int8_t* Kui_Sub(int8_t* lhs, int M1, int K1, int N1, int8_t* rhs, int M2, int K2, int N2) {
		ACENN_DEBUG("Get in Kui_Sub");
		if (lhs == nullptr) {
			return lhs;
		}

		int m1 = norm_dim(M1);
		int k1 = norm_dim(K1);
		int n1 = norm_dim(N1);
		int lhs_size = m1 * k1 * n1;
		int rhs_size = norm_dim(M2) * norm_dim(K2) * norm_dim(N2);

		int8_t* out = (int8_t*)malloc((size_t)lhs_size * sizeof(int8_t));
		if (out == nullptr || rhs == nullptr) {
			return lhs;
		}

		if (rhs_size == lhs_size) {
			for (int i = 0; i < lhs_size; ++i) {
				out[i] = clamp_i8((int32_t)lhs[i] - (int32_t)rhs[i]);
			}
			return out;
		}

		if (norm_dim(M2) == m1 && norm_dim(K2) == k1 && norm_dim(N2) == 1) {
			for (int m = 0; m < m1; ++m) {
				for (int k = 0; k < k1; ++k) {
					int8_t bias = rhs[m * k1 + k];
					for (int n = 0; n < n1; ++n) {
						int idx = (m * k1 + k) * n1 + n;
						out[idx] = clamp_i8((int32_t)lhs[idx] - (int32_t)bias);
					}
				}
			}
			return out;
		}

		for (int i = 0; i < lhs_size; ++i) {
			out[i] = clamp_i8((int32_t)lhs[i] - (int32_t)rhs[i % rhs_size]);
		}
		return out;
	}

	int8_t* Kui_Div(int8_t* lhs, int D0, int D1, int D2, ...) {
		ACENN_DEBUG("Get in Kui_Div");
		if (lhs == nullptr) {
			return lhs;
		}

		va_list ap;
		va_start(ap, D2);

		uintptr_t arg4 = va_arg(ap, uintptr_t);
		int8_t* out = nullptr;

		if (arg4 > 4096U) {
			int8_t* rhs = (int8_t*)arg4;
			int R0 = va_arg(ap, int);
			int R1 = va_arg(ap, int);
			int R2 = va_arg(ap, int);

			int m = norm_dim(D0);
			int k = norm_dim(D1);
			int n = norm_dim(D2);
			int lhs_size = m * k * n;
			int rhs_size = norm_dim(R0) * norm_dim(R1) * norm_dim(R2);

			if (rhs == nullptr) {
				va_end(ap);
				return lhs;
			}

			if (rhs_size == lhs_size) {
				for (int i = 0; i < lhs_size; ++i) {
					lhs[i] = clamp_i8((int32_t)lhs[i] / safe_divisor((int32_t)rhs[i]));
				}
				va_end(ap);
				return lhs;
			}

			if (norm_dim(R0) == m && norm_dim(R1) == k && norm_dim(R2) == 1) {
				for (int mi = 0; mi < m; ++mi) {
					for (int ki = 0; ki < k; ++ki) {
						int8_t den = rhs[mi * k + ki];
						for (int ni = 0; ni < n; ++ni) {
							int idx = (mi * k + ki) * n + ni;
							lhs[idx] = clamp_i8((int32_t)lhs[idx] / safe_divisor((int32_t)den));
						}
					}
				}
				va_end(ap);
				return lhs;
			}

			for (int i = 0; i < lhs_size; ++i) {
				lhs[i] = clamp_i8((int32_t)lhs[i] / safe_divisor((int32_t)rhs[i % rhs_size]));
			}
			va_end(ap);
			return lhs;
		}

		int D3 = (int)arg4;
		int16_t* div_scale = (int16_t*)va_arg(ap, uintptr_t);
		int div_n = va_arg(ap, int);
		(void)div_n;

		int d0 = norm_dim(D0);
		int d1 = norm_dim(D1);
		int d2 = norm_dim(D2);
		int d3 = norm_dim(D3);
		int lhs_size = d0 * d1 * d2 * d3;
		int32_t den = div_scale != nullptr ? (int32_t)div_scale[0] : 1;
		den = safe_divisor(den);

		for (int i = 0; i < lhs_size; ++i) {
			lhs[i] = clamp_i8((int32_t)lhs[i] / den);
		}

		va_end(ap);
		return lhs;
	}

	int8_t* Kui_ReduceSum(int8_t* i_matrix, int M, int K, int N, int axes, int axesn) {
		ACENN_DEBUG("Get in Kui_ReduceSum");
		ACENN_DEBUG("malloc size-- M:%d, N:%d", M, N);
		int8_t *result = VecReduceSumM(i_matrix, K, M, N);

		return result;
	}

	int8_t* Kui_ReduceMean(int8_t* input, int M, int K, int N) {
		ACENN_DEBUG("Get in Kui_ReduceMean");
		if (input == nullptr) {
			return input;
		}

		int m = norm_dim(M);
		int k = norm_dim(K);
		int n = norm_dim(N);
		int8_t* out = (int8_t*)malloc((size_t)(m * k) * sizeof(int8_t));
		if (out == nullptr) {
			return input;
		}

		for (int mi = 0; mi < m; ++mi) {
			for (int ki = 0; ki < k; ++ki) {
				int base = (mi * k + ki) * n;
				int32_t sum = 0;
				for (int ni = 0; ni < n; ++ni) {
					sum += (int32_t)input[base + ni];
				}
				out[mi * k + ki] = clamp_i8(sum / n);
			}
		}

		return out;
	}

	int8_t* Kui_Pow(int8_t* input, int M, int K, int N, int8_t* exponent_ptr) {
		ACENN_DEBUG("Get in Kui_Pow");
		if (input == nullptr) {
			return input;
		}

		int m = norm_dim(M);
		int k = norm_dim(K);
		int n = norm_dim(N);
		int size = m * k * n;
		int32_t exp = exponent_ptr != nullptr ? (int32_t)exponent_ptr[0] : 1;

		int8_t* out = (int8_t*)malloc((size_t)size * sizeof(int8_t));
		if (out == nullptr) {
			return input;
		}

		for (int i = 0; i < size; ++i) {
			out[i] = clamp_i8(int_pow_i32((int32_t)input[i], exp));
		}
		return out;
	}

	int8_t* Kui_Sqrt(int8_t* input, int M, int K, int N) {
		ACENN_DEBUG("Get in Kui_Sqrt");
		if (input == nullptr) {
			return input;
		}

		int size = norm_dim(M) * norm_dim(K) * norm_dim(N);
		int8_t* out = (int8_t*)malloc((size_t)size * sizeof(int8_t));
		if (out == nullptr) {
			return input;
		}

		for (int i = 0; i < size; ++i) {
			int32_t v = (int32_t)input[i];
			if (v < 0) {
				v = 0;
			}
			out[i] = clamp_i8(int_sqrt_nonneg(v));
		}
		return out;
	}

	int8_t* Kui_Relu(int8_t* i_matrix, int M, int N, int K, int T) {
		ACENN_DEBUG("Get in Kui_Relu");
		int8_t *result = Relu(i_matrix, M, N * K * T);
		return result;
	}

	int8_t* Kui_Softmax(int8_t* input, int M, int N) {
		ACENN_DEBUG("Get in Kui_Softmax");
		int rows = norm_dim(M);
		int cols = norm_dim(N);
		// 输出由调用者接管；workspace 仅供 max_val[M] 与逐行 exp_buf[N] 复用，
		// 所以调用结束后立即释放，不会随输出一起向上层泄漏。
		int8_t* output = (int8_t*)malloc((size_t)rows * cols * sizeof(int8_t));
		int8_t* workspace = (int8_t*)malloc((size_t)(rows + cols) * sizeof(int8_t));
		if (output == nullptr || workspace == nullptr) {
			if (output != nullptr) {
				free(output);
			}
			if (workspace != nullptr) {
				free(workspace);
			}
			return input;
		}
		SoftmaxRuntimeConfig cfg;
		// wrapper 接收的已经是 int8 logits：不再做输入除法，也不放大差值；
		// lut_id=0 固定选择默认指数查找表，保证结果可重复。
		cfg.diff_scale_shift = 0;
		cfg.lut_id = 0;
		cfg.input_div_shift = 0;
		Softmax8_out_runtime(input, rows, cols, output, workspace, &cfg);
		free(workspace);
		return output;
	}

	int8_t* Kui_Concat(int8_t* input, int m, int n) {

		return input;
	}

	int8_t* Kui_Concat2(int8_t* input1, int n1, int c1, int h1, int w1, int8_t* input2, int n2, int c2, int h2, int w2){

		int8_t *result = concat2(input1, n1, c1, h1, w1, input2, n2, c2, h2, w2);
		return result;
	}

	int8_t* Concat3(int8_t* input1, int8_t* input2, int8_t* input3) {

		int8_t *result = concat3_mmoe(input1, input2, input3);
		return result;
	}

	int8_t* Kui_Add(int8_t* input, int m, int n, int8_t* bias,int n2) {

		int8_t *result = VecAdd(input, bias, m, n);
		return result;
	}

	int8_t* Kui_Add_NCHW(int8_t* input, int N, int C, int H, int W, int8_t* bias, int bias_n) {
		ACENN_DEBUG("Get in Kui_Add_NCHW");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d), bias_n=%d", N, C, H, W, bias_n);
		return VecAdd_NCHW(input, N, C, H, W, bias, bias_n);
	}

	int8_t* Kui_Clip(int8_t* MA, int M, int N, int8_t* clip_min, int clip_min_n, int8_t* clip_max, int clip_max_n) {
		// kui_clip_1_out0 = Kui_Clip(kui_add_1_out0, 8, 64, Add__61_clip_clip_min_1, 1, Add__61_clip_clip_max_1, 1)

		int clip_len = M * N;
		int8_t *result = VecClip_1d(MA, clip_min, clip_max, clip_len);

		return result;
	}

	int8_t* Kui_Clip_NCHW(int8_t* input, int N, int C, int H, int W,
						  int8_t* clip_min, int clip_min_n,
						  int8_t* clip_max, int clip_max_n) {
		ACENN_DEBUG("Get in Kui_Clip_NCHW");
		ACENN_DEBUG("Input:(N,C,H,W)=(%d,%d,%d,%d), min_n=%d, max_n=%d",
					N, C, H, W, clip_min_n, clip_max_n);
		return VecClip_NCHW(input, N, C, H, W, clip_min, clip_min_n, clip_max, clip_max_n);
	}

	// kui_flatten_1_out0 = Kui_Flatten(kui_globalaveragepool_1_out0, 1, 64, 1, 1)
	int8_t* Kui_Flatten(int8_t* input, int batch, int C, int H, int W) {
		// Flatten操作不改变数据内容，只是改变数据的逻辑组织形式
		// 在一维连续内存中，直接返回输入指针即可
		// 数据的重新解释由后续操作根据新的shape参数处理
		return input;
	}

	// layernorm_out = Kui_LayerNorm(kui_add_1_out0, LayerNorm__61_gamma_1, LayerNorm__61_beta_1, 8, 64)
	int8_t* Kui_LayerNorm(int8_t* input, int batch, int C, int H, int W, int8_t* gamma, int gamma_n, int8_t* beta, int beta_n) {
		(void)batch;
		(void)gamma;
		(void)gamma_n;
		(void)beta;
		(void)beta_n;
		int L = norm_dim(C);
		int D_model = norm_dim(H) * norm_dim(W);
		return LayerNormInt8NoAffine(input, L, D_model, 16, 7, 32767u);
	}

	int8_t* Kui_LayerNormalization(int8_t* input, int M, int N, int8_t* gamma, int gamma_n, int8_t* beta, int beta_n) {
		(void)gamma;
		(void)gamma_n;
		(void)beta;
		(void)beta_n;
		return LayerNormInt8NoAffine(input, norm_dim(M), norm_dim(N), 16, 7, 32767u);
	}


    // kui_leakyrelu_1_out0 = Kui_LeakyRelu(kui_gemm_1_out0, 1, 64)
	int8_t* Kui_LeakyRelu(int8_t* input, int batch, int C, int H, int W) {
		// LeakyRelu的实现与Relu类似，只是对于小于0
		// 的输入值乘以一个较小的斜率（例如0.01）而不是直接置零
		// 这里我们先使用Relu来实现一个近似的LeakyRel
		ACENN_DEBUG("Get in Kui_LeakyRelu");
		ACENN_DEBUG("malloc size-- M:%d, N:%d, K:%d, T:%d", batch, C, H, W);
		int8_t *result = LeakyRelu(input, batch, C, H, W);
		return result;
	}

    // Transpose_output_0 = Kui_Transpose(input, d0, d1, d2, d3, d4, rank, p0, p1, p2, p3, p4)
	int8_t* Kui_Transpose(int8_t* input, int D0, int D1, int D2, int D3, int D4,
						 int rank, int P0, int P1, int P2, int P3, int P4) {
		ACENN_DEBUG("Get in Kui_Transpose");
		if (input == nullptr) {
			return input;
		}

		int dims[5] = {norm_dim(D0), norm_dim(D1), norm_dim(D2), norm_dim(D3), norm_dim(D4)};
		int perm[5] = {P0, P1, P2, P3, P4};
		if (rank <= 0 || rank > 5) {
			ACENN_DEBUG("Kui_Transpose unsupported rank=%d", rank);
			return input;
		}

		bool identity = true;
		for (int i = 0; i < rank; ++i) {
			if (perm[i] < 0 || perm[i] >= rank) {
				ACENN_DEBUG("Kui_Transpose invalid perm[%d]=%d rank=%d", i, perm[i], rank);
				return input;
			}
			identity = identity && (perm[i] == i);
		}
		ACENN_DEBUG("Transpose dims=(%d,%d,%d,%d,%d), rank=%d, perm=(%d,%d,%d,%d,%d)",
			dims[0], dims[1], dims[2], dims[3], dims[4], rank, perm[0], perm[1], perm[2], perm[3], perm[4]);

		if (identity) {
			return input;
		}

		if (rank == 3 && perm[0] == 0 && perm[1] == 2 && perm[2] == 1) {
			const int total = dims[0] * dims[1] * dims[2];
			int8_t *out = (int8_t *)malloc((uintptr_t)total);
			if (out == nullptr) {
				ACENN_DEBUG_LITE("Kui_Transpose malloc failed, bytes=%u",
				                 (uint32_t)total);
				return input;
			}
			for (int n = 0; n < dims[0]; n++) {
				for (int c = 0; c < dims[1]; c++) {
					const int8_t *src = input + (n * dims[1] + c) * dims[2];
					for (int l = 0; l < dims[2]; l++) {
						out[(n * dims[2] + l) * dims[1] + c] = src[l];
					}
				}
			}
			return out;
		}

		int out_dims[5];
		int in_strides[5];
		int out_strides[5];
		for (int i = 0; i < 5; ++i) {
			out_dims[i] = 1;
			in_strides[i] = 1;
			out_strides[i] = 1;
		}
		int total = 1;
		for (int i = 0; i < rank; ++i) {
			out_dims[i] = dims[perm[i]];
			total *= out_dims[i];
		}
		for (int i = rank - 2; i >= 0; --i) {
			in_strides[i] = in_strides[i + 1] * dims[i + 1];
			out_strides[i] = out_strides[i + 1] * out_dims[i + 1];
		}

		int8_t* out = (int8_t*)malloc((uintptr_t)total * sizeof(int8_t));
		if (out == nullptr) {
			ACENN_DEBUG_LITE("Kui_Transpose malloc failed, bytes=%u", (uint32_t)total);
			return input;
		}

		for (int linear = 0; linear < total; ++linear) {
			int rem = linear;
			int input_linear = 0;
			for (int out_axis = 0; out_axis < rank; ++out_axis) {
				int coord = rem / out_strides[out_axis];
				rem -= coord * out_strides[out_axis];
				input_linear += coord * in_strides[perm[out_axis]];
			}
			out[linear] = input[input_linear];
		}

		return out;
	}

    // gru_GRU_output_0 = Kui_GRU(gru_Transpose_output_0, model_GRU_29_onnx__GRU_357_1, 2, 192, 128, model_GRU_29_onnx__GRU_358_1, 2, 192, 64, model_GRU_29_onnx__GRU_356_1, 2, 384, model_GRU_29_gruExpand_output_0_1, 2, 1, 64)
	int8_t* Kui_GRU(int8_t* input, int batch, int C, int H, int W, 
					 int8_t* weight_ih, int wih_n, int wih_c, int wih_h, 
					 int8_t* weight_hh, int whh_n, int whh_c, int whh_h,
					 int8_t* bias_ih, int bih_n, int bih_c, int bih_h,
					 int8_t* bias_hh, int bhh_n, int bhh_c, int bhh_h) {
		// GRU的实现较为复杂，涉及多个矩阵乘法和激活函数
		int M = batch; // 行数
		int K = C * H * W; // 输入特征数
		int N = whh_c; // 输出特征数
		int16_t cutbit = 0; // 这里暂时不使用cutbit，可以根据需求调整

		int8_t *result = Gru(input, weight_ih, M, K, N, cutbit);
		return result;
	}

    // Gather_output_0 = Kui_Gather(input, outer, axis_dim, inner, 1, indices, indices_n)
	int8_t* Kui_Gather(int8_t* input, int D0, int D1, uintptr_t arg3, uintptr_t arg4, ...) {
		int outer = norm_dim(D0);
		int axis_dim = norm_dim(D1);
		int inner = 1;
		int8_t* indices = nullptr;
		int indices_n = 0;

		if (looks_like_pointer_arg(arg3)) {
			indices = (int8_t*)arg3;
			indices_n = (int)arg4;
		} else if (looks_like_pointer_arg(arg4)) {
			inner = norm_dim((int)arg3);
			indices = (int8_t*)arg4;
			indices_n = 1;
		} else {
			inner = norm_dim((int)arg3) * norm_dim((int)arg4);
			va_list args;
			va_start(args, arg4);
			indices = va_arg(args, int8_t*);
			indices_n = va_arg(args, int);
			va_end(args);
		}

		return Gather(input, outer, axis_dim, inner, indices, indices_n);
	}

    // kui_sigmoid_1_out0 = Kui_Sigmoid(kui_fc_2_out0, 1, 64)
	int8_t* Kui_Sigmoid(int8_t* input, int batch, int C, int H, int W) {
		// Sigmoid的实现可以使用Softmax的近似方法，或者根据需求实现一个更精确的Sigmoid函数
		int8_t *result = Sigmoid8(input, batch, C);
		return result;
	}

    // kui_softplus_1_out0 = Kui_Softplus(kui_fc_2_out0, 1, 64)
	int8_t* Kui_Softplus(int8_t* input, int batch, int C, int H, int W) {
		int8_t *result = Softplus8(input, batch, C * H * W);
		return result;
	}

    // se3_Expand_output_0 = Kui_Expand(kui_reshape_2_out0, 1, 128, 1, model_Expand_28_v_146_1, 3)
	int8_t* Kui_Expand(int8_t* input, int batch, int C, int H, int8_t* expand_shape, int expand_shape_n) {
		ACENN_DEBUG("Get in Kui_Expand");
		if (input == nullptr) {
			return input;
		}

		const int in_n = norm_dim(batch);
		const int in_c = norm_dim(C);
		const int in_w = norm_dim(H);
		int out_w = in_w;
		if (expand_shape != nullptr && expand_shape_n > 0) {
			out_w = (int)expand_shape[expand_shape_n - 1];
			if (out_w <= 0) {
				out_w = (int)(uint8_t)expand_shape[expand_shape_n - 1];
			}
		}
		out_w = norm_dim(out_w);

		const int total = in_n * in_c * out_w;
		int8_t *out = (int8_t*)malloc((uintptr_t)total * sizeof(int8_t));
		if (out == nullptr) {
			ACENN_DEBUG_LITE("Kui_Expand malloc failed, bytes=%d", total);
			return input;
		}
		if (in_w == 1) {
			const int8_t *src = input;
			int8_t *dst = out;
			for (int nc = 0; nc < in_n * in_c; ++nc) {
				const int8_t value = *src++;
				for (int w = 0; w < out_w; ++w) {
					*dst++ = value;
				}
			}
			return out;
		}

		for (int n = 0; n < in_n; ++n) {
			for (int c = 0; c < in_c; ++c) {
				const int in_base = (n * in_c + c) * in_w;
				const int out_base = (n * in_c + c) * out_w;
				for (int w = 0; w < out_w; ++w) {
					out[out_base + w] = input[in_base + (w % in_w)];
				}
			}
		}
		return out;
	}

	int8_t* Kui_Floor(int8_t* input, int H, int W) {
		// Expand操作根据给定的expand_shape将输入数据扩展到更高
		// 这里我们先使用MaxPooling_2x2来实现一个近似的Expand，实际应用中可以根据需求调整实现方式
		ACENN_DEBUG("Get in Kui_Floor");
		return input;
	}

	int16_t* Kui_Relu_i16(int16_t* input, int M, int N, int K, int T) {
		ACENN_DEBUG("Get in Kui_Relu_i16");
		if (input == nullptr) {
			return input;
		}

		int size = compact_count_4d(M, N, K, T);
		for (int i = 0; i < size; ++i) {
			if (input[i] < 0) {
				input[i] = 0;
			}
		}
		return input;
	}

	int16_t* Kui_LeakyRelu_i16(int16_t* input, int batch, int C, int H, int W) {
		ACENN_DEBUG("Get in Kui_LeakyRelu_i16");
		return Kui_Relu_i16(input, batch, C, H, W);
	}

	int16_t* Kui_Flatten_i16(int16_t* input, int batch, int C, int H, int W) {
		(void)batch;
		(void)C;
		(void)H;
		(void)W;
		ACENN_DEBUG("Get in Kui_Flatten_i16");
		return input;
	}

	int16_t* Kui_GlobalAveragePool_i16(int16_t* input, int batch, int C, int H, int W) {
		ACENN_DEBUG("Get in Kui_GlobalAveragePool_i16");
		if (input == nullptr || batch <= 0 || C <= 0 || H <= 0) {
			return input;
		}

		const int spatial = (W <= 0 || W > 4096) ? H : H * W;
		int16_t* result = (int16_t*)malloc((size_t)C * sizeof(int16_t));
		if (result == nullptr) {
			return input;
		}

		for (int c = 0; c < C; ++c) {
			int32_t sum = 0;
			const int16_t* channel = input + c * spatial;
			for (int i = 0; i < spatial; ++i) {
				sum += (int32_t)channel[i];
			}
			result[c] = clamp_i16(sum / safe_divisor(spatial));
		}
		return result;
	}

	int16_t* Kui_ReduceMean_i16(int16_t* input, int M, int K, int N) {
		ACENN_DEBUG("Get in Kui_ReduceMean_i16");
		if (input == nullptr) {
			return input;
		}

		int m = norm_dim(M);
		int k = norm_dim(K);
		int n = norm_dim(N);
		int16_t* out = (int16_t*)malloc((size_t)(m * k) * sizeof(int16_t));
		if (out == nullptr) {
			return input;
		}

		for (int mi = 0; mi < m; ++mi) {
			for (int ki = 0; ki < k; ++ki) {
				int base = (mi * k + ki) * n;
				int32_t sum = 0;
				for (int ni = 0; ni < n; ++ni) {
					sum += (int32_t)input[base + ni];
				}
				out[mi * k + ki] = clamp_i16(sum / safe_divisor(n));
			}
		}
		return out;
	}

	int16_t* Kui_Sqrt_i16(int16_t* input, int M, int K, int N) {
		ACENN_DEBUG("Get in Kui_Sqrt_i16");
		if (input == nullptr) {
			return input;
		}

		int size = compact_count_3d(M, K, N);
		int16_t* out = (int16_t*)malloc((size_t)size * sizeof(int16_t));
		if (out == nullptr) {
			return input;
		}

		for (int i = 0; i < size; ++i) {
			int32_t v = (int32_t)input[i];
			out[i] = clamp_i16(int_sqrt_nonneg(v < 0 ? 0 : v));
		}
		return out;
	}

	int16_t* Kui_Sigmoid_i16(int16_t* input, int batch, int C, int H, int W) {
		ACENN_DEBUG("Get in Kui_Sigmoid_i16");
		if (input == nullptr) {
			return input;
		}

		int size = compact_count_4d(batch, C, H, W);
		int16_t* out = (int16_t*)malloc((size_t)size * sizeof(int16_t));
		if (out == nullptr) {
			return input;
		}

		for (int i = 0; i < size; ++i) {
			int32_t v = (int32_t)input[i];
			out[i] = clamp_i16((v / 2) + 16384);
		}
		return out;
	}

	int16_t* Kui_Softplus_i16(int16_t* input, int batch, int C, int H, int W) {
		ACENN_DEBUG("Get in Kui_Softplus_i16");
		if (input == nullptr) {
			return input;
		}

		int size = compact_count_4d(batch, C, H, W);
		int16_t* out = (int16_t*)malloc((size_t)size * sizeof(int16_t));
		if (out == nullptr) {
			return input;
		}

		for (int i = 0; i < size; ++i) {
			out[i] = input[i] > 0 ? input[i] : 0;
		}
		return out;
	}

	int16_t* Kui_Softmax_i16(int16_t* input, int M, int N) {
		ACENN_DEBUG("Get in Kui_Softmax_i16");
		if (input == nullptr) {
			return input;
		}

		int rows = norm_dim(M);
		int cols = norm_dim(N);
		int16_t* out = (int16_t*)malloc((size_t)rows * cols * sizeof(int16_t));
		if (out == nullptr) {
			return input;
		}

		for (int r = 0; r < rows; ++r) {
			int base = r * cols;
			int max_index = 0;
			int16_t max_value = input[base];
			for (int c = 1; c < cols; ++c) {
				if (input[base + c] > max_value) {
					max_value = input[base + c];
					max_index = c;
				}
			}
			for (int c = 0; c < cols; ++c) {
				out[base + c] = (c == max_index) ? 32767 : 0;
			}
		}
		return out;
	}

	int16_t* Kui_Floor_i16(int16_t* input, int H, int W) {
		(void)H;
		(void)W;
		ACENN_DEBUG("Get in Kui_Floor_i16");
		return input;
	}

}

#endif
