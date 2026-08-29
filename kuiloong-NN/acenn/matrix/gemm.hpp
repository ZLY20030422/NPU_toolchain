
#ifndef __MATRIX_GEMM_HPP__
#define __MATRIX_GEMM_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


////////////////////////////////////////////////////////////////////////////////
int8_t* Gemm(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias, int M, int K, int N, int16_t cutbit) {
	ACENN_DEBUG("Get in Func Gemm");
	const int us=16;
	
	// for mmoe
	if(N<8){
		N = 8;
	}

	int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
	uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
	uint32_t a_addr,b_addr,d_addr;
	uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
	a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
	uint32_t id=0,bias_address=0;
	uint32_t stride_mode=0,transpose_mode=1;
	uint32_t shift_mode=0;
	uint32_t register_mode=0, conv_kernel=0, work_mode=1;
	uint32_t flow_loop_times =K/us, flow_mode = 0;
	
	for (int i = 0; i < M/us; i++) {
		for (int j = 0; j < N/us; j++) {
			a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
			b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
			d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
			int32_t bias_address=(int32_t)(uintptr_t)(input_bias + us*j);
			ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2);
			ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
			ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
			ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
			ins6 = a_addr&0xFFFFF;
			ins5 = b_addr&0xFFFFF;
			ins8 = (bias_address&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((flow_loop_times&0x3F)<<24);
			ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
			kuiloong_ace_sau_wait_idle();
			__kuiloong_ace_msetins1(ins1, ins2);
			__kuiloong_ace_msetins2(ins3, ins4);
			__kuiloong_ace_msetins3(ins5, ins6);
			__kuiloong_ace_msetins4(ins7, ins8);
		}
	}
	// if(((uint32_t)input_blockA & 0xffff) > 0x8000){
	// 	free(input_blockA);
	// }
	free(input_blockA);
	return output_blockD;
}

////////////////////////////////////////////////////////////////////////////////
static inline int8_t* Gemm_i8_aligned_impl(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias,
								   int M_i, int K_i, int N_i, int16_t cutbit, bool free_inputA) {
	ACENN_DEBUG("Get in Func Gemm_i8 aligned");
	// const int us=8;
	const int us=16;
	int M, K, N;
	// for mmoe
	M = ((M_i + us - 1) / us) * us;
	K = ((K_i + us - 1) / us) * us;
	N = ((N_i + us - 1) / us) * us;

	// malloc output buffer
	int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
	if (output_blockD == NULL) {
		ACENN_DEBUG_LITE("❌ MALLOC FAILED! Requested: %d bytes (M=%d, N=%d)", M*N, M, N);
		// 尝试获取堆状态信息进行调试
		return NULL;
	}
	ACENN_DEBUG("✓ input weight addra=0x%08x, addrb=0x%08x", (uint32_t)(uintptr_t)input_blockA, (uint32_t)(uintptr_t)input_blockB)
	ACENN_DEBUG("✓ malloc success: addr=0x%08x, size=%d bytes", (uint32_t)(uintptr_t)output_blockD, M*N);

	// init ins parameters
	uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
	uint32_t a_addr,b_addr,d_addr;
	uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
	a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
	uint32_t id=0;
	int32_t bias_address=0;
	uint32_t stride_mode=0,transpose_mode=1;
	uint32_t shift_mode=0, last_ins_flag=1;
	uint32_t register_mode=0, conv_kernel=0, work_mode=1;
	uint32_t flow_loop_times=K/us, flow_mode=0;
	ACENN_DEBUG("flow_loop_times=%d", flow_loop_times);
	ACENN_DEBUG("output_blockD addr=0x%08x", (int32_t)(uintptr_t)output_blockD);
	ACENN_DEBUG("M:%d, K: %d, N:%d", M, K, N);
	if (flow_loop_times == 0){
		ACENN_DEBUG("Warning: flow_loop_times is 0, check K and us values. K=%d, us=%d", K, us);
	} else {
		if (flow_loop_times == 1) {
			a_ch = 1;
			b_ch = 1;
		}
		for (int i = 0; i < M/us; i++) {
			for (int j = 0; j < N/us; j++) {
				a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
				b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
				d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
				bias_address=(int32_t)(uintptr_t)(input_bias + us*j);
				ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
				ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
				ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
				ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
				ins6 = a_addr&0xFFFFF;
				ins5 = b_addr&0xFFFFF;
				ins8 = (bias_address&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((flow_loop_times&0x3F)<<24);
				ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
				kuiloong_ace_sau_wait_idle();
				__kuiloong_ace_msetins1(ins1, ins2);
				__kuiloong_ace_msetins2(ins3, ins4);
				__kuiloong_ace_msetins3(ins5, ins6);
				__kuiloong_ace_msetins4(ins7, ins8);
			}
		}
	}

	if (free_inputA) {
		free(input_blockA);
	}

	return output_blockD;
}

int8_t* Gemm_i8(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias, int M_i, int K_i, int N_i, int16_t cutbit) {
	return Gemm_i8_aligned_impl(input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit, true);
}

int8_t* Gemm_i8_keep_a(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias, int M_i, int K_i, int N_i, int16_t cutbit) {
	return Gemm_i8_aligned_impl(input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit, false);
}


static inline int32_t Gemm_i8_floor_shift(int32_t value, int16_t cutbit) {
	if (cutbit <= 0) {
		return value;
	}
	if (cutbit >= 31) {
		return value < 0 ? -1 : 0;
	}
	return value >> cutbit;
}

static inline int8_t Gemm_i8_saturate(int32_t value) {
	if (value > 127) {
		return 127;
	}
	if (value < -128) {
		return -128;
	}
	return (int8_t)value;
}

static inline void Gemm_i8_zero_i8(int8_t *dst, int len) {
	if (dst == NULL || len <= 0) {
		return;
	}
	if (len >= 256 && (((uintptr_t)dst & 0xF) == 0) && ((len & 0xF) == 0)) {
		static int8_t zero_vec[16] __attribute__((aligned(16))) = {0};
		uint32_t zero_addr = (uint32_t)(uintptr_t)zero_vec;
		kuiloong_ace_veu_wait_idle();
		__kuiloong_ace_vsetcsr(WRITE_BACK(1) | CLEAR_OB(1) | MODE(CFG_I8) | SHIFT(0) | RESET(0), VEUCFG);
		__kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
		__kuiloong_ace_vsetcsr(len << 3, VEUVLEN);
		__kuiloong_ace_vsetcsr((uint32_t)(uintptr_t)dst, VEUWADDR);
		__kuiloong_ace_vsub(zero_addr, zero_addr);
		kuiloong_ace_veu_wait_idle();
		return;
	}
	for (int i=0; i<len; i++) {
		dst[i] = 0;
	}
}

static inline void Gemm_i8_cpu_fill_nk_logical(int8_t *output, int8_t *input_blockA,
											int8_t *input_blockB, int16_t *input_bias,
											int M_i, int K_i, int N_i, int16_t cutbit) {
	for (int m=0; m<M_i; m++) {
		for (int n=0; n<N_i; n++) {
			int32_t acc = input_bias != NULL ? (int32_t)input_bias[n] : 0;
			for (int k=0; k<K_i; k++) {
				int32_t a = (int32_t)input_blockA[m*K_i + k];
				int32_t b = (int32_t)input_blockB[n*K_i + k];
				acc += a * b;
			}
			output[m*N_i + n] = Gemm_i8_saturate(Gemm_i8_floor_shift(acc, cutbit));
		}
	}
}

static inline void Gemm_i8_cpu_fill_kn_padded(int8_t *output, int8_t *input_blockA,
														 int8_t *input_blockB, int16_t *input_bias,
														 int M_i, int K_i, int N_i, int16_t cutbit) {
	const int us=16;
	int N = ((N_i + us - 1) / us) * us;
	for (int m=0; m<M_i; m++) {
		for (int n=0; n<N_i; n++) {
			int32_t acc = input_bias != NULL ? (int32_t)input_bias[n] : 0;
			for (int k=0; k<K_i; k++) {
				int32_t a = (int32_t)input_blockA[m*K_i + k];
				int32_t b = (int32_t)input_blockB[k*N + n];
				acc += a * b;
			}
			output[m*N_i + n] = Gemm_i8_saturate(Gemm_i8_floor_shift(acc, cutbit));
		}
	}
}

enum Gemm_i8_b_layout {
	GEMM_I8_B_NK_LOGICAL = 0,
	GEMM_I8_B_KN_PADDED = 1,
};

static inline bool Gemm_i8_run_tile(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias,
									 int8_t *output_blockD, int K_i, int16_t cutbit, int b_x_tiles = 1,
									 bool wait_before = true) {
	const int us=16;
	if (input_blockA == NULL || input_blockB == NULL || input_bias == NULL || output_blockD == NULL || K_i <= 0 || b_x_tiles <= 0) {
		return false;
	}
	if ((K_i % us) != 0) {
		return false;
	}

	uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
	uint32_t a_addr = (uint32_t)(uintptr_t)input_blockA;
	uint32_t b_addr = (uint32_t)(uintptr_t)input_blockB;
	uint32_t d_addr = (uint32_t)(uintptr_t)output_blockD;
	uint32_t a_ch = 0, a_x = K_i / us, b_ch = us, b_x = (uint32_t)b_x_tiles, d_ch = 1, d_x = 1;
	uint32_t id = 0;
	uint32_t bias_address = (uint32_t)(uintptr_t)input_bias;
	uint32_t stride_mode = 0, transpose_mode = 1;
	uint32_t shift_mode = 0, last_ins_flag = 1;
	uint32_t register_mode = 0, conv_kernel = 0, work_mode = 1;
	uint32_t flow_loop_times = K_i / us, flow_mode = 0;
	if (flow_loop_times == 0) {
		return false;
	}
	if (flow_loop_times == 1) {
		a_ch = 1;
		b_ch = 1;
	}

	ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2) | ((last_ins_flag & 0x1) << 7);
	ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
	ins4 = (b_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
	ins3 = (b_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
	ins6 = a_addr & 0xFFFFF;
	ins5 = b_addr & 0xFFFFF;
	ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_loop_times & 0x3F) << 24);
	ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);

	if (wait_before) {
		kuiloong_ace_sau_wait_idle();
	}
	__kuiloong_ace_msetins1(ins1, ins2);
	__kuiloong_ace_msetins2(ins3, ins4);
	__kuiloong_ace_msetins3(ins5, ins6);
	__kuiloong_ace_msetins4(ins7, ins8);
	return true;
}

static inline int8_t* Gemm_i8_tiled_impl(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias,
											   int M_i, int K_i, int N_i, int16_t cutbit, bool free_inputA,
											   Gemm_i8_b_layout b_layout) {
	const bool input_blockB_kn_padded = (b_layout == GEMM_I8_B_KN_PADDED);
	ACENN_DEBUG("Get in Func Gemm_i8 tiled%s", input_blockB_kn_padded ? " kn_paddedB" : " nk_logicalB");
	if (input_blockA == NULL || input_blockB == NULL || M_i <= 0 || K_i <= 0 || N_i <= 0) {
		if (free_inputA && input_blockA != NULL) {
			free(input_blockA);
		}
		return NULL;
	}

	const int us=16;
	int K = ((K_i + us - 1) / us) * us;
	int N = ((N_i + us - 1) / us) * us;
	int8_t *output = (int8_t*)malloc((uintptr_t)M_i * N_i * sizeof(int8_t));
	int8_t *input_blockA_tile = (int8_t*)malloc((uintptr_t)us * K * sizeof(int8_t));
	int8_t *input_blockB_tile = input_blockB_kn_padded ? NULL : (int8_t*)malloc((uintptr_t)K * us * sizeof(int8_t));
	int16_t *bias_tile = (int16_t*)malloc((uintptr_t)us * sizeof(int16_t));
	int8_t *tile_output = (int8_t*)malloc((uintptr_t)us * us * sizeof(int8_t));
	if (output == NULL || input_blockA_tile == NULL || (!input_blockB_kn_padded && input_blockB_tile == NULL) || bias_tile == NULL || tile_output == NULL) {
		ACENN_DEBUG_LITE("Gemm_i8_unpadded tiled malloc failed: out=%p A=%p B=%p bias=%p tile=%p; falling back to CPU",
					(void*)output, (void*)input_blockA_tile, (void*)input_blockB_tile, (void*)bias_tile, (void*)tile_output);
		if (input_blockA_tile != NULL) {
			free(input_blockA_tile);
		}
		if (input_blockB_tile != NULL) {
			free(input_blockB_tile);
		}
		if (bias_tile != NULL) {
			free(bias_tile);
		}
		if (tile_output != NULL) {
			free(tile_output);
		}
		if (output == NULL) {
			output = (int8_t*)malloc((uintptr_t)M_i * N_i * sizeof(int8_t));
		}
		if (output != NULL) {
			if (input_blockB_kn_padded) {
				Gemm_i8_cpu_fill_kn_padded(output, input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit);
			} else {
				Gemm_i8_cpu_fill_nk_logical(output, input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit);
			}
		}
		if (free_inputA) {
			free(input_blockA);
		}
		return output;
	}

	for (int mb=0; mb<M_i; mb+=us) {
		int valid_m = M_i - mb;
		if (valid_m > us) {
			valid_m = us;
		}

		for (int mr=0; mr<valid_m; mr++) {
			int m = mb + mr;
			int8_t *dst = input_blockA_tile + mr*K;
			int8_t *src = input_blockA + m*K_i;
			for (int k=0; k<K_i; k++) {
				dst[k] = src[k];
			}
			for (int k=K_i; k<K; k++) {
				dst[k] = 0;
			}
		}
		for (int mr=valid_m; mr<us; mr++) {
			Gemm_i8_zero_i8(input_blockA_tile + mr*K, K);
		}

		for (int nb=0; nb<N_i; nb+=us) {
			int valid_n = N_i - nb;
			if (valid_n > us) {
				valid_n = us;
			}

			int8_t *input_blockB_tile_cur = input_blockB_tile;
			int b_x_tiles = 1;
			if (input_blockB_kn_padded) {
				input_blockB_tile_cur = input_blockB + nb;
				b_x_tiles = N / us;
			} else if (valid_n == us && K == K_i) {
				for (int k=0; k<K_i; k++) {
					int8_t *dst = input_blockB_tile_cur + k*us;
					int8_t *src = input_blockB + nb*K_i + k;
					for (int nr=0; nr<us; nr++) {
						dst[nr] = src[nr*K_i];
					}
				}
			} else {
				Gemm_i8_zero_i8(input_blockB_tile_cur, K*us);
				for (int k=0; k<K_i; k++) {
					int8_t *dst = input_blockB_tile_cur + k*us;
					int8_t *src = input_blockB + nb*K_i + k;
					for (int nr=0; nr<valid_n; nr++) {
						dst[nr] = src[nr*K_i];
					}
				}
			}

			if (input_bias != NULL && valid_n == us) {
				for (int nr=0; nr<us; nr++) {
					bias_tile[nr] = input_bias[nb + nr];
				}
			} else {
				for (int nr=0; nr<us; nr++) {
					bias_tile[nr] = 0;
				}
				if (input_bias != NULL) {
					for (int nr=0; nr<valid_n; nr++) {
						bias_tile[nr] = input_bias[nb + nr];
					}
				}
			}

			if (!Gemm_i8_run_tile(input_blockA_tile, input_blockB_tile_cur, bias_tile, tile_output, K, cutbit, b_x_tiles)) {
				ACENN_DEBUG("Gemm_i8_unpadded tile SAU failed; falling back to CPU");
				if (input_blockB_kn_padded) {
					Gemm_i8_cpu_fill_kn_padded(output, input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit);
				} else {
					Gemm_i8_cpu_fill_nk_logical(output, input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit);
				}
				free(input_blockA_tile);
				free(input_blockB_tile);
				free(bias_tile);
				free(tile_output);
				if (free_inputA) {
					free(input_blockA);
				}
				return output;
			}

			kuiloong_ace_sau_wait_idle();

			for (int mr=0; mr<valid_m; mr++) {
				int8_t *src = tile_output + mr*us;
				int8_t *dst = output + (mb + mr)*N_i + nb;
				for (int nr=0; nr<valid_n; nr++) {
					dst[nr] = src[nr];
				}
			}
		}
	}

	free(input_blockA_tile);
	free(input_blockB_tile);
	free(bias_tile);
	free(tile_output);
	if (free_inputA) {
		free(input_blockA);
	}
	return output;
}

int8_t* Gemm_i8_unpadded(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias, int M_i, int K_i, int N_i, int16_t cutbit) {
	return Gemm_i8_tiled_impl(input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit, true, GEMM_I8_B_NK_LOGICAL);
}

int8_t* Gemm_i8_unpadded_keep_a(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias, int M_i, int K_i, int N_i, int16_t cutbit) {
	return Gemm_i8_tiled_impl(input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit, false, GEMM_I8_B_NK_LOGICAL);
}

// Historical ABI name: input_blockB is generated as row-major [Kpad, Npad].
int8_t* Gemm_i8_unpadded_packedB(int8_t *input_blockA, int8_t *input_blockB, int16_t *input_bias, int M_i, int K_i, int N_i, int16_t cutbit) {
	return Gemm_i8_tiled_impl(input_blockA, input_blockB, input_bias, M_i, K_i, N_i, cutbit, true, GEMM_I8_B_KN_PADDED);
}




#endif
