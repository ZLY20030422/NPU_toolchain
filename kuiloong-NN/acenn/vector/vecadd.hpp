//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       standard_conv2d_scalar.hpp                                  //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Standard convolution                                        //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#ifndef __VECTOR_VADD_HPP__
#define __VECTOR_VADD_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

inline int vecadd_nchw_norm_dim(int x) {
    return x > 0 ? x : 1;
}

inline int8_t vecadd_nchw_clamp_i8(int32_t v) {
    if (v > 127) {
        return 127;
    }
    if (v < -128) {
        return -128;
    }
    return (int8_t)v;
}

inline int vecadd_nchw_total(int n, int c, int h, int w) {
    return vecadd_nchw_norm_dim(n) * vecadd_nchw_norm_dim(c) * vecadd_nchw_norm_dim(h) * vecadd_nchw_norm_dim(w);
}

inline int vecadd_nchw_channel_index(int idx, int c, int h, int w) {
    int plane = vecadd_nchw_norm_dim(h) * vecadd_nchw_norm_dim(w);
    return (idx / plane) % vecadd_nchw_norm_dim(c);
}

inline int8_t vecadd_nchw_broadcast(const int8_t* data, int len, int n, int c, int h, int w, int idx, int8_t fallback) {
    if (data == NULL || len <= 0) {
        return fallback;
    }
    int total = vecadd_nchw_total(n, c, h, w);
    if (len == 1) {
        return data[0];
    }
    if (len == vecadd_nchw_norm_dim(c)) {
        return data[vecadd_nchw_channel_index(idx, c, h, w)];
    }
    if (len == total) {
        return data[idx];
    }
    return data[idx % len];
}

inline uint32_t vecadd_nchw_pack_i8(int8_t value) {
    uint32_t v = (uint32_t)(uint8_t)value;
    return v | (v << 8) | (v << 16) | (v << 24);
}

int8_t* VecAdd_NCHW(int8_t* input, int N, int C, int H, int W, int8_t* bias, int bias_n)
{
    if (input == NULL) {
        return input;
    }

    int total = vecadd_nchw_total(N, C, H, W);
    int channels = vecadd_nchw_norm_dim(C);
    int plane = vecadd_nchw_norm_dim(H) * vecadd_nchw_norm_dim(W);

    if (bias != NULL && bias_n == 1) {
        ACENN_DEBUG("VecAdd_NCHW using VEU scalar inplace");
        uint32_t input_addr = (uint32_t)(uintptr_t)input;
        uint32_t packed_bias = vecadd_nchw_pack_i8(bias[0]);
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(1) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(0) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * total, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(input_addr, VEUWADDR);
        __kuiloong_ace_vadd(packed_bias, input_addr);
        return input;
    }
    if (bias != NULL && bias_n == channels) {
        ACENN_DEBUG("VecAdd_NCHW using VEU channel-broadcast inplace");
        int batch = vecadd_nchw_norm_dim(N);
        for (int ni = 0; ni < batch; ++ni) {
            for (int ci = 0; ci < channels; ++ci) {
                int8_t* channel_input = input + (ni * channels + ci) * plane;
                uint32_t input_addr = (uint32_t)(uintptr_t)channel_input;
                uint32_t packed_bias = vecadd_nchw_pack_i8(bias[ci]);
                kuiloong_ace_veu_wait_idle();
                __kuiloong_ace_vsetcsr(
                                        SCALAR_EN(1) |
                                        WRITE_BACK(1) |
                                        CLEAR_OB(1) |
                                        MODE(CFG_I8) |
                                        SHIFT(0) |
                                        RESET(0), VEUCFG);
                __kuiloong_ace_vsetcsr(8 * plane, VEUVLEN);
                __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
                __kuiloong_ace_vsetcsr(input_addr, VEUWADDR);
                __kuiloong_ace_vadd(packed_bias, input_addr);
            }
        }
        return input;
    }
    if (bias != NULL && bias_n == total) {
        ACENN_DEBUG("VecAdd_NCHW using VEU vector inplace");
        uint32_t input_addr = (uint32_t)(uintptr_t)input;
        uint32_t bias_addr = (uint32_t)(uintptr_t)bias;
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(0) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(0) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * total, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(input_addr, VEUWADDR);
        __kuiloong_ace_vadd(input_addr, bias_addr);
        return input;
    }

    ACENN_DEBUG("VecAdd_NCHW using CPU fallback");
    for (int i = 0; i < total; ++i) {
        int8_t add = vecadd_nchw_broadcast(bias, bias_n, N, C, H, W, i, 0);
        input[i] = vecadd_nchw_clamp_i8((int32_t)input[i] + (int32_t)add);
    }
    return input;
}


int8_t* VecAdd_1d(int8_t *input_block, int8_t *bias, int N)
{
    ACENN_DEBUG("Get in VecAdd");
    ACENN_DEBUG("malloc size-- N:%d", N);
    int8_t *output_vector = (int8_t*)malloc(N * sizeof(int8_t));

    uint32_t raddr1 = (uint32_t)(uintptr_t)input_block;
    uint32_t raddr2 = (uint32_t)(uintptr_t)bias;
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

    kuiloong_ace_veu_wait_idle();
    
    __kuiloong_ace_vsetcsr( 
                            SCALAR_EN(0) | 
                            WRITE_BACK(1) | 
                            CLEAR_OB(1) | 
                            MODE(CFG_I8) | 
                            SHIFT(0) | 
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vadd(raddr1, raddr2);

	if(((uint32_t)input_block & 0xffff) > 0x8000){
		free(input_block);
	}
    return output_vector;
}

int8_t* VecAdd(int8_t *input_block, int8_t *bias, int M, int K)
{
    ACENN_DEBUG("Get in VecAdd");
    ACENN_DEBUG("malloc size-- M:%d, K:%d", M, K);
    int8_t *output_vector = (int8_t*)malloc(M*K * sizeof(int8_t));
    
    uint32_t raddr1 = (uint32_t)(uintptr_t)input_block;
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

	uint32_t raddr2, vlen, repeat_nums, repeat_M;

	if(K < 16){
		// 保护尺寸较小分支
		repeat_nums = 16 / K;
		repeat_M = M / repeat_nums;
		vlen = 16;
		int8_t *bias_block = (int8_t*)malloc(16 * sizeof(int8_t));
		for(int i=0; i<repeat_nums; i++){
			for(int j=0; j<K; j++){
				bias_block[i*K+j] = bias[j];
			}
		}
		raddr2 = (uint32_t)(uintptr_t)bias_block;
	}
	else{
		repeat_nums = 1;
		repeat_M = M;
		vlen = K;
		raddr2 = (uint32_t)(uintptr_t)bias;
	}

	kuiloong_ace_veu_wait_idle();
	__kuiloong_ace_vsetcsr( 
							SCALAR_EN(0) | 
							WRITE_BACK(1) | 
							CLEAR_OB(1) | 
							MODE(CFG_I8) | 
							SHIFT(0) | 
							RESET(0), VEUCFG);
	__kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

	for(int i=0; i<repeat_M; i++){
		raddr1 = (uint32_t)(uintptr_t)(input_block + i*vlen);
		waddr = (uint32_t)(uintptr_t)(output_vector + i*vlen);
		kuiloong_ace_veu_wait_idle();
		__kuiloong_ace_vsetcsr(8*vlen, VEUVLEN);
		__kuiloong_ace_vsetcsr(waddr, VEUWADDR);
		__kuiloong_ace_vadd(raddr1, raddr2);
	}

	if(((uint32_t)input_block & 0xffff) > 0x8000){
		free(input_block);
	}
    return output_vector;
}



int8_t* VecAdd_mask(int8_t *input_block, int8_t *bias, int N)
{
    ACENN_DEBUG("Get in VecAdd");
    ACENN_DEBUG("malloc size-- N:%d", N);
    int8_t *output_vector = (int8_t*)malloc(N * sizeof(int8_t));

    uint32_t raddr1 = (uint32_t)(uintptr_t)input_block;
    uint32_t raddr2 = (uint32_t)(uintptr_t)bias;
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

    kuiloong_ace_veu_wait_idle();
    
    __kuiloong_ace_vsetcsr( 
                            SCALAR_EN(0) | 
                            WRITE_BACK(1) | 
                            CLEAR_OB(1) | 
                            MODE(CFG_I8) | 
                            SHIFT(0) | 
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFF00, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vadd(raddr1, raddr2);

	if(((uint32_t)input_block & 0xffff) > 0x8000){
		free(input_block);
	}
    return output_vector;
}


#endif
