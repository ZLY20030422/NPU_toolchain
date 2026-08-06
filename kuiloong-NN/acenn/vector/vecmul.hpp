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

#ifndef __VECTOR_VMUL_HPP__
#define __VECTOR_VMUL_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

inline int vecmul_nchw_norm_dim(int x) {
    return x > 0 ? x : 1;
}

inline int8_t vecmul_nchw_clamp_i8(int32_t v) {
    if (v > 127) {
        return 127;
    }
    if (v < -128) {
        return -128;
    }
    return (int8_t)v;
}

inline int vecmul_nchw_total(int n, int c, int h, int w) {
    return vecmul_nchw_norm_dim(n) * vecmul_nchw_norm_dim(c) * vecmul_nchw_norm_dim(h) * vecmul_nchw_norm_dim(w);
}

inline int vecmul_nchw_channel_index(int idx, int c, int h, int w) {
    int plane = vecmul_nchw_norm_dim(h) * vecmul_nchw_norm_dim(w);
    return (idx / plane) % vecmul_nchw_norm_dim(c);
}

inline int8_t vecmul_nchw_broadcast(const int8_t* data, int len, int n, int c, int h, int w, int idx, int8_t fallback) {
    if (data == NULL || len <= 0) {
        return fallback;
    }
    int total = vecmul_nchw_total(n, c, h, w);
    if (len == 1) {
        return data[0];
    }
    if (len == vecmul_nchw_norm_dim(c)) {
        return data[vecmul_nchw_channel_index(idx, c, h, w)];
    }
    if (len == total) {
        return data[idx];
    }
    return data[idx % len];
}

inline uint32_t vecmul_nchw_pack_i8(int8_t value) {
    uint32_t v = (uint32_t)(uint8_t)value;
    return v | (v << 8) | (v << 16) | (v << 24);
}

int8_t* VecMul_NCHW(int8_t* input, int N, int C, int H, int W, int8_t* rhs, int rhs_n)
{
    if (input == NULL) {
        return input;
    }

    int total = vecmul_nchw_total(N, C, H, W);
    int channels = vecmul_nchw_norm_dim(C);
    int plane = vecmul_nchw_norm_dim(H) * vecmul_nchw_norm_dim(W);

    if (rhs != NULL && rhs_n == 1) {
        ACENN_DEBUG("VecMul_NCHW using VEU scalar inplace");
        uint32_t input_addr = (uint32_t)(uintptr_t)input;
        uint32_t packed_rhs = vecmul_nchw_pack_i8(rhs[0]);
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(1) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(7) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * total, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(input_addr, VEUWADDR);
        __kuiloong_ace_vmul(packed_rhs, input_addr);
        kuiloong_ace_veu_wait_idle();
        return input;
    }
    if (rhs != NULL && rhs_n == channels) {
        ACENN_DEBUG("VecMul_NCHW using VEU channel-broadcast inplace");
        int batch = vecmul_nchw_norm_dim(N);
        for (int ni = 0; ni < batch; ++ni) {
            for (int ci = 0; ci < channels; ++ci) {
                int8_t* channel_input = input + (ni * channels + ci) * plane;
                uint32_t input_addr = (uint32_t)(uintptr_t)channel_input;
                uint32_t packed_rhs = vecmul_nchw_pack_i8(rhs[ci]);
                kuiloong_ace_veu_wait_idle();
                __kuiloong_ace_vsetcsr(
                                        SCALAR_EN(1) |
                                        WRITE_BACK(1) |
                                        CLEAR_OB(1) |
                                        MODE(CFG_I8) |
                                        SHIFT(7) |
                                        RESET(0), VEUCFG);
                __kuiloong_ace_vsetcsr(8 * plane, VEUVLEN);
                __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
                __kuiloong_ace_vsetcsr(input_addr, VEUWADDR);
                __kuiloong_ace_vmul(packed_rhs, input_addr);
            }
        }
        kuiloong_ace_veu_wait_idle();
        return input;
    }
    if (rhs != NULL && rhs_n == total) {
        ACENN_DEBUG("VecMul_NCHW using VEU vector inplace");
        uint32_t input_addr = (uint32_t)(uintptr_t)input;
        uint32_t rhs_addr = (uint32_t)(uintptr_t)rhs;
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(0) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(7) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * total, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(input_addr, VEUWADDR);
        __kuiloong_ace_vmul(input_addr, rhs_addr);
        kuiloong_ace_veu_wait_idle();
        return input;
    }

    ACENN_DEBUG("VecMul_NCHW using CPU fallback");
    for (int i = 0; i < total; ++i) {
        int8_t mul = vecmul_nchw_broadcast(rhs, rhs_n, N, C, H, W, i, 1);
        input[i] = vecmul_nchw_clamp_i8(((int32_t)input[i] * (int32_t)mul) >> 7);
    }
    return input;
}


int8_t* VecMul_1d(int8_t *input_block1, int8_t *input_block2, int N)
{
    int8_t *output_vector = (int8_t*)malloc(N * sizeof(int8_t));
    __kuiloong_ace_vsetcsr( 
                            SCALAR_EN(0) | 
                            WRITE_BACK(1) | 
                            CLEAR_OB(1) | 
                            MODE(CFG_I8) | 
                            SHIFT(0) | 
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    uint32_t raddr1 = (uint32_t)(uintptr_t)input_block1;
    uint32_t raddr2 = (uint32_t)(uintptr_t)input_block2;
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

    kuiloong_ace_veu_wait_idle();
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vmul(raddr1, raddr2);

    free(input_block1);
    free(input_block2);
    return output_vector;
}


int8_t* VecMul_2d(int8_t *input_block1, int8_t *input_block2, int M, int K, int N)
{
    int8_t *output_vector = (int8_t*)malloc(M*K * sizeof(int8_t));
    __kuiloong_ace_vsetcsr( 
                            SCALAR_EN(1) | 
                            WRITE_BACK(1) | 
                            CLEAR_OB(1) | 
                            MODE(CFG_I8) | 
                            SHIFT(0) | 
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    for(int i=0;i<M*K;i++){
        uint32_t raddr2 = (uint32_t)(uintptr_t)input_block1 + N*i;
        uint32_t waddr = (uint32_t)(uintptr_t)output_vector + N*i;

        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
        __kuiloong_ace_vmul(input_block2[i], raddr2);
    }

	if(((uint32_t)input_block1 & 0xffff) > 0x8000){
		free(input_block1);
		free(input_block2);
	}
    return output_vector;
}



int8_t* VecMul_mmoe(int8_t *input_block1, int8_t *input_block2, int M, int K, int N)
{
    // malloc output
    int8_t *output_vector = (int8_t*)malloc(M*K*N * sizeof(int8_t));
    uint32_t raddr;
    uint32_t waddr;
    // opt-config
    __kuiloong_ace_vsetcsr( 
                            SCALAR_EN(1) | 
                            WRITE_BACK(1) | 
                            CLEAR_OB(1) | 
                            MODE(CFG_I8) | 
                            SHIFT(7) | 
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

    // loop
    for(int i=0;i<K;i++){//4
        for(int j=0;j<M;j++){//8
            waddr = (uint32_t)(uintptr_t)output_vector + (j+i*M)*N;
            raddr = (uint32_t)(uintptr_t)input_block1 + (j+i*M)*N;
            int8_t input_param8 = (uint32_t)input_block2[i+j*K];
            int32_t input_param = input_param8 | (input_param8 << 8) | (input_param8 << 16) | (input_param8 << 24);

            kuiloong_ace_veu_wait_idle();
            __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
            __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
            __kuiloong_ace_vmul(input_param, raddr);
        }
    }

	if(((uint32_t)input_block1 & 0xffff) > 0x8000){
		free(input_block1);
		free(input_block2);
	}
    return output_vector;
}

#endif
