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

#ifndef __VECTOR_CLIP_HPP__
#define __VECTOR_CLIP_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

//保护维度，当生成器传0进来时，仍然能正确处理
inline int vecclip_nchw_norm_dim(int x) {
    return x > 0 ? x : 1;
}
// 标量广播
inline int vecclip_nchw_total(int n, int c, int h, int w) {
    return vecclip_nchw_norm_dim(n) * vecclip_nchw_norm_dim(c) * vecclip_nchw_norm_dim(h) * vecclip_nchw_norm_dim(w);
}
// channel广播
inline int vecclip_nchw_channel_index(int idx, int c, int h, int w) {
    int plane = vecclip_nchw_norm_dim(h) * vecclip_nchw_norm_dim(w);
    return (idx / plane) % vecclip_nchw_norm_dim(c);
}
    
inline int8_t vecclip_nchw_broadcast(const int8_t* data, int len, int n, int c, int h, int w, int idx, int8_t fallback) {
    if (data == NULL || len <= 0) {
        return fallback;
    }
    //标量广播
    int total = vecclip_nchw_total(n, c, h, w);
    if (len == 1) {
        return data[0];
    }
    //channel广播
    if (len == vecclip_nchw_norm_dim(c)) {
        return data[vecclip_nchw_channel_index(idx, c, h, w)];
    }
    //逐元素广播
    if (len == total) {
        return data[idx];
    }
    return data[idx % len];
}

int8_t* VecClip_NCHW(int8_t* input, int N, int C, int H, int W,
                     int8_t* clip_min, int clip_min_n,
                     int8_t* clip_max, int clip_max_n)
{
    if (input == NULL) {
        return input;
    }

    int total = vecclip_nchw_total(N, C, H, W);
    int channels = vecclip_nchw_norm_dim(C);
    int plane = vecclip_nchw_norm_dim(H) * vecclip_nchw_norm_dim(W);

    if (clip_min != NULL && clip_max != NULL && clip_min_n == 1 && clip_max_n == 1) {
        ACENN_DEBUG("VecClip_NCHW using VEU scalar inplace");
        uint32_t addr = (uint32_t)(uintptr_t)input;
        uint32_t clip_param = (((uint32_t)(uint8_t)clip_max[0]) << 16) | ((uint32_t)(uint8_t)clip_min[0]);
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
        __kuiloong_ace_vsetcsr(addr, VEUWADDR);
        __kuiloong_ace_vnclip(clip_param, addr);
        return input;
    }
    if (clip_min != NULL && clip_max != NULL && clip_min_n == channels && clip_max_n == channels) {
        ACENN_DEBUG("VecClip_NCHW using VEU channel-broadcast inplace");
        int batch = vecclip_nchw_norm_dim(N);
        for (int ni = 0; ni < batch; ++ni) {
            for (int ci = 0; ci < channels; ++ci) {
                int8_t* channel_input = input + (ni * channels + ci) * plane;
                uint32_t addr = (uint32_t)(uintptr_t)channel_input;
                uint32_t clip_param = (((uint32_t)(uint8_t)clip_max[ci]) << 16) | ((uint32_t)(uint8_t)clip_min[ci]);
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
                __kuiloong_ace_vsetcsr(addr, VEUWADDR);
                __kuiloong_ace_vnclip(clip_param, addr);
            }
        }
        return input;
    }

    ACENN_DEBUG("VecClip_NCHW using CPU fallback");
    for (int i = 0; i < total; ++i) {
        int32_t min_v = (int32_t)vecclip_nchw_broadcast(clip_min, clip_min_n, N, C, H, W, i, -128);
        int32_t max_v = (int32_t)vecclip_nchw_broadcast(clip_max, clip_max_n, N, C, H, W, i, 127);
        int32_t v = (int32_t)input[i];
        if (v < min_v) {
            v = min_v;
        }
        if (v > max_v) {
            v = max_v;
        }
        input[i] = (int8_t)v;
    }
    return input;
}


int8_t* VecClip_1d(int8_t *input_block, int8_t *clip_min, int8_t *clip_max, int N)
{
    ACENN_DEBUG("Get in VecClip");
    ACENN_DEBUG("malloc size-- N:%d", N);
    int8_t *output_vector = (int8_t*)malloc(N * sizeof(int8_t));

    uint32_t input_addr = (uint32_t)(uintptr_t)input_block;
    uint32_t input_clip_param = (((uint32_t)(uint8_t)(*clip_max)) << 16) | ((uint32_t)(uint8_t)(*clip_min));
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

    kuiloong_ace_veu_wait_idle();
    
    __kuiloong_ace_vsetcsr( 
                            SCALAR_EN(1) | 
                            WRITE_BACK(1) | 
                            CLEAR_OB(1) | 
                            MODE(CFG_I8) | 
                            SHIFT(0) | 
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vnclip(input_clip_param, input_addr);

	if(((uint32_t)input_block & 0xffff) > 0x8000){
		free(input_block);
	}
    return output_vector;
}

#endif
