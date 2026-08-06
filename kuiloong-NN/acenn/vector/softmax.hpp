

#ifndef __VECTOR_SOFTMAX_HPP__
#define __VECTOR_SOFTMAX_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

const int8_t __attribute__((section(".heap_vars"))) piecewise_exp_lut_32[256] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 
    4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 
    6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 
    10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 
    14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 20, 
    21, 21, 22, 23, 23, 24, 25, 26, 27, 27, 28, 29, 30, 
    31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 45, 
    46, 47, 49, 50, 52, 54, 55, 57, 59, 61, 63, 64, 67, 
    69, 71, 73, 75, 78, 80, 83, 85, 88, 91, 94, 97, 100, 
    103, 106, 109, 113, 116, 120, 124, 127
};



int8_t* Softmax8(int8_t *input_vector, int M, int N) {
    ACENN_DEBUG("Get in Softmax8");
    ACENN_DEBUG("VEU lookup_softmax8 START: In[%d] N = %d -> Out[%d]", N, N, N);
    int8_t *max_val = (int8_t*)malloc(M * sizeof(int8_t));
    int8_t *output_vector = (int8_t*)malloc(M*N * sizeof(int8_t));

    // 查找最大值
    if (N < 16) {
        for (int j = 0; j < M; ++j) {
            max_val[j] = input_vector[j*N];
            for (int i = 1; i < N; ++i) {
                if (input_vector[j*N+i] > max_val[j])
                    max_val[j] = input_vector[j*N+i];
            }
        }
    } else {
        uint32_t raddr = (uint32_t)(uintptr_t)input_vector;
        uint32_t waddr = (uint32_t)(uintptr_t)max_val;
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
        __kuiloong_ace_vredmax(raddr);
    }

    // 查表
    for (int j = 0; j < M; ++j) {
        for (int i = 0; i < N; ++i) {
            int16_t shifted = (int16_t)input_vector[j*N + i] - max_val[j];
            uint8_t index = (shifted < -255) ? 0 : (uint8_t)(shifted + 255);
			output_vector[j*N + i] = piecewise_exp_lut_32[index];
        }
    }
    free(max_val);
    free(input_vector);
    return output_vector;
}


#endif
