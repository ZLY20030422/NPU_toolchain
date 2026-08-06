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

#ifndef __VECTOR_SOFTMAX_HPP__
#define __VECTOR_SOFTMAX_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


// 读取mscratch寄存器（RISC-V内联汇编）
static inline uint32_t get_mscratch_4lut() {
    uint32_t val;
    __asm__ __volatile__(
        "csrr %0, mscratch"  // 读取mscratch到val（若寄存器是地址，用csrr %0, 0xXXX）
        : "=r" (val)
        :
        : "memory"
    );
    return val & 0x1;  // 只关注最低位（0或1）
}


const int8_t __attribute__((section(".heap_vars_a"))) piecewise_exp_lut_32_a[256] = {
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

const int8_t __attribute__((section(".heap_vars_b"))) piecewise_exp_lut_32_b[256] = {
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
            if (get_mscratch_4lut() == 0){
                output_vector[j*N + i] = piecewise_exp_lut_32_a[index];
            }else{
                output_vector[j*N + i] = piecewise_exp_lut_32_b[index];
            }
        }
    }
    free(max_val);
    free(input_vector);
    return output_vector;
}


// const uint8_t __attribute__((section(".heap_vars_a"))) piecewise_exp_lut_32_a[256] = {
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
//     2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
//     2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3,
//     3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4,
//     4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6,
//     6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8,
//     9, 9, 9,10,10,10,10,11,11,11,12,12,12,13,13,13,
//     14,14,15,15,16,16,17,17,18,18,19,19,20,20,21,22,
//     22,23,24,25,25,26,27,27,28,29,30,31,32,33,34,35,
//     36,37,39,40,41,42,44,45,46,48,49,51,53,54,56,57,
//     59,61,63,65,67,69,71,73,76,78,81,84,86,89,91,94,
//     97,101,104,107,111,114,117,121,125,129,133,138,142,146,150,155,
//     160,166,171,177,182,188,193,199,206,213,220,227,234,241,248,255
// };

// const uint8_t __attribute__((section(".heap_vars_b"))) piecewise_exp_lut_32_b[256] = {
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
//     1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
//     2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
//     2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3,
//     3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4,
//     4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6,
//     6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8,
//     9, 9, 9,10,10,10,10,11,11,11,12,12,12,13,13,13,
//     14,14,15,15,16,16,17,17,18,18,19,19,20,20,21,22,
//     22,23,24,25,25,26,27,27,28,29,30,31,32,33,34,35,
//     36,37,39,40,41,42,44,45,46,48,49,51,53,54,56,57,
//     59,61,63,65,67,69,71,73,76,78,81,84,86,89,91,94,
//     97,101,104,107,111,114,117,121,125,129,133,138,142,146,150,155,
//     160,166,171,177,182,188,193,199,206,213,220,227,234,241,248,255
// };

// uint8_t* Softmax8(int8_t *input_vector, int M, int N) {
//     ACENN_DEBUG("Get in Softmax8");
//     ACENN_DEBUG("VEU lookup_softmax8 START: In[%d] N = %d -> Out[%d]", N, N, N);
//     int8_t *max_val = (int8_t*)malloc(M * sizeof(int8_t));
//     uint8_t *output_vector = (uint8_t*)malloc(N * sizeof(uint8_t));

//     // 查找最大值
//     if (N < 16) {
//         for (int j = 0; j < M; ++j) {
//             max_val[j] = input_vector[j*N];
//             for (int i = 1; i < N; ++i) {
//                 if (input_vector[j*N+i] > max_val[j])
//                     max_val[j] = input_vector[j*N+i];
//             }
//         }
//     } else {
//         uint32_t raddr = (uint32_t)(uintptr_t)input_vector;
//         uint32_t waddr = (uint32_t)(uintptr_t)max_val;
//         __kuiloong_ace_vsetcsr(
//                                 SCALAR_EN(0) |
//                                 WRITE_BACK(1) |
//                                 CLEAR_OB(1) |
//                                 MODE(CFG_I8) |
//                                 SHIFT(0) |
//                                 RESET(0), VEUCFG);
//         __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
//         __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
//         __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
//         __kuiloong_ace_vredmax(raddr);
//     }

//     // 查表
//     for (int j = 0; j < M; ++j) {
//         for (int i = 0; i < N; ++i) {
//             int16_t shifted = (int16_t)input_vector[j*N + i] - max_val[j];
//             uint8_t index = (shifted < -255) ? 0 : (uint8_t)(shifted + 255);
//             if (get_mscratch_4lut() == 0){
//                 output_vector[j*N + i] = piecewise_exp_lut_32_a[index];
//             }else{
//                 output_vector[j*N + i] = piecewise_exp_lut_32_b[index];
//             }
//         }
//     }
//     free(max_val);
//     free(input_vector);
//     return output_vector;
// }


#endif
