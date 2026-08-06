
#ifndef __VECTOR_RELU_HPP__
#define __VECTOR_RELU_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


// int8_t* Relu(int8_t *input_block, int M, int N)
// {
//     // // 参考 Softmax8 的内存分配模式
//     // ACENN_DEBUG("Get in Relu")
//     // int8_t *output_vector = (int8_t*)malloc(M * N * sizeof(int8_t));
//     // if (output_vector == NULL)
//     // {
//     //     ACENN_DEBUG_LITE("❌ Relu MALLOC FAILED! Not enough memory for %d bytes", M * N * sizeof(int8_t));
//     //     return NULL;
//     // }
    
//     // uint32_t raddr = (uint32_t)(uintptr_t)input_block;
//     // uint32_t waddr = (uint32_t)(uintptr_t)output_vector;
    
//     // int total_elements = 8 * M * N;

//     // while(__kuiloong_ace_vgetcsr(VEUSTATUS)&0x1){};

//     // __kuiloong_ace_vsetcsr( 
//     //                         SCALAR_EN(1) |      // ReLU不需要标量使能
//     //                         WRITE_BACK(1) | 
//     //                         CLEAR_OB(1) | 
//     //                         MODE(CFG_I8) | 
//     //                         SHIFT(0) | 
//     //                         RESET(0), VEUCFG);
//     // __kuiloong_ace_vsetcsr(total_elements, VEUVLEN);
//     // __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
//     // __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
//     // __kuiloong_ace_vmax(0, raddr);  // 与0比较取最大值实现ReLU

// 	// // free(input_block);
//     // ACENN_DEBUG("Relu return ready!");

//     // return output_vector;

//     ACENN_DEBUG("Relu return ready!");
//     return input_block;
// }

int8_t* Relu(int8_t *input_block, int M, int N)
{
    uint32_t raddr = (uint32_t)(uintptr_t)input_block;
    uint32_t waddr = raddr;
    int total_elements = M * N;
    int veu_elements = (total_elements / 16) * 16;

    ACENN_DEBUG("input addr: 0x%x, output addr: 0x%x, total elements: %d, veu elements: %d",
                raddr, waddr, total_elements, veu_elements);

    if (input_block == NULL || total_elements <= 0) {
        ACENN_DEBUG("Relu skip: invalid input or length");
        return input_block;
    }

    if (veu_elements > 0) {
        kuiloong_ace_veu_wait_idle();

        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(1) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(0) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * veu_elements, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
        __kuiloong_ace_vmax(0, raddr);
        kuiloong_ace_veu_wait_idle();
    }

    for (int i = veu_elements; i < total_elements; ++i) {
        if (input_block[i] < 0) {
            input_block[i] = 0;
        }
    }

    ACENN_DEBUG("Relu return ready!");
    return input_block;
}



int8_t* LeakyRelu(int8_t* input_block, int B, int C, int H, int W)
{
    ACENN_DEBUG("Get in LeakyRelu")

    const int total_values = B * C * H * W;
    if (input_block == NULL || total_values <= 0) {
        ACENN_DEBUG("LeakyRelu skip: invalid input or length");
        return input_block;
    }

    {
        uint32_t raddr = (uint32_t)(uintptr_t)input_block;
        uint32_t waddr = raddr;
        int total_elements = 8 * total_values;

        kuiloong_ace_veu_wait_idle();

        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(1) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(0) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(total_elements, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
        __kuiloong_ace_vmax(0, raddr);
        kuiloong_ace_veu_wait_idle();
    }

    ACENN_DEBUG("LeakyRelu return ready!");
    return input_block;
}


#endif
