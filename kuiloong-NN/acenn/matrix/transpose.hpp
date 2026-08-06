#ifndef __BASELEARNING_TRANSPOSE_HPP__
#define __BASELEARNING_TRANSPOSE_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

int8_t *Transpose(int8_t *input_blockA, int C , int M, int K)
{
    const int us = 8;
    int8_t *I = (int8_t *)malloc(64 * sizeof(int8_t));
    for (int i = 0; i < 8; i++)
    {
        for (int j = 0; j < 8; j++)
        {
            I[i * 8 + j] = (i == j);
        }
    }

    int8_t *output_blockD = (int8_t *)malloc(C * M * K * sizeof(int8_t));
    uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
    uint32_t a_addr, b_addr, d_addr;
    uint32_t a_ch, b_ch, d_ch, a_x, b_x, d_x;
    a_ch = 0, a_x = K / us, b_ch = 0, b_x = 1, d_ch = 1, d_x = M / 8;
    uint32_t id = 0, bias_address = 0;
    uint32_t stride_mode = 0, transpose_mode = 1;
    uint32_t shift_mode = 0;
    uint32_t register_mode = 0, conv_kernel = 0, work_mode = 0;
    uint32_t flow_loop_times = 1, flow_mode = 1;
    uint32_t cutbit = 0;

    for (int c = 0; c < C; ++c)
    {
        for (int i = 0; i < M / 8; ++i)
        {
            for (int j = 0; j < K / 8; ++j)
            {
                a_addr = (int32_t)(uintptr_t)(input_blockA + 8 * j + i * 8 * K + c * M * K);
                b_addr = (int32_t)(uintptr_t)(I);
                d_addr = (int32_t)(uintptr_t)(output_blockD + 8 * M * j + i * 8 + c * M * K);
                ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
                ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
                ins4 = (b_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
                ins3 = (b_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
                ins6 = a_addr & 0xFFFFF;
                ins5 = b_addr & 0xFFFFF;
                ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_loop_times & 0x3F) << 24);
                ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                kuiloong_ace_sau_wait_idle();
                __kuiloong_ace_msetins1(ins1, ins2);
                __kuiloong_ace_msetins2(ins3, ins4);
                __kuiloong_ace_msetins3(ins5, ins6);
                __kuiloong_ace_msetins4(ins7, ins8);
            }
        }
    }

    kuiloong_ace_sau_wait_idle();

    free(I);
    return output_blockD;
}

#endif
