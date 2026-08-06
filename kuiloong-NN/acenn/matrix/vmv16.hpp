//////////////////////////////////////////////////////////////////////////////////
// Author:          chenghua xie - xiech@shu.edu.cn                             //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       vmv.hpp                                                     //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     only used in conv operator                                  //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
#ifndef __MATRIX_VMV_HPP__
#define __MATRIX_VMV_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"
////////////////////////////////////////////////////////////////////////////////
// Function : Vmv
// Description:
//      This function performs a column-wise truncation (valid-region extraction)
///     on a quantized input feature map. It removes redundant columns introduced
//      by prior padding or alignment operations, retaining only the valid spatial
//      region required for subsequent computation or output formatting.
//
//      Specifically, when the input width conforms to the aligned form:
//          W_in = 16 * n + 16
//      this function keeps only the first 16 * n columns and discards the last
//      16 padded columns. Padding columns are assumed to contain no valid data.
//
// Data Layout (Flattened 1D Array):
//
//      Input  feature map : [H][W_in][C]
//      Output feature map : [H][W_out][C]
//
//      Memory order (both input and output):
//          row → column → channel
//
//      where:
//          W_out = W_in − 16
//
// Operation Constraints:
//      - The input width (in_W) must satisfy: in_W = 16 * n + 16
//      - Only column truncation is performed; row and channel dimensions
//        remain unchanged
//      - Data in the discarded columns is ignored
//
// Parameters:
//      int8_t *input_block
//          Pointer to the input feature map data (int8 quantized),
//          stored in flattened [H][W_in][C] order.
//
//      int in_C
//          Number of channels.
//
//      int in_H
//          Height (number of rows) of the input feature map.
//
//      int in_W
//          Width (number of columns) of the input feature map,
//          must be of the form 16*n + 16.
//
//      int Stride
//          Stride used in the preceding convolution operation.
//          (Reserved for interface consistency; does not affect truncation
//          behavior in the current implementation.)
//
// Return:
//      int8_t *
//          Pointer to the output feature map (int8 quantized), stored in
//          flattened [H][16*n][C] order. Returns nullptr if:
//              - Input pointer is null
//              - in_W does not satisfy the required alignment form
//              - Memory allocation fails
////////////////////////////////////////////////////////////////////////////////

int8_t *Vmv(int8_t *input_block, int in_C, int in_H, int in_W, int Stride)
{

    // int requested_size = in_C * in_H * (in_W - 16) * sizeof(int8_t);
    int requested_size = (in_W - 16) * sizeof(int8_t);
    ACENN_DEBUG("Get in Vmv Function, Output malloc size-- %d bytes", requested_size);
    int8_t *output_vector = (int8_t *)malloc(requested_size);
    ACENN_DEBUG("malloc returned address: %p (0x%x)", output_vector, (uint32_t)(uintptr_t)output_vector);

    if (output_vector == NULL) {
        ACENN_DEBUG_LITE("❌ Vmv MALLOC FAILED! Not enough memory for %d bytes", requested_size);
        return NULL;
    }


    ACENN_DEBUG("Vmv Info: in_C=%d, in_H=%d, in_W=%d, Stride=%d",
                 in_C, in_H, in_W, Stride);

    kuiloong_ace_veu_wait_idle();

    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) |
            WRITE_BACK(1) |
            CLEAR_OB(1) |
            MODE(CFG_I8) |
            SHIFT(0) |
            RESET(0),
        VEUCFG);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    // if (Stride == 1)
    // {
    for (int j = 0; j < in_C; ++j)
    {
        for (int i = 0; i < in_H; ++i)
        {
            kuiloong_ace_veu_wait_idle();
            uint32_t raddr1 = (uint32_t)(uintptr_t)(input_block + i * in_W + j * in_H * in_W);
            uint32_t waddr = (uint32_t)(uintptr_t)(output_vector + i * (in_W - 16) + j * in_H * (in_W - 16));
            __kuiloong_ace_vsetcsr(8 * (in_W - 16), VEUVLEN);
            __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
            __kuiloong_ace_vmv(raddr1);
        }
    }
    // }
    // else // stride=2的话必须要满足32n
    // {
    //     for (int j = 0; j < in_C; ++j)
    //     {
    //         for (int i = 0; i < in_H; ++i)
    //         {
    //             while (__kuiloong_ace_vgetcsr(VEUSTATUS))
    //             {
    //             };
    //             raddr1 = (uint32_t)(uintptr_t)(input_block + i * in_W + j * in_H * in_W);
    //             waddr = (uint32_t)(uintptr_t)(output_vector + i * (in_W - 32) / 2 + j * in_H * (in_W - 32) / 2);
    //             __kuiloong_ace_vsetcsr(8 * (in_W - 32) / 2, VEUVLEN);
    //             __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    //             __kuiloong_ace_vmv(raddr1);
    //         }
    //     }
    // }

    ff_free(input_block);
    return output_vector;
}

#endif