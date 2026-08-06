//////////////////////////////////////////////////////////////////////////////////
// Author:          chenghua xie - xiech@shu.edu.cn                             //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       conv.hpp                                                    //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Standard convolution                                        //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
#ifndef __MATRIX_CONV_HPP__
#define __MATRIX_CONV_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "pad.hpp"
#include "vmv16.hpp"
////////////////////////////////////////////////////////////////////////////////
// Function : Conv
// Description:
//      This function performs a 2D convolution (Conv2D) operation on a quantized
//      input feature map using fixed 3×3 convolution kernels. The implementation
//      is optimized for hardware execution and enforces strict constraints on
//      data layout, tensor dimensions, and parameters.
//
//      All tensors are stored as one-dimensional arrays with explicitly defined
//      memory layouts to ensure deterministic address calculation.
//
// Data Layout (Flattened 1D Arrays):
//
//      Input feature map:
//          Logical layout : [H][W][C]
//          Memory order   : row → column → channel
//
//      Convolution kernel:
//          Logical layout : [out_C][3][3][in_C]
//          Memory order   : output channel → row → column → input channel
//
//      Output feature map:
//          Logical layout : [out_H][out_W][out_C]
//          Memory order   : row → column → output channel
//
//      where:
//          out_H = floor((in_H + 2*padding − 3) / Stride) + 1
//          out_W = floor((in_W + 2*padding − 3) / Stride) + 1
//
// Operation Description:
//      For each output channel, a 3×3 kernel is applied across all input channels.
//      The convolution results are accumulated internally and then quantized by
//      applying a logical right shift specified by Cutbit.
//
// Parameter Constraints:
//      - Input height (in_H) must be >= 3
//      - Input width (in_W):
//          * Must be a multiple of 16 when Stride = 1
//          * Must be a multiple of 32 when Stride = 2
//      - Kernel size is fixed to 3×3
//      - Output channel count (out_C) must be a multiple of 8
//      - Stride ∈ {1, 2}
//      - Padding ∈ {0, 1}
//      - Cutbit specifies logical right shift amount for output quantization
//
// Parameters:
//      int8_t *input_blockA
//          Pointer to the input feature map data (int8 quantized),
//          stored in flattened [H][W][C] order.
//
//      int in_C
//          Number of input channels.
//
//      int in_H
//          Height (number of rows) of the input feature map.
//
//      int in_W
//          Width (number of columns) of the input feature map.
//
//      int8_t *kernel_block
//          Pointer to the convolution kernel data (int8 quantized),
//          stored in flattened [out_C][3][3][in_C] order.
//
//      int out_C
//          Number of output channels (must be a multiple of 8).
//
//      int Stride
//          Convolution stride (1 or 2).
//
//      int padding
//          Zero-padding control:
//              0 : no padding
//              1 : pad 1 pixel on all sides
//
//      int Cutbit
//          Number of bits for logical right shift applied to the accumulated result.
//
// Return:
//      int8_t *
//          Pointer to the output feature map (int8 quantized), stored in flattened
//          [out_H][out_W][out_C] order. Returns nullptr if parameters are invalid
//          or memory allocation fails.
////////////////////////////////////////////////////////////////////////////////

int8_t *Conv(int8_t *input_blockA, int in_C, int in_H, int in_W, int8_t *kernel_block,
             int out_C, int Stride, int padding, int Cutbit)
{
    ACENN_DEBUG("Conv Info: in_C=%d, in_H=%d, in_W=%d, out_C=%d, Stride=%d, padding=%d, Cutbit=%d",
                 in_C, in_H, in_W, out_C, Stride, padding, Cutbit);
    if (padding == 1)
    {
        int8_t *input_blockA_padding = Pad(input_blockA, in_C, in_H, in_W, Stride);
        int in_H_MEMS, in_W_MEMS; 
        in_W += 2;
        in_H += 2;
        in_H_MEMS = in_H;
        in_W_MEMS = ((in_W + 7) / 8) * 8;;
        const int us = 8;
        ACENN_DEBUG("get in conv");
        int out_H, out_W; 
        if (Stride == 1)
        {
            out_H = in_H - 2;
            out_W = ((in_W + 5) / 8) * 8;
        }
        else
        {
            out_H = (in_H - 1) / 2;
            out_W = ((((in_W-1) / 2) + 5) / 8) * 8;
        }
        ACENN_DEBUG("get in conv1");
        
        int8_t *output_blockD = (int8_t *)malloc(out_C * out_H * out_W * sizeof(int8_t));
        if (output_blockD == NULL)
        {
            ACENN_DEBUG_LITE("❌ Conv MALLOC FAILED! Not enough memory for %d bytes", out_C * out_H * out_W * sizeof(int8_t));
            return NULL;
        }

        //  配置寄存器
        uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
        uint32_t a_addr, k_addr, d_addr;
        uint32_t a_ch, k_ch, d_ch, a_x, k_x, d_x;
        a_ch = in_H, a_x = (in_W + 7) / us, k_ch = 9, k_x = out_C / us, d_ch = out_H, d_x = out_W / us;

        ACENN_DEBUG("get in conv2");

        int32_t id = 0, bias_address = 0;
        int32_t transpose_mode = 0, conv_kernel = 3;
        int32_t shift_mode = 0;
        int32_t register_mode = 0, work_mode = 1;
        int32_t flow_times, flow_mode;
        int32_t cutbit = 0;
        int32_t stride_mode = Stride - 1;

        ACENN_DEBUG("out_H=%d, out_W=%d", out_H, out_W);

        if (Stride == 1)
        {
            for (int oc = 0; oc < (out_C + 7) / 8; oc++)
            {
                for (int ih = 0; ih < in_H - 2; ih++)
                {
                    for (int iw = 0; iw < (in_W + 7) / 8; iw++)
                    {
                        for (int ic = 0; ic < (in_C + 7) / 8; ic++)
                        {
                            if (ic == (in_C + 7) / 8 - 1)
                            {
                                flow_times = in_C - ic * 8;
                                flow_mode = 1;
                            }
                            else
                            {
                                flow_times = 8;
                                flow_mode = 2;
                            }
                            // ACENN_DEBUG("conv loop info -- oc:%d, ih:%d, iw:%d, ic:%d", oc, ih, iw, ic);
                            a_addr = (int32_t)(uintptr_t)(input_blockA_padding + ic * in_H_MEMS * 8 * in_W_MEMS + iw * 8 + ih * in_W_MEMS); // 输入地址
                            k_addr = (int32_t)(uintptr_t)(kernel_block + ic * out_C * 9 * 8 + oc * 8);                       // kernel地址
                            d_addr = (int32_t)(uintptr_t)(output_blockD + iw * 8 + ih * out_W + oc * out_W * out_H * 8);     // 输出地址
                            ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
                            ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
                            ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
                            ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
                            ins6 = a_addr & 0xFFFFFF;
                            ins5 = k_addr & 0xFFFFFF;
                            ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                            ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                            kuiloong_ace_sau_wait_idle();
                            __kuiloong_ace_msetins1(ins1, ins2);
                            __kuiloong_ace_msetins2(ins3, ins4);
                            __kuiloong_ace_msetins3(ins5, ins6);
                            __kuiloong_ace_msetins4(ins7, ins8);
                        }
                    }
                }
            }
        }
        else
        {
            for (int oc = 0; oc < (out_C + 7) / 8; oc++)
            {
                for (int ih = 0; ih < out_H; ih++)
                {
                    for (int iw = 0; iw < (in_W + 13) / 16; iw++)
                    {
                        for (int ic = 0; ic < (in_C + 3) / 4; ic++)
                        {
                            if (ic == (in_C + 3) / 4 - 1)
                            {
                                flow_times = in_C - ic * 4;
                                flow_mode = 1;
                            }
                            else
                            {
                                flow_times = 4;
                                flow_mode = 2;
                            }
                            // ACENN_DEBUG("conv loop info -- oc:%d, ih:%d, iw:%d, ic:%d", oc, ih, iw, ic);
                            a_addr = (int32_t)(uintptr_t)(input_blockA_padding + ic * in_W_MEMS * in_H_MEMS * 4 + iw * 16 + ih * in_W_MEMS * 2); // 输入地址
                            k_addr = (int32_t)(uintptr_t)(kernel_block + ic * 9 * out_C * 4 + oc * 8);                            // kernel地址
                            d_addr = (int32_t)(uintptr_t)(output_blockD + iw * 8 + ih * out_W + oc * out_W * out_H * 8);          // 输出地址
                            ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
                            ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
                            ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
                            ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
                            ins6 = a_addr & 0xFFFFFF;
                            ins5 = k_addr & 0xFFFFFF;
                            ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                            ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                            
                            kuiloong_ace_sau_wait_idle();
                            __kuiloong_ace_msetins1(ins1, ins2);
                            __kuiloong_ace_msetins2(ins3, ins4);
                            __kuiloong_ace_msetins3(ins5, ins6);
                            __kuiloong_ace_msetins4(ins7, ins8);
                        }
                    }
                }
            }
        }

        // for (int i = 0; i < 128; ++i)
        // {
        //     ACENN_DEBUG("%d ", output_blockD[i]);
        // }
        
        kuiloong_ace_sau_wait_idle();

        free(input_blockA_padding);
        // int8_t *output_conv2d = Vmv(output_blockD, out_C, out_H, out_W, Stride);
        

        return output_blockD;
    }
    else
    {
        const int us = 8;
        ACENN_DEBUG("get in conv");
        int out_H, out_W;
        if (Stride == 1)
        {
            out_H = in_H - 2;
            out_W = ((in_W + 7) / 8) * 8;
        }
        else
        {
            out_H = (in_H - 3) / 2 + 1;
            out_W = in_W / 2; // in_W=16n
        }
        ACENN_DEBUG("get in conv1");

        int8_t *output_blockD = (int8_t *)malloc(out_C * out_H * out_W * sizeof(int8_t));
        if (output_blockD == NULL) {
            ACENN_DEBUG_LITE("❌ MALLOC FAILED! Requested: %d bytes", out_C * out_H * out_W * sizeof(int8_t));
            // 尝试获取堆状态信息进行调试
            return NULL;
        }

        //  配置寄存器
        uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
        uint32_t a_addr, k_addr, d_addr;
        uint32_t a_ch, k_ch, d_ch, a_x, k_x, d_x;
        a_ch = in_H, a_x = (in_W + 7) / us, k_ch = 9, k_x = out_C / us, d_ch = out_H, d_x = out_W / us;

        ACENN_DEBUG("get in conv2");

        int32_t id = 0, bias_address = 0;
        int32_t transpose_mode = 0, conv_kernel = 3;
        int32_t shift_mode = 0;
        int32_t register_mode = 0, work_mode = 1;
        int32_t flow_times, flow_mode;
        int32_t cutbit = 0;
        int32_t stride_mode = Stride - 1;
        ACENN_DEBUG("get in conv3");

        if (Stride == 1)
        {
            for (int oc = 0; oc < (out_C + 7) / 8; oc++)
            {
                for (int ih = 0; ih < in_H - 2; ih++)
                {
                    for (int iw = 0; iw < (in_W + 7) / 8; iw++)
                    {
                        for (int ic = 0; ic < (in_C + 7) / 8; ic++)
                        {
                            if (ic == (in_C + 7) / 8 - 1)
                            {
                                flow_times = in_C - ic * 8;
                                flow_mode = 1;
                            }
                            else
                            {
                                flow_times = 8;
                                flow_mode = 2;
                            }
                            // ACENN_DEBUG("conv loop info -- oc:%d, ih:%d, iw:%d, ic:%d", oc, ih, iw, ic);

                            a_addr = (int32_t)(uintptr_t)(input_blockA + ic * in_H * 8 * in_W + iw * 8 + ih * in_W);     // 输入地址
                            k_addr = (int32_t)(uintptr_t)(kernel_block + ic * out_C * 9 * 8 + oc * 8);                   // kernel地址
                            d_addr = (int32_t)(uintptr_t)(output_blockD + iw * 8 + ih * out_W + oc * out_W * out_H * 8); // 输出地址
                            ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
                            ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
                            ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
                            ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
                            ins6 = a_addr & 0xFFFFFF;
                            ins5 = k_addr & 0xFFFFFF;
                            ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                            ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                            kuiloong_ace_sau_wait_idle();
                            __kuiloong_ace_msetins1(ins1, ins2);
                            __kuiloong_ace_msetins2(ins3, ins4);
                            __kuiloong_ace_msetins3(ins5, ins6);
                            __kuiloong_ace_msetins4(ins7, ins8);
                        }
                    }
                }
            }
        }
        else
        {
            for (int oc = 0; oc < (out_C + 7) / 8; oc++)
            {
                for (int ih = 0; ih < out_H; ih++)
                {
                    for (int iw = 0; iw < (in_W + 13) / 16; iw++)
                    {
                        for (int ic = 0; ic < (in_C + 3) / 4; ic++)
                        {
                            if (ic == (in_C + 3) / 4 - 1)
                            {
                                flow_times = in_C - ic * 4;
                                flow_mode = 1;
                            }
                            else
                            {
                                flow_times = 4;
                                flow_mode = 2;
                            }
                            a_addr = (int32_t)(uintptr_t)(input_blockA + ic * in_W * in_H * 4 + iw * 16 + ih * in_W * 2); // 输入地址
                            k_addr = (int32_t)(uintptr_t)(kernel_block + ic * 9 * out_C * 4 + oc * 8);                    // kernel地址
                            d_addr = (int32_t)(uintptr_t)(output_blockD + iw * 8 + ih * out_W + oc * out_W * out_H * 8);  // 输出地址
                            ins2 = (transpose_mode & 0x03) | ((cutbit & 0x1f) << 2);
                            ins1 = (register_mode & 0x3) | ((conv_kernel & 0x3) << 2) | ((stride_mode & 0x1) << 4) | ((shift_mode & 0x1) << 5);
                            ins4 = (k_ch & 0xFF) | ((a_ch & 0xFF) << 8) | ((d_ch & 0xFF) << 16);
                            ins3 = (k_x & 0x7F) | ((a_x & 0x7F) << 8) | ((d_x & 0x7F) << 16);
                            ins6 = a_addr & 0xFFFFFF;
                            ins5 = k_addr & 0xFFFFFF;
                            ins8 = (bias_address & 0xFFFFF) | ((work_mode & 0x3) << 20) | ((flow_mode & 0x3) << 22) | ((flow_times & 0x3F) << 24);
                            ins7 = (1 & 0x1) | ((id & 0xFF) << 1) | ((d_addr & 0xFFFFF) << 9);
                            kuiloong_ace_sau_wait_idle();
                            __kuiloong_ace_msetins1(ins1, ins2);
                            __kuiloong_ace_msetins2(ins3, ins4);
                            __kuiloong_ace_msetins3(ins5, ins6);
                            __kuiloong_ace_msetins4(ins7, ins8);
                        }
                    }
                }
            }
        }
        kuiloong_ace_sau_wait_idle();

        free(input_blockA);
        return output_blockD;
    }
}

#endif
