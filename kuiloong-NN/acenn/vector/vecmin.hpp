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

#ifndef __VECTOR_VMIN_HPP__
#define __VECTOR_VMIN_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


int8_t* VecMin_1d(int8_t *vector1, int8_t *vector2, int N)
{
    ACENN_DEBUG("Get in VecMin");
    ACENN_DEBUG("malloc size-- N:%d", N);
    int8_t *output_vector = (int8_t*)malloc(N * sizeof(int8_t));

    uint32_t raddr1 = (uint32_t)(uintptr_t)vector1;
    uint32_t raddr2 = (uint32_t)(uintptr_t)vector2;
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
    __kuiloong_ace_vmin(raddr1, raddr2);

    free(vector1);
    free(vector2);
    return output_vector;
}

#endif
