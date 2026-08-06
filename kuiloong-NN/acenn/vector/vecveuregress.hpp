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

#ifndef __VECTOR_VREGRESS_HPP__
#define __VECTOR_VREGRESS_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


#if defined(VTYPE_UINT8)
uint8_t* VecRegress_1d(uint8_t *vector1, uint8_t *vector2, int N, int mode, int slide_shift, int op_id, int clip_param, int opt_shift)
#elif defined(VTYPE_UINT16)
uint16_t* VecRegress_1d(uint16_t *vector1, uint16_t *vector2, int N, int mode, int slide_shift, int op_id, int clip_param, int opt_shift)
#elif defined(VTYPE_INT8)
int8_t* VecRegress_1d(int8_t *vector1, int8_t *vector2, int N, int mode, int slide_shift, int op_id, int clip_param, int opt_shift)
#elif defined(VTYPE_INT16)
int16_t* VecRegress_1d(int16_t *vector1, int16_t *vector2, int N, int mode, int slide_shift, int op_id, int clip_param, int opt_shift)
#else
int8_t* VecRegress_1d(int8_t *vector1, int8_t *vector2, int N, int mode, int slide_shift, int op_id, int clip_param, int opt_shift)
#endif
{

    ACENN_DEBUG("Get in mode %d", mode);
    ACENN_DEBUG("Get in slide_shift %d", slide_shift);
    ACENN_DEBUG("Get in opt_shift %d", opt_shift);
    ACENN_DEBUG("Get in clip_param %d", clip_param);
    ACENN_DEBUG("Get in func %d", op_id);
    ACENN_DEBUG("malloc size-- N:%d", N);
    #if       defined(UINT8_VEU_VREDMIN_TEST_ID)    || defined(UINT16_VEU_VREDMIN_TEST_ID)     || defined(INT8_VEU_VREDMIN_TEST_ID)    || defined(INT16_VEU_VREDMIN_TEST_ID)      \
           || defined(UINT8_VEU_VREDMAX_TEST_ID)    || defined(UINT16_VEU_VREDMAX_TEST_ID)     || defined(INT8_VEU_VREDMAX_TEST_ID)    || defined(INT16_VEU_VREDMAX_TEST_ID)      \
           || defined(UINT8_VEU_VREDSUM_TEST_ID)    || defined(UINT16_VEU_VREDSUM_TEST_ID)     || defined(INT8_VEU_VREDSUM_TEST_ID)    || defined(INT16_VEU_VREDSUM_TEST_ID)      
       int output_len = 16;
    #else
       int output_len = N;
    #endif
    
    #if defined(VTYPE_UINT8)
    uint8_t *output_vector = (uint8_t*)malloc(output_len * sizeof(uint8_t));
    ACENN_DEBUG("malloc VTYPE_UINT8 complete");
    #elif defined(VTYPE_UINT16)
    uint16_t *output_vector = (uint16_t*)malloc(output_len * sizeof(uint16_t));
    ACENN_DEBUG("malloc VTYPE_UINT16 complete");
    #elif defined(VTYPE_INT8)
    int8_t *output_vector = (int8_t*)malloc(output_len * sizeof(int8_t));
    ACENN_DEBUG("malloc VTYPE_INT8 complete");
    #elif defined(VTYPE_INT16)
    int16_t *output_vector = (int16_t*)malloc(output_len * sizeof(int16_t));
    ACENN_DEBUG("malloc VTYPE_INT16 complete");
    #else
    int8_t *output_vector = (int8_t*)malloc(output_len * sizeof(int8_t));
    ACENN_DEBUG("malloc VTYPE_INT8 complete");
    #endif

    uint32_t raddr1 = (uint32_t)(uintptr_t)vector1;
    uint32_t raddr2 = (uint32_t)(uintptr_t)vector2;
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;

    // wait until previous operation complete
    kuiloong_ace_veu_wait_idle();
    ACENN_DEBUG("veu is free");
    #if   defined(UINT8_VEU_VSLIDEUP_TEST_ID)   || defined(UINT16_VEU_VSLIDEUP_TEST_ID)    || defined(INT8_VEU_VSLIDEUP_TEST_ID)   || defined(INT16_VEU_VSLIDEUP_TEST_ID)     \
       || defined(UINT8_VEU_VSLIDEDOWN_TEST_ID) || defined(UINT16_VEU_VSLIDEDOWN_TEST_ID)  || defined(INT8_VEU_VSLIDEDOWN_TEST_ID) || defined(INT16_VEU_VSLIDEDOWN_TEST_ID)   \
       || defined(UINT8_VEU_VSSRL_TEST_ID)      || defined(UINT16_VEU_VSSRL_TEST_ID)       || defined(INT8_VEU_VSSRL_TEST_ID)      || defined(INT16_VEU_VSSRL_TEST_ID)        \
       || defined(UINT8_VEU_VSSRA_TEST_ID)      || defined(UINT16_VEU_VSSRA_TEST_ID)       || defined(INT8_VEU_VSSRA_TEST_ID)      || defined(INT16_VEU_VSSRA_TEST_ID)        \
       || defined(UINT8_VEU_VNCLIP_TEST_ID)     || defined(UINT16_VEU_VNCLIP_TEST_ID)      || defined(INT8_VEU_VNCLIP_TEST_ID)     || defined(INT16_VEU_VNCLIP_TEST_ID)       
            __kuiloong_ace_vsetcsr( 
                                    SCALAR_EN(1) | 
                                    WRITE_BACK(1) | 
                                    CLEAR_OB(1) | 
                                    MODE(mode) | 
                                    SHIFT(opt_shift) | 
                                    RESET(0), VEUCFG);
    #else
            __kuiloong_ace_vsetcsr( 
                                    SCALAR_EN(0) | 
                                    WRITE_BACK(1) | 
                                    CLEAR_OB(1) | 
                                    MODE(mode) | 
                                    SHIFT(opt_shift) | 
                                    RESET(0), VEUCFG);
    #endif


    #if defined(VTYPE_UINT8) || defined(VTYPE_INT8)
        __kuiloong_ace_vsetcsr(8*N, VEUVLEN);
    #elif defined(VTYPE_UINT16) || defined(VTYPE_INT16)
        __kuiloong_ace_vsetcsr(16*N, VEUVLEN);
    #endif
    ACENN_DEBUG("setting VEUVLEN");
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    ACENN_DEBUG("setting VEUMASK");
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    ACENN_DEBUG("setting VEUWADDR");
    ACENN_DEBUG("raddr1=0x%8x, raddr2=0x%8x, waddr=0x%8x",raddr1, raddr2, waddr);

    #if   defined(UINT8_VEU_VADD_TEST_ID)       || defined(UINT16_VEU_VADD_TEST_ID)        || defined(INT8_VEU_VADD_TEST_ID)       || defined(INT16_VEU_VADD_TEST_ID)         
        __kuiloong_ace_vadd(raddr1, raddr2);
    #elif defined(UINT8_VEU_VSUB_TEST_ID)       || defined(UINT16_VEU_VSUB_TEST_ID)        || defined(INT8_VEU_VSUB_TEST_ID)       || defined(INT16_VEU_VSUB_TEST_ID)         
        __kuiloong_ace_vsub(raddr1, raddr2);
    #elif defined(UINT8_VEU_VMIN_TEST_ID)       || defined(UINT16_VEU_VMIN_TEST_ID)        || defined(INT8_VEU_VMIN_TEST_ID)       || defined(INT16_VEU_VMIN_TEST_ID)         
        __kuiloong_ace_vmin(raddr1, raddr2);
    #elif defined(UINT8_VEU_VMAX_TEST_ID)       || defined(UINT16_VEU_VMAX_TEST_ID)        || defined(INT8_VEU_VMAX_TEST_ID)       || defined(INT16_VEU_VMAX_TEST_ID)         
        __kuiloong_ace_vmax(raddr1, raddr2);
    #elif defined(UINT8_VEU_VREDMIN_TEST_ID)    || defined(UINT16_VEU_VREDMIN_TEST_ID)     || defined(INT8_VEU_VREDMIN_TEST_ID)    || defined(INT16_VEU_VREDMIN_TEST_ID)      
        __kuiloong_ace_vredmin(raddr1);
    #elif defined(UINT8_VEU_VREDMAX_TEST_ID)    || defined(UINT16_VEU_VREDMAX_TEST_ID)     || defined(INT8_VEU_VREDMAX_TEST_ID)    || defined(INT16_VEU_VREDMAX_TEST_ID)      
        __kuiloong_ace_vredmax(raddr1);
    #elif defined(UINT8_VEU_VAND_TEST_ID)       || defined(UINT16_VEU_VAND_TEST_ID)        || defined(INT8_VEU_VAND_TEST_ID)       || defined(INT16_VEU_VAND_TEST_ID)         
        __kuiloong_ace_vand(raddr1, raddr2);
    #elif defined(UINT8_VEU_VOR_TEST_ID)        || defined(UINT16_VEU_VOR_TEST_ID)         || defined(INT8_VEU_VOR_TEST_ID)        || defined(INT16_VEU_VOR_TEST_ID)          
        __kuiloong_ace_vor(raddr1, raddr2);
    #elif defined(UINT8_VEU_VXOR_TEST_ID)       || defined(UINT16_VEU_VXOR_TEST_ID)        || defined(INT8_VEU_VXOR_TEST_ID)       || defined(INT16_VEU_VXOR_TEST_ID)         
        __kuiloong_ace_vxor(raddr1, raddr2);
    #elif defined(UINT8_VEU_VSLIDEUP_TEST_ID)   || defined(UINT16_VEU_VSLIDEUP_TEST_ID)    || defined(INT8_VEU_VSLIDEUP_TEST_ID)   || defined(INT16_VEU_VSLIDEUP_TEST_ID)     
        __kuiloong_ace_vslideup(slide_shift, raddr2);
    #elif defined(UINT8_VEU_VSLIDEDOWN_TEST_ID) || defined(UINT16_VEU_VSLIDEDOWN_TEST_ID)  || defined(INT8_VEU_VSLIDEDOWN_TEST_ID) || defined(INT16_VEU_VSLIDEDOWN_TEST_ID)   
        __kuiloong_ace_vslidedown(slide_shift, raddr2);
    #elif defined(UINT8_VEU_VMV_TEST_ID)        || defined(UINT16_VEU_VMV_TEST_ID)         || defined(INT8_VEU_VMV_TEST_ID)        || defined(INT16_VEU_VMV_TEST_ID)          
        __kuiloong_ace_vmv(raddr1);
    #elif defined(UINT8_VEU_VSSRL_TEST_ID)      || defined(UINT16_VEU_VSSRL_TEST_ID)       || defined(INT8_VEU_VSSRL_TEST_ID)      || defined(INT16_VEU_VSSRL_TEST_ID)        
        __kuiloong_ace_vssrl(slide_shift, raddr2);
    #elif defined(UINT8_VEU_VSSRA_TEST_ID)      || defined(UINT16_VEU_VSSRA_TEST_ID)       || defined(INT8_VEU_VSSRA_TEST_ID)      || defined(INT16_VEU_VSSRA_TEST_ID)        
        __kuiloong_ace_vssra(slide_shift, raddr2);
    #elif defined(UINT8_VEU_VNCLIP_TEST_ID)     || defined(UINT16_VEU_VNCLIP_TEST_ID)      || defined(INT8_VEU_VNCLIP_TEST_ID)     || defined(INT16_VEU_VNCLIP_TEST_ID)       
        __kuiloong_ace_vnclip(clip_param, raddr2);
    #elif defined(UINT8_VEU_VREDSUM_TEST_ID)    || defined(UINT16_VEU_VREDSUM_TEST_ID)     || defined(INT8_VEU_VREDSUM_TEST_ID)    || defined(INT16_VEU_VREDSUM_TEST_ID)      
        __kuiloong_ace_vredsum(raddr1);
    #elif defined(UINT8_VEU_VMUL_TEST_ID)       || defined(UINT16_VEU_VMUL_TEST_ID)        || defined(INT8_VEU_VMUL_TEST_ID)       || defined(INT16_VEU_VMUL_TEST_ID)
        __kuiloong_ace_vmul(raddr1, raddr2);
    #endif
    ACENN_DEBUG("veu fired");

    free(vector1);
    free(vector2);
    return output_vector;
}

#endif
