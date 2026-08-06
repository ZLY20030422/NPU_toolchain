
#ifndef __VECTOR_MV_HPP__
#define __VECTOR_MV_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


bool vector_mv(int8_t *input_block, int8_t *output_block, int N)
{
    // 参考 Softmax8 的内存分配模式
    ACENN_DEBUG("Get in Vector MOVE")
    uint32_t raddr = (uint32_t)(uintptr_t)input_block;
    uint32_t waddr = (uint32_t)(uintptr_t)output_block;
    
    int total_elements = N;

	// 获取 VEU 状态
    kuiloong_ace_veu_wait_idle();

	__kuiloong_ace_vsetcsr( 
							SCALAR_EN(0) | 
							WRITE_BACK(1) | 
							CLEAR_OB(1) | 
							MODE(CFG_I8) | 
							SHIFT(0) | 
							RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8 * total_elements, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vmax(raddr, waddr);  // 与0比较取最大值实现ReLU

	// 等待移动完成
    kuiloong_ace_veu_wait_idle();

    return 1;
}



bool vector_mv_cache(uint32_t raddr, uint32_t waddr, int N)
{
    // 参考 Softmax8 的内存分配模式
    ACENN_DEBUG("Get in Vector MOVE")
    
    int total_elements = N;

	// 获取 VEU 状态
    kuiloong_ace_veu_wait_idle();

	__kuiloong_ace_vsetcsr( 
							SCALAR_EN(0) | 
							WRITE_BACK(1) | 
							CLEAR_OB(1) | 
							MODE(CFG_I8) | 
							SHIFT(0) | 
							RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8 * total_elements, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vmv(raddr);  // 与0比较取最大值实现ReLU

	// 等待移动完成
    kuiloong_ace_veu_wait_idle();

    return 1;
}

#endif
