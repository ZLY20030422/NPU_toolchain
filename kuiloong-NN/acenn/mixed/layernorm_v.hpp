#ifndef __TRANSFORMER_LAYERNORM_V_HPP__
#define __TRANSFORMER_LAYERNORM__VHPP__

#include "stdint.h"
#include "stdlib/printf.hpp"
#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "stdlib/malloc.hpp"

static inline int8_t* LayerNorm(
    int8_t*       X,
    int8_t*       gamma,
    int8_t*       beta,
    int           L,
    int           D_model
   
) {
    if (!X || !gamma || !beta) {
        if (X) free(X);
        return nullptr;
    }

    // 2. 分配内存
    int8_t* output = (int8_t*)malloc(L * D_model * sizeof(int8_t));
    if (!output) return nullptr;

    // A, B, Temp 向量
    int8_t* A = (int8_t*)malloc(D_model * sizeof(int8_t));
    int8_t* B = (int8_t*)malloc(D_model * sizeof(int8_t));
    int8_t* temp = (int8_t*)malloc(D_model * sizeof(int8_t));
    
    // 均值累加器 
    int32_t* sum_ptr = (int32_t*)malloc(sizeof(int32_t));

    if (!A || !B || !temp || !sum_ptr) {
        if (output) free(output);
        if (A) free(A);
        if (B) free(B);
        if (temp) free(temp);
        if (sum_ptr) free(sum_ptr);
        return nullptr;
    }

    // 常量定义
    
    const int veu_shift_cfg = 5;  

    kuiloong_ace_veu_wait_idle();

    for (int i = 0; i < L; ++i) {
        int8_t* row_ptr = (int8_t*)(X + i * D_model);

        // --- Step 1: VEU 计算 Mean 
        *sum_ptr = 0; // CPU 初始化
       

        uint32_t waddr_sum = (uint32_t)(uintptr_t)sum_ptr;
        uint32_t raddr_x = (uint32_t)(uintptr_t)row_ptr;

        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(0) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(0) |
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * D_model, VEUVLEN); 
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK); 
        __kuiloong_ace_vsetcsr(waddr_sum, VEUWADDR);
        __kuiloong_ace_vredsum(raddr_x); 

        kuiloong_ace_veu_wait_idle();
        
     
        int32_t mean = (*sum_ptr) / D_model;

        // --- Step 2: CPU 计算 Variance, A, B ---
        // 注意：VecVar 的 int8 square 方法对于这里的输入数据范围必然溢出，
        // 因此这里稳妥起见保持 CPU 准确计算。
        uint32_t sum_sq_diff = 0;
        for (int j = 0; j < D_model; ++j) {
            int32_t diff = (int32_t)row_ptr[j] - mean;
            sum_sq_diff += diff * diff;
        }
        uint32_t var = sum_sq_diff / D_model;
        
        // Sqrt
        uint32_t std_val = 0;
        if (var > 0) {
            uint32_t s = var;
            uint32_t v = (s + 1) / 2;
            while (v < s) {
                s = v;
                v = (var / s + s) / 2;
            }
            std_val = s;
        }
        if (std_val == 0) std_val = 1;

        // 计算 A, B
        for (int j = 0; j < D_model; ++j) {
            // A = (gamma / std) * 128
            int32_t a_scaled = ((int32_t)gamma[j] << veu_shift_cfg) / (int32_t)std_val;
            
            // 饱和
            if (a_scaled > 127) a_scaled = 127;
            else if (a_scaled < -128) a_scaled = -128;
            A[j] = (int8_t)a_scaled;

            // B = beta - mean * A 
            int32_t mean_part = (mean * a_scaled);
             mean_part = (mean_part) >> veu_shift_cfg;
            int32_t b_val = (int32_t)beta[j] - mean_part;
            
            if (b_val > 127) b_val = 127;
            else if (b_val < -128) b_val = -128;
            B[j] = (int8_t)b_val;
        }
        
       // printf_("Row %d: Mean=%d, Var=%d, Std=%d, A[0]=%d, B[0]=%d\n", i, mean, var, std_val, A[0], B[0]);
       

        // --- Step 3: VEU 计算 X * A ---
        uint32_t raddr_a = (uint32_t)(uintptr_t)A;       
        uint32_t waddr_temp = (uint32_t)(uintptr_t)temp; 

        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(0) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(veu_shift_cfg) | // >> 7
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * D_model, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr_temp, VEUWADDR);
        __kuiloong_ace_vmul(raddr_x, raddr_a); // input * A

        kuiloong_ace_veu_wait_idle();
      
        // --- Step 4: VEU 计算 Temp + B ---
        uint32_t raddr_temp = (uint32_t)(uintptr_t)temp; 
        uint32_t raddr_b = (uint32_t)(uintptr_t)B;       
        int8_t* out_ptr = (int8_t*)(output + i * D_model);
        uint32_t waddr_out = (uint32_t)(uintptr_t)out_ptr; 
        
        kuiloong_ace_veu_wait_idle();
        __kuiloong_ace_vsetcsr(
                                SCALAR_EN(0) |
                                WRITE_BACK(1) |
                                CLEAR_OB(1) |
                                MODE(CFG_I8) |
                                SHIFT(0) | // 0
                                RESET(0), VEUCFG);
        __kuiloong_ace_vsetcsr(8 * D_model, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr_out, VEUWADDR);
        __kuiloong_ace_vadd(raddr_temp, raddr_b); 
        
        kuiloong_ace_veu_wait_idle();
    }

    free(sum_ptr);
    free(A);
    free(B);
    free(temp);

    return output;
}

#endif