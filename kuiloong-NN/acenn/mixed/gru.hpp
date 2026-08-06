#ifndef __KUILOONG_GRU_CELL_INT8_HW_HPP__
#define __KUILOONG_GRU_CELL_INT8_HW_HPP__

#include "stdint.h"
#include "gru/fc16x16_out.hpp" 
#include "gru/matmul16_out.hpp"
#include "gru/vec_out.hpp"
#include "gru/activation_lut_out.hpp"

// 外部打印函数
extern void print_matrix(const char* title, int8_t* data, int rows, int cols);

// =================================================================
// GRU 16x16算子
// =================================================================
// 参数与维度介绍
// (1) 输入/输出状态
//    - x_t    : int8_t*，当前时刻输入，逻辑形状 [M, input_dim]
//    - h_prev : int8_t*，上一时刻隐藏状态，逻辑形状 [M, hidden_dim]
//    - h_new  : int8_t*，当前时刻输出隐藏状态，逻辑形状 [M, hidden_dim]
//
// (2) GRU 三组权重与偏置（z/r/h 三个门）
//    - W_z/W_r/W_h : int8_t*，输入侧权重，逻辑形状 [input_dim, hidden_dim]
//    - U_z/U_r/U_h : int8_t*，隐藏态侧权重，逻辑形状 [hidden_dim, hidden_dim]
//    - b_z/b_r/b_h : int16_t*，每个门的偏置，逻辑长度 [hidden_dim]
//
// (3) 标量配置
//    - M          : batch/时间并行维度（行数）
//    - input_dim  : 输入特征维度（K）
//    - hidden_dim : 隐藏状态维度（N）
//    - cutbit     : SAU 矩阵乘加后的右移截断位数，用于定点缩放/防溢出
//
// (4) 工作空间（Zero-Malloc 关键）
//    - workspace  : 外部预分配的 int8 连续内存池，函数内部仅做切片，不做 malloc/free
//    - 本函数内部切出 13 个中间缓冲区，每块大小为 M * hidden_dim 字节
//    - 最小建议容量：13 * M * hidden_dim 字节（不含额外对齐冗余）
//

void GRU_16x16(
    int8_t* x_t, int8_t* h_prev, int8_t* h_new,
    int8_t* W_z, int8_t* U_z, int16_t* b_z,
    int8_t* W_r, int8_t* U_r, int16_t* b_r,
    int8_t* W_h, int8_t* U_h, int16_t* b_h,
    int M, int input_dim, int hidden_dim, int cutbit,
    int8_t* workspace // 从外部传进来的预分配内存池
) {
    int N_total = M * hidden_dim; 

    // 指针偏移分配
    int8_t* z_wx       = workspace + 0 * N_total;
    int8_t* z_uh       = workspace + 1 * N_total;
    int8_t* z_raw      = workspace + 2 * N_total;
    int8_t* z_act      = workspace + 3 * N_total;
    
    int8_t* r_wx       = workspace + 4 * N_total;
    int8_t* r_uh       = workspace + 5 * N_total;
    int8_t* r_raw      = workspace + 6 * N_total;
    int8_t* r_act      = workspace + 7 * N_total;
    
    int8_t* h_reset    = workspace + 8 * N_total;
    int8_t* hc_wx      = workspace + 9 * N_total;
    int8_t* hc_uh      = workspace + 10 * N_total;
    int8_t* h_cand_raw = workspace + 11 * N_total;
    int8_t* h_cand     = workspace + 12 * N_total;

    // ==========================================================
    // 111:计算更新门 z
    //
    // ==========================================================

    // SAU: W_z * x_t + b_z
    Fc_16_out(x_t, W_z, b_z, z_wx, M, input_dim, hidden_dim, cutbit);
    print_matrix("1. z_wx (SAU: W_z * x_t + b_z)", z_wx, M, hidden_dim);

    // SAU: U_z * h_prev
    Matmul_16x16_out(h_prev, U_z, z_uh, M, hidden_dim, hidden_dim, cutbit);
    print_matrix("2. z_uh (SAU: U_z * h_prev)", z_uh, M, hidden_dim);

    // VEU: z_wx + z_uh
    VecAdd_1d_out(z_wx, z_uh, z_raw, N_total);
    print_matrix("3. z_raw (VEU: z_wx + z_uh)", z_raw, M, hidden_dim);

    // LUT: Sigmoid 激活 [0~127]
    Sigmoid_Fast_out(z_raw, z_act, N_total); 
    print_matrix("4. z_act (LUT: Sigmoid 激活 [0~127])", z_act, M, hidden_dim);

    // ==========================================================
    // 222: 重置门 r
    // ==========================================================
    // SAU: W_r * x_t + b_r 
    Fc_16_out(x_t, W_r, b_r, r_wx, M, input_dim, hidden_dim, cutbit);
    print_matrix("5. r_wx (SAU: W_r * x_t + b_r)", r_wx, M, hidden_dim);

    // SAU: U_r * h_prev
    Matmul_16x16_out(h_prev, U_r, r_uh, M, hidden_dim, hidden_dim, cutbit);
    print_matrix("6. r_uh (SAU: U_r * h_prev)", r_uh, M, hidden_dim);

    VecAdd_1d_out(r_wx, r_uh, r_raw, N_total);
    print_matrix("7. r_raw (VEU: r_wx + r_uh)", r_raw, M, hidden_dim);

    // LUT: Sigmoid 激活 [0~127]    
    Sigmoid_Fast_out(r_raw, r_act, N_total);
    print_matrix("8. r_act (LUT: Sigmoid 激活 [0~127])", r_act, M, hidden_dim);

    // ==========================================================
    // 四舍五入：CPU 进行 +64 补偿
    // ==========================================================
    for(int i = 0; i < N_total; i++) {
        int16_t mul = (int16_t)r_act[i] * (int16_t)h_prev[i];
        h_reset[i] = (int8_t)((mul + 64) >> 7); 
    }
    print_matrix("9. h_reset (VEU/CPU: r_act ⊙ h_prev + 64 精度保护)", h_reset, M, hidden_dim);

    // ==========================================================
    // 333: 候选隐藏状态 h_cand
    // ==========================================================
    // SAU: W_h * x_t + b_h
    Fc_16_out(x_t, W_h, b_h, hc_wx, M, input_dim, hidden_dim, cutbit);
    print_matrix("10. hc_wx (SAU: W_h * x_t + b_h)", hc_wx, M, hidden_dim);

    // SAU: U_h * h_reset   
    Matmul_16x16_out(h_reset, U_h, hc_uh, M, hidden_dim, hidden_dim, cutbit);
    print_matrix("11. hc_uh (SAU: U_h * h_reset)", hc_uh, M, hidden_dim);

    // VEU: hc_wx + hc_uh
    VecAdd_1d_out(hc_wx, hc_uh, h_cand_raw, N_total);
    print_matrix("12. h_cand_raw (VEU: hc_wx + hc_uh)", h_cand_raw, M, hidden_dim);

    // LUT: Tanh 激活 [-128~127]    
    Tanh_Fast_out(h_cand_raw, h_cand, N_total);
    print_matrix("13. h_cand (LUT: Tanh 激活 [-128~127])", h_cand, M, hidden_dim);

    // ==========================================================
    // 444: 最终状态融合 h_new
    // ==========================================================
    // VEU: h_new = (1 - z_act) ⊙ h_prev + z_act ⊙ h_cand
    for(int i = 0; i < N_total; i++) {
        int16_t part1 = (int16_t)(127 - z_act[i]) * (int16_t)h_prev[i];
        int16_t part2 = (int16_t)z_act[i] * (int16_t)h_cand[i];
        h_new[i] = (int8_t)((part1 + part2 + 64) >> 7); 
    }
    
}
#endif
