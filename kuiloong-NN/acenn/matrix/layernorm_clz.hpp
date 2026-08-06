#ifndef __TRANSFORMER_LAYERNORM_CLZ_HPP__
#define __TRANSFORMER_LAYERNORM_CLZ_HPP__

/*
================================================================================
文件：layernorm_clz.hpp

用途：
  这是与当前量化脚本对齐的硬件侧 int8 no-affine LayerNorm 实现。

  当前目标模型中的 LayerNorm 被认为是“无 affine 参数”的归一化：

      float gamma = 1.0
      float beta  = 0.0

  因此硬件侧不再读取 per-channel gamma/beta 数组。

定点域解释：
  输入激活在量化脚本中通常被表示为：

      X_int = round(X_float * input_scale)

  no-affine LayerNorm 的数学输出为：

      Y_float = (X_float - mean) / std

  为了让输出仍然处于同一个 int8 激活尺度，硬件侧使用：

      out_scale = input_scale

  因此：

      Y_int ≈ Y_float * input_scale

当前 software ONNX 中模拟的流程：

      mean = trunc_toward_zero(sum(X) / D)
      var  = floor(sum((X - mean)^2) / D)
      var  = clip(var, 0, layernorm_max_var)
      通过 CLZ + rsqrt_lut_clz 近似 1/sqrt(var)
      A = clip_i8(floor(out_scale * inv_std / denom))
      B = clip_i8(-floor(mean * A / 2^shift))
      Temp = clip_i8(floor(X * A / 2^shift))
      Out  = clip_i8(Temp + B)

相比旧版 affine LayerNorm HPP：
  1. 删除 gamma/beta 输入需求。
  2. A 和 B 不再是 per-channel 参数，而是每一行一个标量。
  3. 因当前 VEU 路径仍使用 vector-vector vmul/vadd，所以把 A/B 标量广播填充到数组。
  4. var==0 时直接输出全 0 行，符合 no-affine beta=0 的情况。
  5. var 会先 clamp 到 max_var，默认 32767，以匹配当前量化脚本并避免后处理 int16 溢出。

【!!! 重要风险 / 需要硬件同事确认 !!!】
  [RISK-LN-1] 这不是通用 affine LayerNorm。
              如果未来模型中 LN 的 Scale/B 不再是 1/0，本实现不等价。

  [RISK-LN-2] out_scale 必须与量化脚本的 input_scale 一致，且应是 [0,127] 内整数。
              例如 input_scale=16，则调用 LayerNormInt8NoAffine(..., out_scale=16)。

  [RISK-LN-3] 标量除法使用 floor_div_pow2_i32() 尽量匹配 ONNX Div+Floor。
              但 VEU vmul 的 SHIFT 对负数乘积到底是算术右移、向 0 截断，还是其他规则，
              需要硬件侧确认，否则硬件结果可能与 software ONNX 不完全一致。

  [RISK-LN-4] 当前代码在 VEU vadd 前仍设置 SHIFT(shift)，这是沿用旧 HPP 的配置习惯。
              本实现假设 vadd 实际执行的是 Temp + B，不会再次右移。
              如果硬件 vadd 会受 SHIFT 影响，则必须修改 HPP 或同步修改 ONNX 模拟。

  [RISK-LN-5] 本文件内部 malloc output/A/B/temp。
              如果实际部署要求固定 SRAM 或禁止 malloc，应改为调用者提供 workspace。

  [RISK-LN-6] CLZ LUT 必须使用 clz_rsqrt_lut.hpp 中完全相同的表。
              不要用运行时公式重新生成，否则 rounding 细节可能与 ONNX 模拟不一致。
================================================================================

LayerNorm 流程图：

  X_int [L,D]
      |
      v
  对每一行求 sum
      |
      v
  mean = trunc(sum / D)
      |
      v
  diff = X - mean
      |
      v
  var = floor(sum(diff^2) / D)
      |
      v
  var = clamp(var, 0, max_var)
      |
      +---- var == 0 ----> 输出全 0 行
      |
      v
  CLZ(var) 得到 clz_shift 和 idx
      |
      v
  inv_std_scaled = rsqrt_lut_clz[idx]
      |
      v
  A = clip_i8(floor(out_scale * inv_std_scaled / denom))
      |
      v
  B = clip_i8(-floor(mean * A / 2^shift))
      |
      v
  Temp = clip_i8(floor(X * A / 2^shift))
      |
      v
  Out = clip_i8(Temp + B)
================================================================================
*/

#include <stdint.h>
#include <stdlib.h>

#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "clz_rsqrt_lut.hpp"


// 用纯 C 位运算实现 CLZ，避免依赖 zbb/clz 指令或编译器生成的查表代码。
// 这个函数返回 uint32_t 的前导 0 个数。
// x=0 时返回 32。
static inline int clz_u32(uint32_t x) {
    if (x == 0) return 32;

    int n = 0;
    if ((x & 0xFFFF0000u) == 0) { n += 16; x <<= 16; }
    if ((x & 0xFF000000u) == 0) { n +=  8; x <<=  8; }
    if ((x & 0xF0000000u) == 0) { n +=  4; x <<=  4; }
    if ((x & 0xC0000000u) == 0) { n +=  2; x <<=  2; }
    if ((x & 0x80000000u) == 0) { n +=  1; }

    return n;
}


// int32 -> int8 饱和裁剪。
static inline int8_t ln_clip_i8_from_i32(int32_t x) {
    if (x > 127) return (int8_t)127;
    if (x < -128) return (int8_t)-128;
    return (int8_t)x;
}


// 将长度为 len 的 int8 数组全部填成 value。
// 当前用于把 row-wise A/B 标量广播成 vector，供 VEU vector-vector 指令使用。
static inline void ln_fill_i8(int8_t* dst, int len, int8_t value) {
    for (int i = 0; i < len; ++i) {
        dst[i] = value;
    }
}


// 计算 floor(x / 2^shift)，支持负数。
// 为什么不用 x/(1<<shift)：C 语言负数除法向 0 截断，不匹配 ONNX Div+Floor。
// 为什么不用 x>>shift：大多数目标上算术右移等价 floor，但 C/C++ 对 signed right shift 是实现相关。
// 因此这里把期望行为写死。
static inline int32_t ln_floor_div_pow2_i32(int32_t x, int shift) {
    if (shift <= 0) {
        // shift=0 不变；shift<0 表示反向左移。
        return (shift == 0) ? x : (x << (-shift));
    }

    uint32_t denom = (uint32_t)1u << shift;
    if (x >= 0) {
        return (int32_t)((uint32_t)x >> shift);
    }

    // 负数 floor 除法。
    // 例：floor(-3/2)=-2，而 C 的 -3/2=-1。
    uint32_t ax = (uint32_t)(-x);
    uint32_t q = (ax + denom - 1u) >> shift;
    return -(int32_t)q;
}


// no-affine int8 LayerNorm 主函数。
// X: 输入 int8 矩阵，形状 [L, D_model]。
// L: 行数，例如 token 数。
// D_model: 每行长度，例如 hidden size。
// out_scale: no-affine LN 的输出定点尺度，通常等于 input_scale。
// shift: X*A 后右移位数，默认 7，即除以 128。
// max_var: var 查表前的上限，必须与量化脚本 --layernorm_max_var 一致。
static inline int8_t* LayerNormInt8NoAffine(
    int8_t* X,
    int L,
    int D_model,
    int out_scale = 16,
    int shift = 7,
    uint32_t max_var = 32767u
) {
    if (!X || L <= 0 || D_model <= 0) {
        return nullptr;
    }

    if (out_scale < 0 || out_scale > 127) {
        // out_scale 被当成正的 int8 gamma_int 使用，不能超过 int8 正范围。
        return nullptr;
    }

    // 输出与临时数组。
    // output: 最终输出 [L,D_model]。
    // A/B: 每一行实际是标量，但为适配 VEU vector-vector 指令，填充为长度 D_model 的向量。
    // temp: 保存 Temp = floor(X*A/2^shift)。
    int8_t* output = (int8_t*)malloc(L * D_model * sizeof(int8_t));
    int8_t* A = (int8_t*)malloc(D_model * sizeof(int8_t));
    int8_t* B = (int8_t*)malloc(D_model * sizeof(int8_t));
    int8_t* temp = (int8_t*)malloc(D_model * sizeof(int8_t));

    if (!output || !A || !B || !temp) {
        if (output) free(output);
        if (A) free(A);
        if (B) free(B);
        if (temp) free(temp);
        return nullptr;
    }

    // 开始前等待 VEU 空闲。
    kuiloong_ace_veu_wait_idle();

    for (int i = 0; i < L; ++i) {
        int8_t* row_ptr = X + i * D_model;
        int8_t* out_ptr = output + i * D_model;

        // ------------------------------------------------------------------
        // Step 1: 计算 mean
        // ------------------------------------------------------------------
        // sum 是 int32，避免 D_model 累加时溢出。
        // mean 使用 C 整数除法，向 0 截断。
        // 当前 ONNX 模拟中 mean_div 后 Cast 到 int64，再 Cast 回 float，也近似该行为。
        int32_t sum = 0;
        for (int j = 0; j < D_model; ++j) {
            sum += row_ptr[j];
        }
        int32_t mean = sum / D_model;

        // ------------------------------------------------------------------
        // Step 2: 计算 int8 域方差 var
        // ------------------------------------------------------------------
        // diff = X - mean
        // var = floor(sum(diff^2) / D_model)
        uint32_t sum_sq_diff = 0;
        for (int j = 0; j < D_model; ++j) {
            int32_t diff = (int32_t)row_ptr[j] - mean;
            sum_sq_diff += (uint32_t)(diff * diff);
        }
        uint32_t var_int8 = sum_sq_diff / (uint32_t)D_model;

        // 与 ONNX software 图保持一致：var 查 LUT 前先 clip 到 max_var。
        uint32_t var_for_lut = var_int8;
        if (max_var > 0u && var_for_lut > max_var) {
            var_for_lut = max_var;
        }

        // var=0 表示整行所有值相同。
        // no-affine beta=0，因此输出应为全 0。
        if (var_for_lut == 0u) {
            ln_fill_i8(out_ptr, D_model, (int8_t)0);
            continue;
        }

        // ------------------------------------------------------------------
        // Step 3: 通过 CLZ + LUT 近似 1/sqrt(var)
        // ------------------------------------------------------------------
        // k = floor(log2(var))。
        int k = 31 - clz_u32(var_for_lut);

        // clz_shift 用于把 var 归一化到 LUT 有效索引范围 [64,255]。
        int clz_shift = (k - 6) >> 1;

        // idx 是归一化后的 var mantissa。
        uint32_t idx = (clz_shift >= 0)
                     ? (var_for_lut >> (clz_shift * 2))
                     : (var_for_lut << ((-clz_shift) * 2));

        if (idx > 255u) idx = 255u;

        // LUT 表值约等于 round(2048 / sqrt(idx))。
        uint16_t inv_std_scaled = rsqrt_lut_clz[idx];

        // 表值放大了 2^11，因此 out_shift 从 11 开始。
        int out_shift = 11 + clz_shift;

        // 因后续 X*A 会再右移 shift，所以这里先补偿 shift。
        int out_shift_hw = out_shift - shift;

        // A = floor(out_scale * inv_std_scaled / 2^out_shift_hw)
        // 若 out_shift_hw<0，则等价为左移。
        int32_t a_val_32;
        if (out_shift_hw >= 0) {
            a_val_32 = ln_floor_div_pow2_i32(
                (int32_t)out_scale * (int32_t)inv_std_scaled,
                out_shift_hw
            );
        } else {
            a_val_32 = ((int32_t)out_scale * (int32_t)inv_std_scaled) << (-out_shift_hw);
        }

        int8_t A_scalar = ln_clip_i8_from_i32(a_val_32);

        // B = beta - floor(mean * A / 2^shift)
        // no-affine beta=0，因此 B = -floor(mean*A/2^shift)。
        int32_t mu_A_scaled = ln_floor_div_pow2_i32((int32_t)mean * (int32_t)A_scalar, shift);
        int8_t B_scalar = ln_clip_i8_from_i32(-mu_A_scaled);

        // 将 A/B 标量广播成长度 D_model 的向量。
        ln_fill_i8(A, D_model, A_scalar);
        ln_fill_i8(B, D_model, B_scalar);

        // ------------------------------------------------------------------
        // Step 4: Temp = floor(X * A / 2^shift)
        // ------------------------------------------------------------------
        // 当前使用 VEU vmul，A 是已经广播好的向量。
        // 【!!! RISK-LN-3 !!!】请确认 VEU vmul 的 SHIFT 对负数乘积是否等价于 floor/arithmetic shift。
        uint32_t raddr_x = (uint32_t)(uintptr_t)row_ptr;
        uint32_t raddr_a = (uint32_t)(uintptr_t)A;
        uint32_t waddr_temp = (uint32_t)(uintptr_t)temp;

        __kuiloong_ace_vsetcsr(
            SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
            MODE(CFG_I8) | SHIFT(shift) | RESET(0),
            VEUCFG
        );
        __kuiloong_ace_vsetcsr(8 * D_model, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr_temp, VEUWADDR);
        __kuiloong_ace_vmul(raddr_x, raddr_a);
        kuiloong_ace_veu_wait_idle();

        // ------------------------------------------------------------------
        // Step 5: Out = clip_i8(Temp + B)
        // ------------------------------------------------------------------
        // 【!!! RISK-LN-4 !!!】这里假设 VEU vadd 不会因为 VEUCFG 中的 SHIFT(shift) 再做右移。
        // 如果硬件 vadd 会应用 SHIFT，则该结果会比 ONNX 模拟小很多。
        uint32_t raddr_temp = (uint32_t)(uintptr_t)temp;
        uint32_t raddr_b = (uint32_t)(uintptr_t)B;
        uint32_t waddr_out = (uint32_t)(uintptr_t)out_ptr;

        __kuiloong_ace_vsetcsr(
            SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
            MODE(CFG_I8) | SHIFT(shift) | RESET(0),
            VEUCFG
        );
        __kuiloong_ace_vsetcsr(8 * D_model, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr_out, VEUWADDR);
        __kuiloong_ace_vadd(raddr_temp, raddr_b);
        kuiloong_ace_veu_wait_idle();
    }

    free(A);
    free(B);
    free(temp);

    return output;
}


// 旧接口兼容封装。
// 注意：该封装会忽略 gamma/beta，并默认 out_scale=16、max_var=32767。
// 如果 input_scale 不是 16，请不要用这个 wrapper，应直接调用 LayerNormInt8NoAffine()。
static inline int8_t* LayerNormInt8(
    int8_t* X,
    int8_t* gamma,
    int8_t* beta,
    int L,
    int D_model,
    int shift = 7
) {
    (void)gamma;
    (void)beta;
    return LayerNormInt8NoAffine(X, L, D_model, 16, shift, 32767u);
}

#endif // __TRANSFORMER_LAYERNORM_CLZ_HPP__
