#ifndef __VECTOR_SOFTMAX_OUT_HPP__
#define __VECTOR_SOFTMAX_OUT_HPP__

/*
================================================================================
文件：vector_softmax_out.hpp

用途：
  这是与当前量化脚本中 HPP-style Softmax 路径对齐的硬件侧 Softmax 实现。
  当前量化脚本在 software ONNX 中不是保留原始浮点 Softmax，而是将其展开为：

      score_acc
        -> Div(softmax_input_div)        // softmax_input_div 必须是 2 的幂，硬件侧可用右移实现
        -> Floor                         // 注意负数时是向 -∞ 取整，不是 C 语言默认向 0 截断
        -> Clip(-128, 127)               // 得到 int8 softmax logits
        -> ReduceMax                     // 每一行减最大值，提升数值稳定性
        -> shifted = x - max             // shifted <= 0
        -> adjusted = clamp(shifted << diff_scale_shift, -255, 0)
        -> index = adjusted + 255        // 映射到 LUT 索引 [0,255]
        -> exp = piecewise_exp_lut_32[index]
        -> row_sum = sum(exp)
        -> out = floor((exp * 127 + floor(row_sum / 2)) / row_sum)
        -> Clip(0, 127)

  Softmax 输出不是 float 概率，而是 q0.7 风格的整数概率：

      0    表示约 0
      127  表示约 1

  因此后续 context MatMul 的尺度为：

      context_acc = softmax_q127 @ V_int

  会多出一个 127 的比例。当前量化脚本会在这个 MatMul 后插入：

      Div(127) -> Floor -> Clip(-128,127)

  对应本文件中的 SoftmaxContextPostDiv127_i32_to_i8()。

与旧版 Softmax HPP 的主要变化：
  1. 新增 input_div_shift，用于表达 softmax_input_div = 2^input_div_shift。
     这对应量化脚本中的：

         softmax_input_div = nearest_power_of_two(input_scale^2 / softmax_lut_scale)

     默认 softmax_lut_scale=32。例如 input_scale=16 时：

         input_scale^2 / 32 = 256 / 32 = 8
         input_div_shift = log2(8) = 3

  2. 保留 diff_scale_shift，用于在减 row max 后继续左移差值：

         adjusted = clamp((x - max) << diff_scale_shift, -255, 0)

     这个参数会让 Softmax 更尖锐，但也可能导致大量值被 clamp 到 -255。

  3. 新增 Q/K 缩放辅助函数：

         AttentionScaleReciprocalPow2_i8()

     用于实现 attention 里的 0.5 缩放：

         原始浮点：Mul(x, 0.5)
         当前量化脚本改写：Div(2) -> Floor -> Clip
         硬件侧对应：右移 1 位并 clip 到 int8

  4. 新增 Softmax 后 context 除 127 的辅助函数：

         SoftmaxContextPostDiv127_i32_to_i8()

【!!! 重要风险 / 需要硬件同事确认 !!!】
  [RISK-SM-1] 如果调用 Softmax8_out_runtime(int8_t*)，则 input_vector 必须已经完成：
              floor(score_acc / 2^input_div_shift) -> clip_i8。
              也就是说，int8 输入版本不会再使用 input_div_shift。

  [RISK-SM-2] 如果输入是 QK MatMul 的 int16/int32 累加结果，建议调用：
              Softmax8_out_acc16_runtime() 或 Softmax8_out_acc32_runtime()。
              它们会在函数内部执行 pre-div/floor/clip。

  [RISK-SM-3] Softmax 后 context 的 /127 不是 2 的幂移位。
              如果硬件最终无法精确除以 127，而改用乘倒数近似或移位近似，
              那么 software ONNX 也必须同步修改为同一近似，否则验证结果会不一致。

  [RISK-SM-4] 负数除法必须匹配 ONNX 的 Div + Floor。
              C 语言普通整数除法是向 0 截断，负数时与 Floor 不一致。
              因此本文件使用 sm_floor_div_pow2_i32() / sm_floor_div_i32() 显式模拟 Floor。

  [RISK-SM-5] LUT A/B 当前数值完全相同，lut_id 暂时不会影响结果；保留 lut_id 是为了兼容
              mscratch 选择机制和未来可能出现的多 LUT 版本。

  [RISK-SM-6] acc16/acc32 输入版本当前在 CPU 循环里做 pre-div/floor/clip 和 max。
              对当前 actor attention 的 N=4 这类小维度通常可以接受。
              如果未来 N 很大，建议硬件侧增加向量化预处理与 vredmax。
================================================================================

Softmax 主流程图：

  QK score accumulator
          |
          v
  floor(score / 2^input_div_shift)
          |
          v
  clip to int8 [-128,127]
          |
          v
  row_max = max(row)
          |
          v
  shifted = x - row_max          // <= 0
          |
          v
  adjusted = clamp(shifted << diff_scale_shift, -255, 0)
          |
          v
  index = adjusted + 255         // [0,255]
          |
          v
  exp = LUT[index]               // [1,127]
          |
          v
  row_sum = sum(exp)
          |
          v
  out = floor((exp*127 + row_sum/2) / row_sum)
          |
          v
  softmax_q127 in [0,127]

Context 后处理流程图：

  context_acc = softmax_q127 @ V_int
          |
          v
  floor(context_acc / 127)
          |
          v
  clip to int8 [-128,127]
================================================================================
*/

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


// 读取 RISC-V mscratch 寄存器的最低位，用于选择 LUT A 或 LUT B。
// 当前 A/B 表完全一致，所以 lut_id 暂时不会影响数值。
// 保留这个接口是为了兼容旧代码和未来多 LUT 版本。
static inline uint32_t get_mscratch_4lut() {
    uint32_t val;
    __asm__ __volatile__(
        "csrr %0, mscratch"
        : "=r" (val)
        :
        : "memory"
    );
    return val & 0x1u;
}


// 分段指数近似 LUT。
// 索引 index = adjusted + 255，其中 adjusted ∈ [-255,0]。
// 表值范围大致为 [1,127]，用于近似 exp(x - max)。
// 注意：这里不是最终 softmax 概率，还要继续除以 row_sum 归一化。
const int8_t __attribute__((section(".heap_vars"))) piecewise_exp_lut_32_a[256] = {
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6,
    6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9,
    10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14,
    14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 20,
    21, 21, 22, 23, 23, 24, 25, 26, 27, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 45,
    46, 47, 49, 50, 52, 54, 55, 57, 59, 61, 63, 64, 67,
    69, 71, 73, 75, 78, 80, 83, 85, 88, 91, 94, 97, 100,
    103, 106, 109, 113, 116, 120, 124, 127
};

typedef struct SoftmaxRuntimeConfig {
    // diff_scale_shift：减去 row max 后额外左移的位数。
    // adjusted = clamp((x - max) << diff_scale_shift, -255, 0)
    // 默认 0。越大 softmax 越尖锐，但也越容易被 clamp 到 -255。
    int diff_scale_shift;

    // lut_id：保留 runtime 配置字段；当前仅使用一张 LUT，因此不改变结果。
    int lut_id;

    // input_div_shift：softmax_input_div 的 log2。
    // 只对 acc16/acc32 输入函数有效。
    // 例如 input_scale=16 时，量化脚本 auto 规则得到 input_div=8，故 input_div_shift=3。
    // int8 输入版本 Softmax8_out_runtime() 假设调用前已经做完这个预处理，所以忽略该字段。
    int input_div_shift;
} SoftmaxRuntimeConfig;


// 保留 lut_id 参数以兼容 runtime config；当前仅使用一张 LUT。
static inline const int8_t* select_softmax_lut(int lut_id) {
    (void)lut_id;
    return piecewise_exp_lut_32_a;
}


// 将 int32 裁剪到 int8 范围 [-128,127]。
static inline int8_t sm_clip_i8_from_i32(int32_t x) {
    if (x > 127) return (int8_t)127;
    if (x < -128) return (int8_t)-128;
    return (int8_t)x;
}


// 将 int32 裁剪到 softmax 输出范围 [0,127]，仍用 int8_t 存储。
static inline int8_t sm_clip_u7_from_i32_to_i8(int32_t x) {
    if (x > 127) return (int8_t)127;
    if (x < 0) return (int8_t)0;
    return (int8_t)x;
}


// 计算 floor(x / 2^shift)，包括负数。
// 这是为了匹配 ONNX software 图里的 Div + Floor。
// 如果直接使用 C 的 x / (1 << shift)，负数会向 0 截断，不等价。
static inline int32_t sm_floor_div_pow2_i32(int32_t x, int shift) {
    if (shift <= 0) {
        // shift=0 表示不除；shift<0 表示反向左移。
        return (shift == 0) ? x : (x << (-shift));
    }

    uint32_t denom = (uint32_t)1u << shift;
    if (x >= 0) {
        return (int32_t)((uint32_t)x >> shift);
    }

    // 对负数执行向 -∞ 取整。
    // 例：floor(-3/2)=-2，而 C 的 -3/2=-1。
    uint32_t ax = (uint32_t)(-x);
    uint32_t q = (ax + denom - 1u) >> shift;
    return -(int32_t)q;
}


// 计算 floor(x / d)，包括负数。
// 用于 /127 后处理，因为 127 不是 2 的幂，不能直接右移。
static inline int32_t sm_floor_div_i32(int32_t x, int32_t d) {
    if (d <= 0) {
        return 0;
    }
    int32_t q = x / d;   // C 默认向 0 截断
    int32_t r = x % d;
    if ((r != 0) && ((x < 0) != (d < 0))) {
        q -= 1;          // 修正为向 -∞ 取整
    }
    return q;
}


// 计算 floor(log2(x))，要求 x>0。
// 当前文件中保留该函数，方便未来需要根据 scale 推导 shift。
static inline int sm_floor_log2_u32(uint32_t x) {
    int k = -1;
    while (x != 0u) {
        x >>= 1;
        ++k;
    }
    return k;
}


// 根据 input_scale 自动计算 input_div_shift。
// 它对应量化脚本的自动规则：
//   softmax_input_div = nearest_power_of_two(input_scale^2 / softmax_lut_scale)
// 但这里不用浮点，而是在 [2^min_div_shift, 2^max_div_shift] 中搜索误差最小的 2 的幂。
static inline int softmax_auto_input_div_shift_from_scale(
    int input_scale,
    int softmax_lut_scale = 32,
    int min_div_shift = 0,
    int max_div_shift = 10
) {
    if (input_scale <= 0 || softmax_lut_scale <= 0) {
        return min_div_shift;
    }

    uint64_t numerator = (uint64_t)input_scale * (uint64_t)input_scale;
    uint64_t denominator = (uint64_t)softmax_lut_scale;

    int best_k = min_div_shift;
    uint64_t best_err = (uint64_t)(-1);

    for (int k = min_div_shift; k <= max_div_shift; ++k) {
        uint64_t div_value = (uint64_t)1u << k;
        uint64_t scaled = div_value * denominator;
        uint64_t err = (scaled > numerator) ? (scaled - numerator) : (numerator - scaled);
        if (err < best_err) {
            best_err = err;
            best_k = k;
        }
    }

    return best_k;
}


// 对 shifted = x - max 做额外左移并裁剪到 [-255,0]。
// shifted 理论上 <= 0；若因为异常输入导致 >0，这里也会被夹到 0。
static inline int16_t clamp_softmax_shifted(int16_t shifted, int diff_scale_shift) {
    int32_t adjusted = shifted;
    if (diff_scale_shift > 0) {
        int shift = diff_scale_shift > 7 ? 7 : diff_scale_shift;
        adjusted <<= shift;
    }

    if (adjusted < -255) return -255;
    if (adjusted > 0) return 0;
    return (int16_t)adjusted;
}


// Q/K attention scale 辅助函数。
// 当前量化脚本会把 attention 中的 Mul(x,0.5) 改写为：
//   Div(2) -> Floor -> Clip
// 该函数执行相同逻辑：
//   output[i] = clip_i8(floor(input[i] / 2^shift))
// 对于 0.5，shift=1。
// input 和 output 可以是同一块内存。
static inline void AttentionScaleReciprocalPow2_i8(
    const int8_t* input,
    int8_t* output,
    int len,
    int shift
) {
    if (!input || !output || len <= 0) return;

    for (int i = 0; i < len; ++i) {
        int32_t v = sm_floor_div_pow2_i32((int32_t)input[i], shift);
        output[i] = sm_clip_i8_from_i32(v);
    }
}


// 将 QK score 累加值预处理成 Softmax LUT 所需的 int8 logits：
//   acc -> floor(acc / 2^input_div_shift) -> clip_i8
static inline int8_t SoftmaxPreprocessAccToI8(int32_t acc, int input_div_shift) {
    int32_t v = sm_floor_div_pow2_i32(acc, input_div_shift);
    return sm_clip_i8_from_i32(v);
}


// 【汇报重点：整数 Softmax 的三阶段】
// 逐行求最大值 -> LUT 近似 exp -> 除以 row_sum 得到 q0.7 概率。
// 减去最大值既避免指数范围溢出，也把 LUT 输入固定映射到 [-255,0]；
// exp_buf 只保存当前行，因此 workspace 只需 M+N，而不是 M*N。
// 核心 Softmax：输入已经是 int8 logits。
// input_vector:  [M,N]，每行做一次 softmax。
// output_vector: [M,N]，输出 q0.7 概率，范围 [0,127]。
// workspace 至少 M+N 字节：
//   max_val[M]：每行最大值
//   exp_buf[N]：当前行 LUT exp 临时缓存，可逐行复用
void Softmax8_out_runtime(
    int8_t *input_vector,
    int M,
    int N,
    int8_t* output_vector,
    int8_t* workspace,
    const SoftmaxRuntimeConfig* config
) {
    if (!input_vector || !output_vector || !workspace || M <= 0 || N <= 0) {
        return;
    }

    int8_t *max_val = workspace;
    uint8_t *exp_buf = (uint8_t*)(workspace + M);

    const int diff_scale_shift = config ? config->diff_scale_shift : 0;
    const int lut_id = config ? config->lut_id : (int)get_mscratch_4lut();
    const int8_t* lut = select_softmax_lut(lut_id);

    // 注意：此函数忽略 input_div_shift。
    // 调用者必须保证 input_vector 已经是 pre-div/floor/clip 后的 int8 logits。

    // Step 1: 求每一行最大值 max_val[j]。
    // N<16 时直接 CPU 循环；N>=16 时使用 VEU redmax。
    if (N < 16) {
        for (int j = 0; j < M; ++j) {
            max_val[j] = input_vector[j * N];
            for (int i = 1; i < N; ++i) {
                if (input_vector[j * N + i] > max_val[j]) {
                    max_val[j] = input_vector[j * N + i];
                }
            }
        }
    } else {
        __kuiloong_ace_vsetcsr(
            SCALAR_EN(0) | WRITE_BACK(1) | CLEAR_OB(1) |
            MODE(CFG_I8) | SHIFT(0) | RESET(0),
            VEUCFG
        );
        __kuiloong_ace_vsetcsr(8 * N, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

        for (int j = 0; j < M; ++j) {
            uint32_t raddr = (uint32_t)(uintptr_t)(input_vector + j * N);
            uint32_t waddr = (uint32_t)(uintptr_t)(max_val + j);
            __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
            __kuiloong_ace_vredmax(raddr);
            kuiloong_ace_veu_wait_idle();
        }
    }

    // Step 2: 对每一行执行 LUT exp 和 row_sum。
    for (int j = 0; j < M; ++j) {
        uint32_t row_sum = 0;

        for (int i = 0; i < N; ++i) {
            // shifted = x_i - max(row)，理论上 <= 0。
            int16_t shifted = (int16_t)input_vector[j * N + i] - (int16_t)max_val[j];

            // 可选左移并裁剪到 [-255,0]。
            int16_t adjusted = clamp_softmax_shifted(shifted, diff_scale_shift);

            // LUT 索引映射：[-255,0] -> [0,255]。
            uint8_t index = (uint8_t)(adjusted + 255);

            // 查表得到 exp 近似值。
            uint8_t exp_val = (uint8_t)lut[index];

            exp_buf[i] = exp_val;
            row_sum += exp_val;
        }

        // 理论上 row_sum 不会为 0，因为 LUT 最小值为 1。
        // 这里保留保护逻辑，避免异常表或异常输入导致除 0。
        if (row_sum == 0) {
            row_sum = 1;
        }

        // Step 3: row-wise 归一化。
        // out = round(exp * 127 / row_sum)
        // 用 + (row_sum >> 1) 实现 round-to-nearest。各元素独立取整，
        // 因此一行输出之和允许在 127 附近有少量量化误差，并非必须严格等于 127。
        for (int i = 0; i < N; ++i) {
            uint32_t numerator = (uint32_t)exp_buf[i] * 127u + (row_sum >> 1);
            output_vector[j * N + i] = (int8_t)(numerator / row_sum);
        }
    }
}


// 旧接口兼容封装：不使用 diff shift，LUT 由 mscratch 选择。
void Softmax8_out(
    int8_t *input_vector,
    int M,
    int N,
    int8_t* output_vector,
    int8_t* workspace
) {
    SoftmaxRuntimeConfig cfg;
    cfg.diff_scale_shift = 0;
    cfg.lut_id = (int)get_mscratch_4lut();
    cfg.input_div_shift = 0;
    Softmax8_out_runtime(input_vector, M, N, output_vector, workspace, &cfg);
}


// int32 accumulator 输入版本。
// 适用于 QK MatMul 输出为 int32 score_acc 的情况。
// 函数内部会执行：
//   score_acc -> floor(score_acc / 2^input_div_shift) -> clip_i8
// 然后再执行与 Softmax8_out_runtime 相同的 max/LUT/row_sum/归一化。
void Softmax8_out_acc32_runtime(
    int32_t *input_acc,
    int M,
    int N,
    int8_t* output_vector,
    int8_t* workspace,
    const SoftmaxRuntimeConfig* config
) {
    if (!input_acc || !output_vector || !workspace || M <= 0 || N <= 0) {
        return;
    }

    int8_t *max_val = workspace;
    uint8_t *exp_buf = (uint8_t*)(workspace + M);

    const int diff_scale_shift = config ? config->diff_scale_shift : 0;
    const int lut_id = config ? config->lut_id : (int)get_mscratch_4lut();
    const int input_div_shift = config ? config->input_div_shift : 0;
    const int8_t* lut = select_softmax_lut(lut_id);

    // Step 1: 先对每个 acc 做 pre-div/floor/clip，再求 row max。
    for (int j = 0; j < M; ++j) {
        int8_t row_max = SoftmaxPreprocessAccToI8(input_acc[j * N], input_div_shift);
        for (int i = 1; i < N; ++i) {
            int8_t cur = SoftmaxPreprocessAccToI8(input_acc[j * N + i], input_div_shift);
            if (cur > row_max) row_max = cur;
        }
        max_val[j] = row_max;
    }

    // Step 2/3: 查表、累加、归一化。
    for (int j = 0; j < M; ++j) {
        uint32_t row_sum = 0;

        for (int i = 0; i < N; ++i) {
            int8_t cur = SoftmaxPreprocessAccToI8(input_acc[j * N + i], input_div_shift);
            int16_t shifted = (int16_t)cur - (int16_t)max_val[j];
            int16_t adjusted = clamp_softmax_shifted(shifted, diff_scale_shift);
            uint8_t index = (uint8_t)(adjusted + 255);
            uint8_t exp_val = (uint8_t)lut[index];

            exp_buf[i] = exp_val;
            row_sum += exp_val;
        }

        if (row_sum == 0) {
            row_sum = 1;
        }

        for (int i = 0; i < N; ++i) {
            uint32_t numerator = (uint32_t)exp_buf[i] * 127u + (row_sum >> 1);
            output_vector[j * N + i] = (int8_t)(numerator / row_sum);
        }
    }
}


// int16 accumulator 输入版本。
// 仅当 QK score MatMul 的累加结果确实是 int16 时使用。
void Softmax8_out_acc16_runtime(
    int16_t *input_acc,
    int M,
    int N,
    int8_t* output_vector,
    int8_t* workspace,
    const SoftmaxRuntimeConfig* config
) {
    if (!input_acc || !output_vector || !workspace || M <= 0 || N <= 0) {
        return;
    }

    int8_t *max_val = workspace;
    uint8_t *exp_buf = (uint8_t*)(workspace + M);

    const int diff_scale_shift = config ? config->diff_scale_shift : 0;
    const int lut_id = config ? config->lut_id : (int)get_mscratch_4lut();
    const int input_div_shift = config ? config->input_div_shift : 0;
    const int8_t* lut = select_softmax_lut(lut_id);

    for (int j = 0; j < M; ++j) {
        int8_t row_max = SoftmaxPreprocessAccToI8((int32_t)input_acc[j * N], input_div_shift);
        for (int i = 1; i < N; ++i) {
            int8_t cur = SoftmaxPreprocessAccToI8((int32_t)input_acc[j * N + i], input_div_shift);
            if (cur > row_max) row_max = cur;
        }
        max_val[j] = row_max;
    }

    for (int j = 0; j < M; ++j) {
        uint32_t row_sum = 0;

        for (int i = 0; i < N; ++i) {
            int8_t cur = SoftmaxPreprocessAccToI8((int32_t)input_acc[j * N + i], input_div_shift);
            int16_t shifted = (int16_t)cur - (int16_t)max_val[j];
            int16_t adjusted = clamp_softmax_shifted(shifted, diff_scale_shift);
            uint8_t index = (uint8_t)(adjusted + 255);
            uint8_t exp_val = (uint8_t)lut[index];

            exp_buf[i] = exp_val;
            row_sum += exp_val;
        }

        if (row_sum == 0) {
            row_sum = 1;
        }

        for (int i = 0; i < N; ++i) {
            uint32_t numerator = (uint32_t)exp_buf[i] * 127u + (row_sum >> 1);
            output_vector[j * N + i] = (int8_t)(numerator / row_sum);
        }
    }
}


// Softmax 后 context MatMul 的 /127 后处理。
// 对应 software ONNX 中：
//   Div127 -> Floor -> Clip
// 输入 context_acc 一般来自：
//   softmax_q127 @ V_int
// 输出恢复到普通 int8 激活域。
static inline int8_t SoftmaxContextDiv127Clip_i8(int32_t acc) {
    int32_t q = sm_floor_div_i32(acc, 127);
    return sm_clip_i8_from_i32(q);
}


void SoftmaxContextPostDiv127_i32_to_i8(
    const int32_t* context_acc,
    int8_t* context_out,
    int len
) {
    if (!context_acc || !context_out || len <= 0) return;

    for (int i = 0; i < len; ++i) {
        context_out[i] = SoftmaxContextDiv127Clip_i8(context_acc[i]);
    }
}

#endif // __VECTOR_SOFTMAX_OUT_HPP__
