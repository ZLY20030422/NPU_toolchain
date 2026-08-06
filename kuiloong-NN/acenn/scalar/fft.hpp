#ifndef __FFT_HPP__
#define __FFT_HPP__

#include <stdint.h>

// FFT配置
#define FFT_64_POINTS   64
#define FFT_128_POINTS  128
#define FFT_Q_FORMAT    7  // Q7格式: 1位符号 + 7位小数 (范围: -1.0 ~ 0.9921875)

// 复数结构体（定点数表示）
typedef struct {
    int16_t real;  // 实部 (Q7格式扩展到16位以避免溢出)
    int16_t imag;  // 虚部
} Complex_Q7;

// 位反转函数
static inline uint32_t bit_reverse(uint32_t x, uint32_t bits) {
    uint32_t result = 0;
    for (uint32_t i = 0; i < bits; i++) {
        result = (result << 1) | (x & 1);
        x >>= 1;
    }
    return result;
}

// 复数乘法 (Q7格式)
static inline Complex_Q7 complex_mult_q7(Complex_Q7 a, Complex_Q7 b) {
    Complex_Q7 result;
    // (a.real + j*a.imag) * (b.real + j*b.imag)
    // = (a.real*b.real - a.imag*b.imag) + j*(a.real*b.imag + a.imag*b.real)
    int32_t temp_real = ((int32_t)a.real * b.real - (int32_t)a.imag * b.imag) >> FFT_Q_FORMAT;
    int32_t temp_imag = ((int32_t)a.real * b.imag + (int32_t)a.imag * b.real) >> FFT_Q_FORMAT;
    
    // 饱和处理
    result.real = (temp_real > 32767) ? 32767 : ((temp_real < -32768) ? -32768 : temp_real);
    result.imag = (temp_imag > 32767) ? 32767 : ((temp_imag < -32768) ? -32768 : temp_imag);
    
    return result;
}

// 旋转因子表 (64点FFT) - W_N^k = e^(-j*2*pi*k/N)
// 预计算的cos和sin值，Q7格式 (乘以128)
static const int8_t twiddle_64_real[32] = {
    127, 127, 126, 125, 122, 118, 113, 107,  // 0-7
    100,  91,  82,  71,  60,  48,  36,  23,  // 8-15
      9,  -4, -18, -31, -43, -55, -66, -76,  // 16-23
    -85, -93,-100,-106,-111,-115,-118,-120   // 24-31
};

static const int8_t twiddle_64_imag[32] = {
      0, -12, -25, -37, -50, -62, -73, -84,  // 0-7
    -93,-102,-109,-116,-121,-125,-127,-127,  // 8-15
   -127,-125,-122,-118,-112,-105, -97, -88,  // 16-23
    -78, -67, -55, -43, -31, -18,  -6,   6   // 24-31
};

// 旋转因子表 (128点FFT)
static const int8_t twiddle_128_real[64] = {
    127, 127, 127, 127, 126, 126, 125, 124,  // 0-7
    122, 121, 118, 116, 113, 110, 107, 103,  // 8-15
    100,  96,  91,  87,  82,  77,  71,  66,  // 16-23
     60,  54,  48,  42,  36,  30,  23,  17,  // 24-31
      9,   3,  -4, -10, -18, -24, -31, -37,  // 32-39
    -43, -49, -55, -61, -66, -71, -76, -81,  // 40-47
    -85, -90, -93, -97,-100,-104,-106,-109,  // 48-55
   -111,-113,-115,-117,-118,-120,-121,-122   // 56-63
};

static const int8_t twiddle_128_imag[64] = {
      0,  -6, -12, -18, -25, -31, -37, -43,  // 0-7
    -50, -56, -62, -68, -73, -79, -84, -90,  // 8-15
    -93, -99,-102,-108,-109,-113,-116,-119,  // 16-23
   -121,-124,-125,-126,-127,-127,-127,-127,  // 24-31
   -127,-127,-125,-124,-122,-120,-118,-115,  // 32-39
   -112,-109,-105,-102, -97, -93, -88, -84,  // 40-47
    -78, -73, -67, -61, -55, -49, -43, -37,  // 48-55
    -31, -25, -18, -12,  -6,   0,   6,  12   // 56-63
};

// FFT实现 (static inline，避免链接冲突)
static inline void fft_64_q7(const int8_t* input_real, const int8_t* input_imag, 
                              Complex_Q7* output) {
    const uint32_t N = 64;
    const uint32_t log2N = 6;  // log2(64) = 6
    
    // 1. 位反转排序 - 手动展开避免memcpy
    uint32_t i, j;
    for (i = 0; i < N; i++) {
        j = bit_reverse(i, log2N);
        output[j].real = ((int16_t)input_real[i]) << FFT_Q_FORMAT;
        output[j].imag = ((int16_t)input_imag[i]) << FFT_Q_FORMAT;
    }
    
    // 2. Cooley-Tukey FFT迭代
    uint32_t stage, group, pair, butterfly_i, butterfly_j, k;
    uint32_t butterfly_span, butterfly_half, twiddle_step;
    Complex_Q7 twiddle, temp, temp_i;
    
    for (stage = 0; stage < log2N; stage++) {
        butterfly_span = 1 << (stage + 1);
        butterfly_half = 1 << stage;
        twiddle_step = 32 >> stage;
        
        for (group = 0; group < N; group += butterfly_span) {
            for (pair = 0; pair < butterfly_half; pair++) {
                butterfly_i = group + pair;
                butterfly_j = butterfly_i + butterfly_half;
                k = pair * twiddle_step;
                
                // 获取旋转因子 W_N^k
                twiddle.real = ((int16_t)twiddle_64_real[k]) << (FFT_Q_FORMAT - 7);
                twiddle.imag = ((int16_t)twiddle_64_imag[k]) << (FFT_Q_FORMAT - 7);
                
                // 蝶形运算: temp = output[j] * W
                temp = complex_mult_q7(output[butterfly_j], twiddle);
                
                // output[j] = output[i] - temp
                // output[i] = output[i] + temp
                temp_i = output[butterfly_i];
                output[butterfly_i].real = temp_i.real + temp.real;
                output[butterfly_i].imag = temp_i.imag + temp.imag;
                output[butterfly_j].real = temp_i.real - temp.real;
                output[butterfly_j].imag = temp_i.imag - temp.imag;
            }
        }
    }
}

static inline void fft_128_q7(const int8_t* input_real, const int8_t* input_imag, 
                               Complex_Q7* output) {
    const uint32_t N = 128;
    const uint32_t log2N = 7;  // log2(128) = 7
    
    // 1. 位反转排序
    for (uint32_t i = 0; i < N; i++) {
        uint32_t j = bit_reverse(i, log2N);
        output[j].real = (int16_t)input_real[i] << FFT_Q_FORMAT;
        output[j].imag = (int16_t)input_imag[i] << FFT_Q_FORMAT;
    }
    
    // 2. Cooley-Tukey FFT迭代
    for (uint32_t stage = 0; stage < log2N; stage++) {
        uint32_t butterfly_span = 1 << (stage + 1);
        uint32_t butterfly_half = 1 << stage;
        uint32_t twiddle_step = 64 >> stage;
        
        for (uint32_t group = 0; group < N; group += butterfly_span) {
            for (uint32_t pair = 0; pair < butterfly_half; pair++) {
                uint32_t i = group + pair;
                uint32_t j = i + butterfly_half;
                uint32_t k = pair * twiddle_step;
                
                // 获取旋转因子 W_N^k
                Complex_Q7 twiddle;
                twiddle.real = (int16_t)twiddle_128_real[k] << (FFT_Q_FORMAT - 7);
                twiddle.imag = (int16_t)twiddle_128_imag[k] << (FFT_Q_FORMAT - 7);
                
                // 蝶形运算
                Complex_Q7 temp = complex_mult_q7(output[j], twiddle);
                
                Complex_Q7 temp_i = output[i];
                output[i].real = temp_i.real + temp.real;
                output[i].imag = temp_i.imag + temp.imag;
                output[j].real = temp_i.real - temp.real;
                output[j].imag = temp_i.imag - temp.imag;
            }
        }
    }
}

#endif // __FFT_HPP__