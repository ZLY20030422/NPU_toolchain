#ifndef __BASELEARNING_MAX_POOL_HPP__
#define __BASELEARNING_MAX_POOL_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

#include "transpose.hpp"

int8_t *MaxPooling1d_k2s2(int8_t *input_blockA, int channels, int length)
{
    ACENN_DEBUG("Get in MaxPooling1d_k2s2");

    if (input_blockA == NULL || channels <= 0 || length < 2) {
        ACENN_DEBUG("MaxPooling1d_k2s2 skip: invalid input or shape");
        return NULL;
    }

    const int out_length = length / 2;
    int8_t *output = (int8_t *)malloc(channels * out_length * sizeof(int8_t));
    if (output == NULL) {
        ACENN_DEBUG_LITE("MaxPooling1d_k2s2 malloc failed, bytes=%d", channels * out_length);
        return NULL;
    }

    for (int c = 0; c < channels; ++c) {
        const int8_t *in = input_blockA + c * length;
        int8_t *out = output + c * out_length;
        int ol = 0;
        for (; ol + 3 < out_length; ol += 4) {
            out[0] = (in[0] > in[1]) ? in[0] : in[1];
            out[1] = (in[2] > in[3]) ? in[2] : in[3];
            out[2] = (in[4] > in[5]) ? in[4] : in[5];
            out[3] = (in[6] > in[7]) ? in[6] : in[7];
            in += 8;
            out += 4;
        }
        for (; ol < out_length; ++ol) {
            const int8_t a = *in++;
            const int8_t b = *in++;
            *out++ = (a > b) ? a : b;
        }
    }

    return output;
}

int8_t *MaxPooling_2x2(int8_t *input_blockA, int C, int M, int K)
{
    ACENN_DEBUG("Get in MaxPooling");

    if (input_blockA == NULL || C <= 0 || M < 2 || K < 2) {
        ACENN_DEBUG("MaxPooling_2x2 skip: invalid input or shape");
        return NULL;
    }

    int8_t *block_div2 = (int8_t *)malloc(M * K / 2 * sizeof(int8_t));
    if (block_div2 == NULL) {
        ACENN_DEBUG_LITE("MaxPooling_2x2 malloc failed: block_div2 bytes=%d", M * K / 2);
        return NULL;
    }

    kuiloong_ace_veu_wait_idle();

    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) |
            WRITE_BACK(1) |
            CLEAR_OB(1) |
            MODE(CFG_I8) |
            SHIFT(0) |
            RESET(0),
        VEUCFG);

    for (int i = 0; i < M; i += 2) {
        kuiloong_ace_veu_wait_idle();

        const uint32_t raddr1 = (uint32_t)(uintptr_t)(input_blockA + i * K);
        const uint32_t raddr2 = (uint32_t)(uintptr_t)(input_blockA + i * K + K);
        const uint32_t waddr = (uint32_t)(uintptr_t)(block_div2 + (i / 2) * K);
        __kuiloong_ace_vsetcsr(8 * K, VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
        __kuiloong_ace_vmax(raddr1, raddr2);
    }

    int8_t *output_T = (int8_t *)malloc(M * K / 4 * sizeof(int8_t));
    if (output_T == NULL) {
        ACENN_DEBUG_LITE("MaxPooling_2x2 malloc failed: output_T bytes=%d", M * K / 4);
        free(block_div2);
        return NULL;
    }

    int8_t *block_div2_T = Transpose(block_div2, C, M / 2, K);
    free(block_div2);
    if (block_div2_T == NULL) {
        ACENN_DEBUG("MaxPooling_2x2 transpose failed: block_div2_T");
        free(output_T);
        return NULL;
    }

    for (int i = 0; i < K; i += 2) {
        kuiloong_ace_veu_wait_idle();

        const uint32_t raddr1 = (uint32_t)(uintptr_t)(block_div2_T + i * (M / 2));
        const uint32_t raddr2 = (uint32_t)(uintptr_t)(block_div2_T + i * (M / 2) + (M / 2));
        const uint32_t waddr = (uint32_t)(uintptr_t)(output_T + (i / 2) * (M / 2));
        __kuiloong_ace_vsetcsr(8 * (M / 2), VEUVLEN);
        __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
        __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
        __kuiloong_ace_vmax(raddr1, raddr2);
    }

    free(block_div2_T);
    int8_t *output = Transpose(output_T, C, M / 2, K / 2);
    free(output_T);
    if (output == NULL) {
        ACENN_DEBUG("MaxPooling_2x2 transpose failed: output");
        return NULL;
    }

    return output;
}

#endif
