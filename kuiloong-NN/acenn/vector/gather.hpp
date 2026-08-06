#ifndef __VECTOR_GATHER_HPP__
#define __VECTOR_GATHER_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

static inline int gather_norm_dim(int x)
{
    return x > 0 ? x : 1;
}

int8_t* Gather(int8_t* input, int outer, int axis_dim, int inner, int8_t* indices, int indices_n)
{
    ACENN_DEBUG("Get in Gather");
    if (input == NULL) {
        return input;
    }

    int outer_n = gather_norm_dim(outer);
    int axis_n = gather_norm_dim(axis_dim);
    int inner_n = gather_norm_dim(inner);

    if (indices == NULL || indices_n <= 0) {
        ACENN_DEBUG("Gather invalid indices, returning input");
        return input;
    }

    uintptr_t out_size = (uintptr_t)outer_n * (uintptr_t)indices_n * (uintptr_t)inner_n;
    int8_t* out = (int8_t*)malloc(out_size * sizeof(int8_t));
    if (out == NULL) {
        ACENN_DEBUG_LITE("Gather malloc failed, bytes=%u", (uint32_t)out_size);
        return input;
    }

    for (int o = 0; o < outer_n; ++o) {
        int input_base = o * axis_n * inner_n;
        int out_base = o * indices_n * inner_n;
        for (int i = 0; i < indices_n; ++i) {
            int idx = (int)indices[i];
            if (idx < 0) {
                idx += axis_n;
            }
            for (int j = 0; j < inner_n; ++j) {
                int out_idx = out_base + i * inner_n + j;
                if (idx >= 0 && idx < axis_n) {
                    out[out_idx] = input[input_base + idx * inner_n + j];
                } else {
                    out[out_idx] = 0;
                }
            }
        }
    }

    return out;
}

int8_t* gather_trick(int8_t* input_block, int M, int K, int col)
{
    int8_t* output_vector = (int8_t*)malloc(K * sizeof(int8_t));
    if (output_vector == NULL) {
        return NULL;
    }

    uint32_t raddr = (uint32_t)(uintptr_t)(input_block + col * K);
    uint32_t waddr = (uint32_t)(uintptr_t)output_vector;
    __kuiloong_ace_vsetcsr(
                            SCALAR_EN(0) |
                            WRITE_BACK(1) |
                            CLEAR_OB(1) |
                            MODE(CFG_I8) |
                            SHIFT(0) |
                            RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8 * K, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);
    __kuiloong_ace_vmv(raddr);
    if (((uint32_t)input_block & 0xffff) > 0x8000) {
        free(input_block);
    }
    (void)M;
    return output_vector;
}

#endif
