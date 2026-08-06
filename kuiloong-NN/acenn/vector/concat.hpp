
#ifndef __VECTOR_CONCAT_HPP__
#define __VECTOR_CONCAT_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"



static inline int concat_positive_dim(int dim)
{
    return dim > 0 ? dim : 1;
}

static inline int concat_align16(int value)
{
    return ((value + 15) / 16) * 16;
}

static inline int concat_numel(int n, int c, int h, int w)
{
    return concat_positive_dim(n) * concat_positive_dim(c) * concat_positive_dim(h) * concat_positive_dim(w);
}

static inline int concat_runtime_bytes(int n, int c, int h, int w)
{
    int rows = concat_positive_dim(n) * concat_positive_dim(c) * concat_positive_dim(h);
    int cols = concat_positive_dim(w);
    return concat_align16(rows) * concat_align16(cols);
}

static inline void concat_copy_i8(int8_t *dst, const int8_t *src, int bytes)
{
    for (int i = 0; i < bytes; ++i) {
        dst[i] = src[i];
    }
}

int8_t* concat2(int8_t *input_block1, int n1, int c1, int h1, int w1,
                int8_t *input_block2, int n2, int c2, int h2, int w2)
{
    int input1_bytes = concat_numel(n1, c1, h1, w1);
    int input2_bytes = concat_numel(n2, c2, h2, w2);
    int rows1 = concat_positive_dim(n1) * concat_positive_dim(c1) * concat_positive_dim(h1);
    int rows2 = concat_positive_dim(n2) * concat_positive_dim(c2) * concat_positive_dim(h2);
    int output_bytes = input1_bytes + input2_bytes;

    if (rows1 == rows2) {
        output_bytes = concat_runtime_bytes(n1, c1, h1, concat_positive_dim(w1) + concat_positive_dim(w2));
    } else {
        output_bytes = concat_align16(output_bytes);
    }

    ACENN_DEBUG("Get in concat2");
    ACENN_DEBUG("Concat2 input bytes: %d + %d, malloc bytes: %d", input1_bytes, input2_bytes, output_bytes);

    int8_t *output_vector = (int8_t*)malloc(output_bytes * sizeof(int8_t));
    if (output_vector == NULL) {
        ACENN_DEBUG_LITE("Concat2 malloc failed, bytes=%d", output_bytes);
        return NULL;
    }

    concat_copy_i8(output_vector, input_block1, input1_bytes);
    concat_copy_i8(output_vector + input1_bytes, input_block2, input2_bytes);

    free(input_block1);
    free(input_block2);

    return output_vector;
}


int8_t* concat3_mmoe(int8_t *input_block1, int8_t *input_block2, int8_t *input_block3)
{
    int8_t *output_vector = (int8_t*)malloc(3*32 * sizeof(int8_t));
    uint32_t raddr1 = (uint32_t)(uintptr_t)(input_block1);
    uint32_t raddr2 = (uint32_t)(uintptr_t)(input_block2);
    uint32_t raddr3 = (uint32_t)(uintptr_t)(input_block3);
    uint32_t waddr1 = (uint32_t)(uintptr_t)output_vector;
    uint32_t waddr2 = (uint32_t)(uintptr_t)output_vector + 32;
    uint32_t waddr3 = (uint32_t)(uintptr_t)output_vector + 64;

    kuiloong_ace_veu_wait_idle();

	__kuiloong_ace_vsetcsr( 
							SCALAR_EN(0) | 
							WRITE_BACK(1) | 
							CLEAR_OB(1) | 
							MODE(CFG_I8) | 
							SHIFT(0) | 
							RESET(0), VEUCFG);
	__kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);

    kuiloong_ace_veu_wait_idle();
	__kuiloong_ace_vsetcsr(waddr1, VEUWADDR);
	__kuiloong_ace_vsetcsr(8*32, VEUVLEN);
	__kuiloong_ace_vmv(raddr1);

    kuiloong_ace_veu_wait_idle();
	__kuiloong_ace_vsetcsr(waddr2, VEUWADDR);
	__kuiloong_ace_vsetcsr(8*32, VEUVLEN);
	__kuiloong_ace_vmv(raddr2);

    kuiloong_ace_veu_wait_idle();
	__kuiloong_ace_vsetcsr(waddr3, VEUWADDR);
	__kuiloong_ace_vsetcsr(8*32, VEUVLEN);
	__kuiloong_ace_vmv(raddr3);
    kuiloong_ace_veu_wait_idle();

	return output_vector;
}

#endif
