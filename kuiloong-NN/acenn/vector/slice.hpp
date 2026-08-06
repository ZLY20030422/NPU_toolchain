#ifndef __VECTOR_SLICE_HPP__
#define __VECTOR_SLICE_HPP__

#include "stdint.h"
#include "common/common.hpp"

static inline int slice_norm_dim(int x)
{
    return x > 0 ? x : 1;
}

static inline int slice_clamp_bound(int value, int dim)
{
    if (value < 0) {
        value += dim;
    }
    if (value < 0) {
        return 0;
    }
    if (value > dim) {
        return dim;
    }
    return value;
}

int8_t* Slice(int8_t* input, int D0, int D1, int D2, int D3,
              int8_t* starts, int starts_n, int8_t* ends, int ends_n,
              int8_t* axes, int axes_n, int8_t* steps, int steps_n)
{
    ACENN_DEBUG("Get in Slice");
    if (input == NULL) {
        return input;
    }
    (void)axes;
    (void)axes_n;

    int outer = slice_norm_dim(D0);
    int axis_dim = slice_norm_dim(D1);
    int inner = slice_norm_dim(D2) * slice_norm_dim(D3);
    int start = (starts != NULL && starts_n > 0) ? (int)starts[0] : 0;
    int end = (ends != NULL && ends_n > 0) ? (int)ends[0] : axis_dim;
    int step = (steps != NULL && steps_n > 0) ? (int)steps[0] : 1;

    if (step <= 0) {
        ACENN_DEBUG("Slice unsupported non-positive step=%d", step);
        return input;
    }

    start = slice_clamp_bound(start, axis_dim);
    end = slice_clamp_bound(end, axis_dim);

    int out_axis = 0;
    if (end > start) {
        out_axis = (end - start + step - 1) / step;
    }

    uintptr_t out_size = (uintptr_t)outer * (uintptr_t)out_axis * (uintptr_t)inner;
    int8_t* out = (int8_t*)malloc(out_size * sizeof(int8_t));
    if (out == NULL) {
        ACENN_DEBUG_LITE("Slice malloc failed, bytes=%u", (uint32_t)out_size);
        return input;
    }

    for (int o = 0; o < outer; ++o) {
        int input_base = o * axis_dim * inner;
        int out_base = o * out_axis * inner;
        for (int i = 0; i < out_axis; ++i) {
            int src_axis = start + i * step;
            for (int j = 0; j < inner; ++j) {
                out[out_base + i * inner + j] = input[input_base + src_axis * inner + j];
            }
        }
    }

    return out;
}

#endif
