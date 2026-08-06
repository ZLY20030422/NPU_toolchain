#ifndef __VECTOR_SOFTPLUS_HPP__
#define __VECTOR_SOFTPLUS_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

// Softplus LUT for the current quantization pipeline:
//   input real value  = q_in / 16
//   output real value = log(1 + exp(input))
//   output quantized  = round(output_real * 16)
// Input int8_t [-128, 127] is mapped to LUT index [0, 255] by index = x + 128.
const int8_t __attribute__((section(".heap_vars"))) softplus_lut_256[256] = {
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    0,    0,    0,    0,    0,    0,    0,  
       0,    1,    1,    1,    1,    1,    1,    1,  
       1,    1,    1,    1,    1,    1,    1,    1,  
       1,    1,    1,    2,    2,    2,    2,    2,  
       2,    2,    2,    2,    3,    3,    3,    3,  
       3,    3,    4,    4,    4,    4,    4,    5,  
       5,    5,    6,    6,    6,    7,    7,    7,  
       8,    8,    8,    9,    9,   10,   10,   11,  
      11,   12,   12,   13,   13,   14,   14,   15,  
      16,   16,   17,   18,   18,   19,   20,   20,  
      21,   22,   22,   23,   24,   25,   26,   26,  
      27,   28,   29,   30,   31,   31,   32,   33,  
      34,   35,   36,   37,   38,   39,   39,   40,  
      41,   42,   43,   44,   45,   46,   47,   48,  
      49,   50,   51,   52,   53,   54,   55,   56,  
      56,   57,   58,   59,   60,   61,   62,   63,  
      64,   65,   66,   67,   68,   69,   70,   71,  
      72,   73,   74,   75,   76,   77,   78,   79, 
      80,   81,   82,   83,   84,   85,   86,   87,  
      88,   89,   90,   91,   92,   93,   94,   95,  
      96,   97,   98,   99,  100,  101,  102,  103, 
     104,  105,  106,  107,  108,  109,  110,  111, 
     112,  113,  114,  115,  116,  117,  118,  119, 
     120,  121,  122,  123,  124,  125,  126,  127   
};

int8_t* Softplus8(int8_t *input_vector, int M, int N) {
    ACENN_DEBUG("Get in Softplus8");
    ACENN_DEBUG("VEU softplus8 START: M = %d, N = %d", M, N);

    int8_t *output_vector = (int8_t*)malloc(M * N * sizeof(int8_t));
    if (!output_vector) {
        ACENN_DEBUG_LITE("Softplus8: malloc failed");
        free(input_vector);
        return NULL;
    }

    for (int j = 0; j < M; ++j) {
        for (int i = 0; i < N; ++i) {
            uint8_t index = (uint8_t)((int16_t)input_vector[j * N + i] + 128);
            output_vector[j * N + i] = softplus_lut_256[index];
        }
    }

    free(input_vector);
    return output_vector;
}

#endif 
