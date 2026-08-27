#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

// The matrix implementation is compiled with the project wrapper.
int8_t *Gemm_i8(int8_t *input_blockA, int8_t *input_blockB,
                int16_t *input_bias, int M, int K, int N, int16_t cutbit);

static const int kMatrixSize = 16;
static int8_t expected[kMatrixSize * kMatrixSize];
// SAU reads the int16 bias vector as two 16-byte SRAM bursts.
static int16_t bias_data[kMatrixSize] __attribute__((aligned(16))) = {0};

static int8_t saturate_i8(int value)
{
    if (value > 127) {
        return 127;
    }
    if (value < -128) {
        return -128;
    }
    return (int8_t)value;
}

void main()
{
    const int M = kMatrixSize;
    const int K = kMatrixSize;
    const int N = kMatrixSize;
    const int16_t cutbit = 0;

    malloc_initial();
    printf_("SAU 16x16 MatMul minimal test start\n");

    int8_t *matrix_a = (int8_t *)malloc(M * K);
    int8_t *matrix_b = (int8_t *)malloc(K * N);
    if (matrix_a == 0 || matrix_b == 0) {
        printf_("MATMUL16 FAIL: input allocation failed\n");
        if (matrix_a != 0) {
            free(matrix_a);
        }
        if (matrix_b != 0) {
            free(matrix_b);
        }
        finish_npu();
        return;
    }

    // A is all ones and B is all twos. This input is invariant under the
    // accelerator's lane ordering, so every output element must equal 32.
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k) {
            matrix_a[m * K + k] = 1;
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            matrix_b[k * N + n] = 2;
        }
    }

    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            int sum = bias_data[n];
            for (int k = 0; k < K; ++k) {
                sum += matrix_a[m * K + k] * matrix_b[k * N + n];
            }
            expected[m * N + n] = saturate_i8(sum);
        }
    }

    int8_t *result = Gemm_i8(matrix_a, matrix_b, bias_data, M, K, N, cutbit);
    kuiloong_ace_sau_wait_idle();

    int failures = 0;
    if (result == 0) {
        failures = 1;
        printf_("MATMUL16 FAIL: Gemm_i8 returned null\n");
    } else {
        for (int index = 0; index < M * N; ++index) {
            if (result[index] != expected[index]) {
                if (failures < 8) {
                    printf_("MATMUL16 mismatch: index=%d expected=%d actual=%d\n",
                            index, expected[index], result[index]);
                }
                ++failures;
            }
        }
    }

    if (failures == 0) {
        printf_("MATMUL16 PASS: flow=1 row0=[%d, %d, %d, ..., %d]\n",
                result[0], result[1], result[2], result[15]);
    } else {
        printf_("MATMUL16 FAIL: %d mismatches\n", failures);
    }

    if (result != 0) {
        free(result);
    }
    // Gemm_i8 takes ownership of matrix_a. The caller still owns matrix_b.
    free(matrix_b);
    finish_npu();
}
