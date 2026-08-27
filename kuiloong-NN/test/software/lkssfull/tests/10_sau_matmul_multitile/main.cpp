#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

// The matrix implementation is compiled with the project wrapper.
int8_t *Gemm_i8(int8_t *input_blockA, int8_t *input_blockB,
                int16_t *input_bias, int M, int K, int N, int16_t cutbit);

static const int kRows = 32;
static const int kDepth = 16;
static const int kCols = 32;
static int8_t expected[kRows * kCols];
// N=32 requires two 16-element bias blocks, each read as 16-byte bursts.
static int16_t bias_data[kCols] __attribute__((aligned(16))) = {0};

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
    const int M = kRows;
    const int K = kDepth;
    const int N = kCols;
    const int16_t cutbit = 0;

    malloc_initial();
    printf_("SAU MatMul M/N multi-tile test start\n");

    int8_t *matrix_a = (int8_t *)malloc(M * K);
    int8_t *matrix_b = (int8_t *)malloc(K * N);
    if (matrix_a == 0 || matrix_b == 0) {
        printf_("MATMUL_MULTI_TILE FAIL: input allocation failed\n");
        if (matrix_a != 0) {
            free(matrix_a);
        }
        if (matrix_b != 0) {
            free(matrix_b);
        }
        finish_npu();
        return;
    }

    // Each A row selects one B row. The second 16-row tile uses gain=2,
    // which makes incorrect M-tile addressing visible in the output.
    for (int m = 0; m < M; ++m) {
        const int selected_k = m % K;
        const int gain = (m < 16) ? 1 : 2;
        for (int k = 0; k < K; ++k) {
            matrix_a[m * K + k] = (k == selected_k) ? gain : 0;
        }
    }
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            matrix_b[k * N + n] = (int8_t)(((k * N + n) % 127) - 63);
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
        printf_("MATMUL_MULTI_TILE FAIL: Gemm_i8 returned null\n");
    } else {
        for (int index = 0; index < M * N; ++index) {
            if (result[index] != expected[index]) {
                if (failures < 8) {
                    printf_("MATMUL_MULTI_TILE mismatch: row=%d col=%d expected=%d actual=%d\n",
                            index / N, index % N, expected[index], result[index]);
                }
                ++failures;
            }
        }
    }

    if (failures == 0) {
        printf_("MATMUL_MULTI_TILE PASS: tiles=4 flow=1 row0=[%d, %d, %d] row16=[%d, %d, %d]\n",
                result[0], result[16], result[31],
                result[16 * N], result[16 * N + 16], result[16 * N + 31]);
    } else {
        printf_("MATMUL_MULTI_TILE FAIL: %d mismatches\n", failures);
    }

    if (result != 0) {
        free(result);
    }
    // Gemm_i8 takes ownership of matrix_a. The caller still owns matrix_b.
    free(matrix_b);
    finish_npu();
}
