#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

// The matrix implementation is compiled with the project wrapper.
// B uses the logical [N, K] layout expected by Gemm_i8_unpadded.
int8_t *Gemm_i8_unpadded(int8_t *input_blockA, int8_t *input_blockB,
                         int16_t *input_bias, int M, int K, int N,
                         int16_t cutbit);

static const int kRows = 32;
static const int kDepth = 64;
static const int kCols = 32;
static const int kUnit = 16;
static const int kFlows = kDepth / kUnit;

static int8_t expected[kRows * kCols];
static int16_t bias_data[kCols] __attribute__((aligned(16)));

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

static int a_gain(int row, int flow)
{
    static const int8_t first_tile_gains[kFlows] = {1, 2, -1, 1};
    static const int8_t second_tile_gains[kFlows] = {-2, 1, 2, -1};
    return (row < kUnit) ? first_tile_gains[flow] : second_tile_gains[flow];
}

static int8_t b_value(int col, int depth)
{
    return (int8_t)(((col * 7 + depth * 5) % 31) - 15);
}

void main()
{
    const int M = kRows;
    const int K = kDepth;
    const int N = kCols;
    const int16_t cutbit = 0;

    malloc_initial();
    printf_("MatMul 32x64x32 formal test start\n");

    int8_t *matrix_a = (int8_t *)malloc(M * K);
    int8_t *matrix_b_nk = (int8_t *)malloc(N * K);
    if (matrix_a == 0 || matrix_b_nk == 0) {
        printf_("MATMUL_32X64X32 FAIL: input allocation failed\n");
        if (matrix_a != 0) {
            free(matrix_a);
        }
        if (matrix_b_nk != 0) {
            free(matrix_b_nk);
        }
        finish_npu();
        return;
    }

    for (int row = 0; row < M; ++row) {
        for (int depth = 0; depth < K; ++depth) {
            matrix_a[row * K + depth] = 0;
        }
        const int lane = row % kUnit;
        for (int flow = 0; flow < kFlows; ++flow) {
            matrix_a[row * K + flow * kUnit + lane] =
                (int8_t)a_gain(row, flow);
        }
    }

    for (int col = 0; col < N; ++col) {
        bias_data[col] = (int16_t)((col % 5) - 2);
        for (int depth = 0; depth < K; ++depth) {
            matrix_b_nk[col * K + depth] = b_value(col, depth);
        }
    }

    // A has one non-zero lane in each 16-element flow. Computing the four
    // known contributions is mathematically identical to the full dot product
    // and keeps the instruction-level Python simulation reasonably short.
    for (int row = 0; row < M; ++row) {
        const int lane = row % kUnit;
        for (int col = 0; col < N; ++col) {
            int sum = bias_data[col];
            for (int flow = 0; flow < kFlows; ++flow) {
                const int depth = flow * kUnit + lane;
                sum += a_gain(row, flow) * b_value(col, depth);
            }
            expected[row * N + col] = saturate_i8(sum);
        }
    }

    int8_t *result = Gemm_i8_unpadded(matrix_a, matrix_b_nk, bias_data,
                                      M, K, N, cutbit);
    kuiloong_ace_sau_wait_idle();

    int failures = 0;
    if (result == 0) {
        failures = 1;
        printf_("MATMUL_32X64X32 FAIL: Gemm_i8_unpadded returned null\n");
    } else {
        for (int index = 0; index < M * N; ++index) {
            if (result[index] != expected[index]) {
                if (failures < 8) {
                    printf_("MATMUL_32X64X32 mismatch: row=%d col=%d expected=%d actual=%d\n",
                            index / N, index % N, expected[index], result[index]);
                }
                ++failures;
            }
        }
    }

    if (failures == 0) {
        printf_("MATMUL_32X64X32 PASS: mismatch=0 checked=%d tiles=4 flows=4 row0=[%d, %d, %d] row16=[%d, %d, %d]\n",
                M * N,
                result[0], result[16], result[31],
                result[16 * N], result[16 * N + 16], result[16 * N + 31]);
    } else {
        printf_("MATMUL_32X64X32 FAIL: %d mismatches\n", failures);
    }

    if (result != 0) {
        free(result);
    }
    // Gemm_i8_unpadded takes ownership of matrix_a; B remains caller-owned.
    free(matrix_b_nk);
    finish_npu();
}
