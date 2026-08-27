#include "stdint.h"
#include "stdlib/printf.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

extern "C" int Kui_Gemm_i8_Tile(int8_t *matrix_a,
                                  int8_t *matrix_b_packed,
                                  int16_t *bias,
                                  int8_t *output,
                                  int K,
                                  int cutbit);

static const int kRows = 64;
static const int kDepth = 256;
static const int kCols = 256;
static const int kUnit = 16;
static const int kRowTiles = kRows / kUnit;
static const int kColTiles = kCols / kUnit;
static const int kFlows = kDepth / kUnit;
static const int kBPatterns = 4;

// The complete B matrix is 64 KB, while each physical operand SRAM bank is
// only 24 KB. Keep a small pattern set and stream one packed Kx16 tile into
// the SAU for every logical output tile.
static int8_t matrix_a_tile[kUnit * kDepth] __attribute__((aligned(16)));
static int8_t matrix_b_patterns[kBPatterns * kDepth * kUnit]
    __attribute__((aligned(16)));
static int16_t bias_tile[kUnit] __attribute__((aligned(16)));
static int16_t expected_dot[kUnit * kBPatterns * kUnit]
    __attribute__((aligned(16)));
static int8_t output_tile[kUnit * kUnit] __attribute__((aligned(16)));

static int a_lane(int row, int flow)
{
    return (row * 5 + flow * 3) & (kUnit - 1);
}

static int8_t a_gain(int row, int flow)
{
    return (int8_t)(((row * 3 + flow * 2) % 5) - 2);
}

static int8_t b_value(int pattern, int local_col, int depth)
{
    return (int8_t)(((pattern * 4 + local_col * 5 + depth * 3 + 1) % 7) - 3);
}

static int16_t bias_value(int col)
{
    return (int16_t)((col % 5) - 2);
}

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

static void prepare_b_patterns()
{
    for (int pattern = 0; pattern < kBPatterns; ++pattern) {
        int8_t *packed = matrix_b_patterns + pattern * kDepth * kUnit;
        for (int depth = 0; depth < kDepth; ++depth) {
            for (int local_col = 0; local_col < kUnit; ++local_col) {
                packed[depth * kUnit + local_col] =
                    b_value(pattern, local_col, depth);
            }
        }
    }
}

static void prepare_a_and_expected(int row_base)
{
    // The selected A lane repeats every 16 rows, so later row tiles overwrite
    // the same sparse positions and all other BSS-initialized lanes stay zero.
    for (int local_row = 0; local_row < kUnit; ++local_row) {
        const int row = row_base + local_row;
        for (int flow = 0; flow < kFlows; ++flow) {
            const int depth = flow * kUnit + a_lane(row, flow);
            matrix_a_tile[local_row * kDepth + depth] = a_gain(row, flow);
        }

        for (int pattern = 0; pattern < kBPatterns; ++pattern) {
            for (int local_col = 0; local_col < kUnit; ++local_col) {
                int sum = 0;
                for (int flow = 0; flow < kFlows; ++flow) {
                    const int depth = flow * kUnit + a_lane(row, flow);
                    sum += (int)a_gain(row, flow) *
                           (int)b_value(pattern, local_col, depth);
                }
                const int index =
                    (local_row * kBPatterns + pattern) * kUnit + local_col;
                expected_dot[index] = (int16_t)sum;
            }
        }
    }
}

static void prepare_bias(int col_base)
{
    for (int local_col = 0; local_col < kUnit; ++local_col) {
        bias_tile[local_col] = bias_value(col_base + local_col);
    }
}

void main()
{
    const int cutbit = 0;
    int failures = 0;
    int checked = 0;
    int8_t sample_first = 0;
    int8_t sample_middle = 0;
    int8_t sample_last = 0;

    printf_("MatMul 64x256x256 streamed formal test start\n");
    printf_("logical M=%d K=%d N=%d row_tiles=%d col_tiles=%d flows=%d\n",
            kRows, kDepth, kCols, kRowTiles, kColTiles, kFlows);
    prepare_b_patterns();

    for (int row_base = 0; row_base < kRows; row_base += kUnit) {
        prepare_a_and_expected(row_base);

        for (int col_base = 0; col_base < kCols; col_base += kUnit) {
            const int pattern = (col_base / kUnit) % kBPatterns;
            int8_t *matrix_b =
                matrix_b_patterns + pattern * kDepth * kUnit;
            prepare_bias(col_base);

            if (!Kui_Gemm_i8_Tile(matrix_a_tile, matrix_b, bias_tile,
                                  output_tile, kDepth, cutbit)) {
                printf_("MATMUL_64X256X256 FAIL: SAU submit failed at row_tile=%d col_tile=%d\n",
                        row_base / kUnit, col_base / kUnit);
                finish_npu();
                return;
            }
            kuiloong_ace_sau_wait_idle();

            for (int local_row = 0; local_row < kUnit; ++local_row) {
                const int row = row_base + local_row;
                for (int local_col = 0; local_col < kUnit; ++local_col) {
                    const int col = col_base + local_col;
                    const int expected_index =
                        (local_row * kBPatterns + pattern) * kUnit + local_col;
                    const int8_t expected = saturate_i8(
                        expected_dot[expected_index] + bias_value(col));
                    const int8_t actual =
                        output_tile[local_row * kUnit + local_col];

                    if (actual != expected) {
                        if (failures < 8) {
                            printf_("MATMUL_64X256X256 mismatch: row=%d col=%d expected=%d actual=%d\n",
                                    row, col, expected, actual);
                        }
                        ++failures;
                    }

                    if (row == 0 && col == 0) {
                        sample_first = actual;
                    } else if (row == 32 && col == 128) {
                        sample_middle = actual;
                    } else if (row == 63 && col == 255) {
                        sample_last = actual;
                    }
                    ++checked;
                }
            }
        }
    }

    if (failures == 0) {
        printf_("MATMUL_64X256X256 PASS: mismatch=0 checked=%d tiles=%d flows=%d samples=[%d,%d,%d]\n",
                checked, kRowTiles * kColTiles, kFlows,
                sample_first, sample_middle, sample_last);
    } else {
        printf_("MATMUL_64X256X256 FAIL: mismatches=%d checked=%d\n",
                failures, checked);
    }

    finish_npu();
}
