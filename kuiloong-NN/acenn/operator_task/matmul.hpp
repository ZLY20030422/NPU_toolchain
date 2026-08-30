#ifndef KUILOONG_NN_ACENN_OPERATOR_TASK_MATMUL_HPP
#define KUILOONG_NN_ACENN_OPERATOR_TASK_MATMUL_HPP

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"
#include "stdlib/malloc.hpp"
#include "stdlib/printf.hpp"

// Aligned MatMul test contract:
// A:        row-major [M,K]
// B:        row-major [K,N] (the assigned cases are all 16-aligned)
// output:   row-major [M,N]
// result:   saturate_i8((A * B) >> cutbit)
// ownership: MatmulAligned does not free A or B. The returned output is
// allocated with malloc and must be freed by the caller.
namespace operator_task {
namespace matmul {

// Execute an aligned int8 MatMul directly on the SAU. The register layout,
// tile loops and flow settings are cross-checked against all three sources:
//   1. doc/【算子库】软件--指令集设计.pdf;
//   2. acenn/matrix/matmul.hpp and the repository's other SAU examples;
//   3. kuiloong-sim/src/Spirit/Spirit.cpp and kuiloong-sim/src/SAU/SAU.py.
//
// The PDF illustrates an older 8x8 datapath. The active simulator uses a
// 128-bit int8 bus, so one SAU unit/tile edge contains 16 int8 values.
static inline int8_t *MatmulAligned(const int8_t *input_a,
                                    const int8_t *input_b,
                                    int M, int K, int N,
                                    int cutbit)
{
    const int us = 16;

    if (input_a == NULL || input_b == NULL)
    {
        printf_("OPERATOR_TASK_MATMUL_INVALID null input\n");
        return NULL;
    }
    if (M <= 0 || K <= 0 || N <= 0)
    {
        printf_("OPERATOR_TASK_MATMUL_INVALID shape M=%d K=%d N=%d\n", M, K, N);
        return NULL;
    }
    if ((M % us) != 0 || (K % us) != 0 || (N % us) != 0)
    {
        printf_("OPERATOR_TASK_MATMUL_INVALID unaligned shape M=%d K=%d N=%d\n",
                M, K, N);
        return NULL;
    }
    if (cutbit < 0 || cutbit > 31)
    {
        printf_("OPERATOR_TASK_MATMUL_INVALID cutbit=%d\n", cutbit);
        return NULL;
    }

    // PDF naming: A is the horizontal input, B is the vertical input and D is
    // the output. x_step is a physical row pitch measured in 16-byte units.
    // ch_step is the step between two successive K flows:
    //   a_ch=0  -> GEMM special path: advance A by one 16-byte K block;
    //   b_ch=16 -> advance B by 16 rows (one K block);
    //   d_ch=1  -> adjacent D rows are one output-row pitch apart.
    const uint32_t a_ch = 0;
    const uint32_t a_x = (uint32_t)(K / us);
    const uint32_t b_ch = (uint32_t)us;
    const uint32_t b_x = (uint32_t)(N / us);
    const uint32_t d_ch = 1;
    const uint32_t d_x = (uint32_t)(N / us);

    if (a_x == 0 || a_x > 127 || b_x == 0 || b_x > 127 || d_x > 127)
    {
        printf_("OPERATOR_TASK_MATMUL_INVALID hardware fields ax=%d bx=%d dx=%d\n",
                (int)a_x, (int)b_x, (int)d_x);
        return NULL;
    }

    int8_t *output =
        (int8_t *)malloc((uintptr_t)M * (uintptr_t)N * sizeof(int8_t));
    if (output == NULL)
    {
        printf_("OPERATOR_TASK_MATMUL_ALLOC_FAIL M=%d N=%d\n", M, N);
        return NULL;
    }

    uint32_t ins1, ins2, ins3, ins4, ins5, ins6, ins7, ins8;
    uint32_t a_addr, b_addr, d_addr;
    const uint32_t id = 0;
    const uint32_t bias_address = 0;
    const uint32_t stride_mode = 0;
    const uint32_t transpose_mode = 1;
    const uint32_t shift_mode = 0;
    const uint32_t register_mode = 0;
    const uint32_t conv_kernel = 0;
    const uint32_t work_mode = 0;

    for (int i = 0; i < M / us; ++i)
    {
        for (int j = 0; j < N / us; ++j)
        {
            const int total_flow_times = K / us;
            int flow_begin = 0;

            // flow_loop_times is a 6-bit field. Following matmul.hpp's design,
            // long K dimensions are issued in groups of 32 flows. flow_mode=2
            // keeps the partial sum without normal output; the final group uses
            // flow_mode=0 to write a row-major 16x16 result tile. SAU.py's
            // transpose_output() confirms that mode 1 would transpose D.
            while (flow_begin < total_flow_times)
            {
                const int remaining = total_flow_times - flow_begin;
                const uint32_t flow_loop_times =
                    (uint32_t)(remaining > 32 ? 32 : remaining);
                const uint32_t flow_mode =
                    flow_begin + (int)flow_loop_times < total_flow_times
                        ? 2u : 0u;
                // The PDF defines last_ins_flag as the end of an instruction
                // bundle. A continuation segment is not the end; the segment
                // that writes the completed D tile is the end.
                const uint32_t last_ins_flag = flow_mode == 0u ? 1u : 0u;

                a_addr = (uint32_t)(uintptr_t)(
                    input_a + (uintptr_t)us * K * i +
                    (uintptr_t)flow_begin * us);
                b_addr = (uint32_t)(uintptr_t)(
                    input_b + (uintptr_t)flow_begin * us * N +
                    (uintptr_t)us * j);
                d_addr = (uint32_t)(uintptr_t)(
                    output + (uintptr_t)us * (N * i + j));

                // The current execution chain uses the following argument
                // convention (verified in Spirit.cpp and SAU.py):
                //   msetinsN(first, second) -> first=low32, second=high32.
                // The PDF describes rs1/rs2 in the opposite high/low order.
                // Its field bit positions are still used here, while the
                // executable Spirit/SAU chain is authoritative for API order.

                // SET_INS1 high word: transpose, cutbit, last_ins_flag.
                ins2 =
                    (transpose_mode & 0x03u) |
                    (((uint32_t)cutbit & 0x1fu) << 2) |
                    ((last_ins_flag & 0x1u) << 7);
                // SET_INS1 low word: GEMM/conv datapath modes.
                ins1 =
                    (register_mode & 0x3u) |
                    ((conv_kernel & 0x3u) << 2) |
                    ((stride_mode & 0x1u) << 4) |
                    ((shift_mode & 0x1u) << 5);
                // SET_INS2 high word: B/A/D channel steps.
                ins4 =
                    (b_ch & 0xffu) |
                    ((a_ch & 0xffu) << 8) |
                    ((d_ch & 0xffu) << 16);
                // SET_INS2 low word: B/A/D row-pitch steps.
                ins3 =
                    (b_x & 0x7fu) |
                    ((a_x & 0x7fu) << 8) |
                    ((d_x & 0x7fu) << 16);
                // SET_INS3 low/high words: vertical B / horizontal A address.
                ins6 = a_addr & 0xfffffu;
                ins5 = b_addr & 0xfffffu;
                // SET_INS4 high word: bias address and execution modes.
                ins8 =
                    (bias_address & 0xfffffu) |
                    ((work_mode & 0x3u) << 20) |
                    ((flow_mode & 0x3u) << 22) |
                    ((flow_loop_times & 0x3fu) << 24);
                // SET_INS4 low word: start, instruction id and D address.
                ins7 =
                    1u |
                    ((id & 0xffu) << 1) |
                    ((d_addr & 0xfffffu) << 9);

                kuiloong_ace_sau_wait_idle();
                __kuiloong_ace_msetins1(ins1, ins2);
                __kuiloong_ace_msetins2(ins3, ins4);
                __kuiloong_ace_msetins3(ins5, ins6);
                __kuiloong_ace_msetins4(ins7, ins8);

                flow_begin += (int)flow_loop_times;
            }
        }
    }

    kuiloong_ace_sau_wait_idle();
    return output;
}

static inline int8_t SaturateI8(int32_t value)
{
    if (value > 127)
    {
        return 127;
    }
    if (value < -128)
    {
        return -128;
    }
    return (int8_t)value;
}

static inline int32_t FloorShift(int32_t value, int cutbit)
{
    if (cutbit <= 0)
    {
        return value;
    }
    if (cutbit >= 31)
    {
        return value < 0 ? -1 : 0;
    }
    return value >> cutbit;
}

// A has one non-zero element in every 16-wide K block. Every SAU K-flow
// contributes, while the sparse CPU reference remains practical in the
// instruction-level simulator. B is deterministic and dense.
static inline void FillSparseData(int8_t *a, int8_t *b,
                                  int M, int K, int N)
{
    for (int i = 0; i < M * K; ++i)
    {
        a[i] = 0;
    }

    for (int m = 0; m < M; ++m)
    {
        const int lane = m % 16;
        for (int k = lane; k < K; k += 16)
        {
            const int k_block = k / 16;
            a[m * K + k] = ((m + k_block) & 1) ? (int8_t)1 : (int8_t)-1;
        }
    }

    for (int k = 0; k < K; ++k)
    {
        for (int n = 0; n < N; ++n)
        {
            b[k * N + n] =
                (int8_t)(((k * 3 + n * 2 + 1) % 5) - 2);
        }
    }
}

static inline void SparseReference(const int8_t *a,
                                   const int8_t *b,
                                   int8_t *golden,
                                   int M, int K, int N,
                                   int cutbit)
{
    for (int m = 0; m < M; ++m)
    {
        const int lane = m % 16;
        for (int n = 0; n < N; ++n)
        {
            int32_t acc = 0;
            for (int k = lane; k < K; k += 16)
            {
                acc += (int32_t)a[m * K + k] *
                       (int32_t)b[k * N + n];
            }
            golden[m * N + n] = SaturateI8(FloorShift(acc, cutbit));
        }
    }
}

static inline int CompareI8(const int8_t *actual,
                            const int8_t *golden,
                            int M, int N,
                            int max_mismatch_logs,
                            int *max_abs_error)
{
    int mismatches = 0;
    int max_error = 0;
    const int count = M * N;

    for (int i = 0; i < count; ++i)
    {
        int error = (int)actual[i] - (int)golden[i];
        if (error < 0)
        {
            error = -error;
        }
        if (error > max_error)
        {
            max_error = error;
        }
        if (actual[i] != golden[i])
        {
            ++mismatches;
            if (mismatches <= max_mismatch_logs)
            {
                printf_("OPERATOR_TASK_MISMATCH m=%d n=%d golden=%d actual=%d\n",
                        i / N, i % N, (int)golden[i], (int)actual[i]);
            }
        }
    }

    if (max_abs_error != NULL)
    {
        *max_abs_error = max_error;
    }
    return mismatches;
}

} // namespace matmul
} // namespace operator_task

#endif // KUILOONG_NN_ACENN_OPERATOR_TASK_MATMUL_HPP
