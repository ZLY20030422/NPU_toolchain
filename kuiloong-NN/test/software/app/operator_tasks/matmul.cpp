#include "stdint.h"
#include "stdlib/malloc.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/time.hpp"
#include "operator_task/matmul.hpp"

namespace {

bool RunMatmulCase(int M, int K, int N, int cutbit)
{
    const uintptr_t a_count = (uintptr_t)M * K;
    const uintptr_t b_count = (uintptr_t)K * N;
    const uintptr_t output_count = (uintptr_t)M * N;

    int8_t *a = (int8_t *)malloc(a_count * sizeof(int8_t));
    int8_t *b = (int8_t *)malloc(b_count * sizeof(int8_t));
    int8_t *golden = (int8_t *)malloc(output_count * sizeof(int8_t));
    if (a == NULL || b == NULL || golden == NULL)
    {
        printf_("OPERATOR_TASK_ALLOC_FAIL M=%d K=%d N=%d A=%p B=%p golden=%p\n",
                M, K, N, a, b, golden);
        if (a != NULL) free(a);
        if (b != NULL) free(b);
        if (golden != NULL) free(golden);
        return false;
    }

    operator_task::matmul::FillSparseData(a, b, M, K, N);

    printf_("OPERATOR_TASK_CASE_BEGIN op=MatMul M=%d K=%d N=%d cutbit=%d\n",
            M, K, N, cutbit);

    const uint32_t ref_begin = (uint32_t)time();
    operator_task::matmul::SparseReference(
        a, b, golden, M, K, N, cutbit);
    const uint32_t ref_end = (uint32_t)time();

    // Call the task MatMul operator directly. It keeps both inputs caller-owned.
    const uint32_t sau_begin = (uint32_t)time();
    int8_t *actual = operator_task::matmul::MatmulAligned(
        a, b, M, K, N, cutbit);
    const uint32_t sau_end = (uint32_t)time();

    int mismatches = (int)output_count;
    int max_abs_error = 0;
    if (actual == NULL)
    {
        printf_("OPERATOR_TASK_NULL_OUTPUT M=%d K=%d N=%d\n", M, K, N);
    }
    else
    {
        mismatches = operator_task::matmul::CompareI8(
            actual, golden, M, N, 8, &max_abs_error);
    }

    printf_("REF_CYCLES M=%d K=%d N=%d cycles=%u\n",
            M, K, N, ref_end - ref_begin);
    printf_("SAU_CYCLES M=%d K=%d N=%d cycles=%u\n",
            M, K, N, sau_end - sau_begin);
    // The scalar reference is the CPU baseline.  MatMul is dispatched to the
    // SAU because its 16-lane multiply-accumulate array matches this workload.
    printf_("OPERATOR_TASK_PERF selected=SAU baseline=CPU M=%d K=%d N=%d speedup_x100=%u\n",
            M, K, N, sau_end == sau_begin ? 0u :
            ((ref_end - ref_begin) * 100u) / (sau_end - sau_begin));
    printf_("OPERATOR_TASK_CASE_RESULT %s M=%d K=%d N=%d output=%dx%d mismatches=%d compared=%d max_abs_error=%d\n",
            mismatches == 0 ? "PASS" : "FAIL",
            M, K, N, M, N, mismatches, (int)output_count, max_abs_error);

    free(a);
    free(b);
    free(golden);
    if (actual != NULL) free(actual);

    return mismatches == 0;
}

} // namespace

void main()
{
    malloc_initial();

    // Pass scalar literals directly.  Aggregate case objects can be lowered
    // to libc memcpy, whose relocation path is unavailable in this firmware.
    const bool pass_16_16_16 = RunMatmulCase(16, 16, 16, 0);
    const bool pass_32_64_32 = RunMatmulCase(32, 64, 32, 0);
    const bool pass_64_256_256 = RunMatmulCase(64, 256, 256, 0);
    const bool all_pass =
        pass_16_16_16 && pass_32_64_32 && pass_64_256_256;
    const int passed =
        (pass_16_16_16 ? 1 : 0) +
        (pass_32_64_32 ? 1 : 0) +
        (pass_64_256_256 ? 1 : 0);
    const int case_count = 3;

    printf_("OPERATOR_TASK_FINAL %s op=MatMul passed=%d total=%d\n",
            all_pass ? "PASS" : "FAIL", passed, case_count);

    asm volatile("ebreak");
    while (1)
    {
    }
}
