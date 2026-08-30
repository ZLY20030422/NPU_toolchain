#include "stdint.h"
#include "stdlib/malloc.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/time.hpp"
#include "operator_task/conv_aligned_p1.hpp"

namespace {

static int8_t SaturateI8(int32_t value)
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

static int32_t FloorShift(int32_t value, int cutbit)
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

static void FillConvData(int8_t *input, int8_t *kernel, int16_t *bias,
                         int in_C, int in_H, int in_W, int out_C)
{
    for (int ic = 0; ic < in_C; ++ic)
    {
        for (int ih = 0; ih < in_H; ++ih)
        {
            for (int iw = 0; iw < in_W; ++iw)
            {
                const int index = (ic * in_H + ih) * in_W + iw;
                input[index] =
                    (int8_t)(((ic * 3 + ih * 2 + iw * 3 + 2) % 7) - 3);
            }
        }
    }

    // The SAU reads weights in [in_C,KH,KW,out_C] order.
    for (int ic = 0; ic < in_C; ++ic)
    {
        for (int kh = 0; kh < 3; ++kh)
        {
            for (int kw = 0; kw < 3; ++kw)
            {
                for (int oc = 0; oc < out_C; ++oc)
                {
                    const int index =
                        ((ic * 3 + kh) * 3 + kw) * out_C + oc;
                    kernel[index] =
                        (int8_t)(((ic + kh + kw * 2 + oc) % 5) - 2);
                }
            }
        }
    }

    for (int oc = 0; oc < out_C; ++oc)
    {
        bias[oc] = (int16_t)((oc % 5) - 2);
    }
}

// Independent CPU reference. Coordinates outside the original input are the
// one-pixel zero border and therefore contribute zero to the accumulator.
static void ConvReferenceP1(const int8_t *input,
                            const int8_t *kernel,
                            const int16_t *bias,
                            int8_t *golden,
                            int out_C, int in_C,
                            int in_H, int in_W,
                            int stride, int cutbit)
{
    const int padding = 1;
    const int out_H =
        operator_task::conv_aligned_p1::ConvOutputSizeP1(in_H, stride);
    const int out_W =
        operator_task::conv_aligned_p1::ConvOutputSizeP1(in_W, stride);

    for (int oc = 0; oc < out_C; ++oc)
    {
        for (int oh = 0; oh < out_H; ++oh)
        {
            for (int ow = 0; ow < out_W; ++ow)
            {
                int32_t acc = (int32_t)bias[oc];
                for (int ic = 0; ic < in_C; ++ic)
                {
                    for (int kh = 0; kh < 3; ++kh)
                    {
                        const int ih = oh * stride + kh - padding;
                        if (ih < 0 || ih >= in_H)
                        {
                            continue;
                        }
                        for (int kw = 0; kw < 3; ++kw)
                        {
                            const int iw = ow * stride + kw - padding;
                            if (iw < 0 || iw >= in_W)
                            {
                                continue;
                            }
                            const int input_index =
                                (ic * in_H + ih) * in_W + iw;
                            const int kernel_index =
                                ((ic * 3 + kh) * 3 + kw) * out_C + oc;
                            acc += (int32_t)input[input_index] *
                                   (int32_t)kernel[kernel_index];
                        }
                    }
                }
                const int output_index =
                    (oc * out_H + oh) * out_W + ow;
                golden[output_index] =
                    SaturateI8(FloorShift(acc, cutbit));
            }
        }
    }
}

static int CompareConv(const int8_t *actual,
                       const int8_t *golden,
                       int out_C, int out_H, int out_W,
                       int *max_abs_error)
{
    int mismatches = 0;
    int max_error = 0;
    const int count = out_C * out_H * out_W;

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
            if (mismatches <= 8)
            {
                const int spatial = i % (out_H * out_W);
                printf_("OPERATOR_TASK_MISMATCH oc=%d oh=%d ow=%d golden=%d actual=%d\n",
                        i / (out_H * out_W), spatial / out_W,
                        spatial % out_W, (int)golden[i], (int)actual[i]);
            }
        }
    }

    if (max_abs_error != NULL)
    {
        *max_abs_error = max_error;
    }
    return mismatches;
}

static bool RunConvAlignedP1Case(int stride, int expected_out_size)
{
    const int in_C = 1;
    const int in_H = 16;
    const int in_W = 16;
    const int out_C = 16;
    const int cutbit = 0;
    const int out_H =
        operator_task::conv_aligned_p1::ConvOutputSizeP1(in_H, stride);
    const int out_W =
        operator_task::conv_aligned_p1::ConvOutputSizeP1(in_W, stride);
    const uintptr_t input_count = (uintptr_t)in_C * in_H * in_W;
    const uintptr_t kernel_count = (uintptr_t)in_C * 3 * 3 * out_C;
    const uintptr_t output_count = (uintptr_t)out_C * out_H * out_W;

    if (out_H != expected_out_size || out_W != expected_out_size)
    {
        printf_("OPERATOR_TASK_SHAPE_FAIL stride=%d expected=%d actual=%dx%d\n",
                stride, expected_out_size, out_H, out_W);
        return false;
    }

    int8_t *input = (int8_t *)malloc(input_count);
    int8_t *kernel = (int8_t *)malloc(kernel_count);
    int16_t *bias = (int16_t *)malloc((uintptr_t)out_C * sizeof(int16_t));
    int8_t *golden = (int8_t *)malloc(output_count);
    if (input == NULL || kernel == NULL || bias == NULL || golden == NULL)
    {
        printf_("OPERATOR_TASK_ALLOC_FAIL stride=%d input=%p kernel=%p bias=%p golden=%p\n",
                stride, input, kernel, bias, golden);
        if (input != NULL) free(input);
        if (kernel != NULL) free(kernel);
        if (bias != NULL) free(bias);
        if (golden != NULL) free(golden);
        return false;
    }

    FillConvData(input, kernel, bias, in_C, in_H, in_W, out_C);
    printf_("OPERATOR_TASK_CASE_BEGIN op=ConvAlignedP1 padding=1 stride=%d input=%dx%d output=%dx%d BUS=16/16\n",
            stride, in_H, in_W, out_H, out_W);

    const uint32_t ref_begin = (uint32_t)time();
    ConvReferenceP1(input, kernel, bias, golden,
                    out_C, in_C, in_H, in_W, stride, cutbit);
    const uint32_t ref_end = (uint32_t)time();

    const uint32_t sau_begin = (uint32_t)time();
    int8_t *actual = operator_task::conv_aligned_p1::ConvAlignedP1(
        input, kernel, bias, out_C, in_C, in_H, in_W, stride, cutbit);
    const uint32_t sau_end = (uint32_t)time();

    int mismatches = (int)output_count;
    int max_abs_error = 0;
    if (actual == NULL)
    {
        printf_("OPERATOR_TASK_NULL_OUTPUT padding=1 stride=%d\n", stride);
    }
    else
    {
        mismatches = CompareConv(
            actual, golden, out_C, out_H, out_W, &max_abs_error);
    }

    printf_("REF_CYCLES padding=1 stride=%d output=%dx%d cycles=%u\n",
            stride, out_H, out_W, ref_end - ref_begin);
    printf_("SAU_CYCLES padding=1 stride=%d output=%dx%d cycles=%u\n",
            stride, out_H, out_W, sau_end - sau_begin);
    printf_("OPERATOR_TASK_PERF selected=SAU baseline=CPU padding=1 stride=%d speedup_x100=%u\n",
            stride, sau_end == sau_begin ? 0u :
            ((ref_end - ref_begin) * 100u) / (sau_end - sau_begin));
    printf_("OPERATOR_TASK_CASE_RESULT %s padding=1 stride=%d output=%dx%d mismatches=%d compared=%d max_abs_error=%d BUS=16/16\n",
            mismatches == 0 ? "PASS" : "FAIL", stride, out_H, out_W,
            mismatches, (int)output_count, max_abs_error);

    free(input);
    free(kernel);
    free(bias);
    free(golden);
    if (actual != NULL) free(actual);
    return mismatches == 0;
}

} // namespace

void main()
{
    malloc_initial();

    const bool pass_p1s1 = RunConvAlignedP1Case(1, 16);
    const bool pass_p1s2 = RunConvAlignedP1Case(2, 8);
    const bool all_pass = pass_p1s1 && pass_p1s2;
    const int passed = (pass_p1s1 ? 1 : 0) + (pass_p1s2 ? 1 : 0);

    printf_("OPERATOR_TASK_FINAL %s op=ConvAlignedP1 passed=%d total=2 BUS=16/16\n",
            all_pass ? "PASS" : "FAIL", passed);

    asm volatile("ebreak");
    while (1)
    {
    }
}
