#include "stdint.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

static volatile int8_t input_a[16] __attribute__((aligned(16)));
static volatile int8_t input_b[16] __attribute__((aligned(16)));
static volatile int8_t output[16] __attribute__((aligned(16))) = {0};

static void wait_veu_idle()
{
    while ((__kuiloong_ace_vgetcsr(VEUSTATUS) & KUILOONG_ACE_VEU_BUSY_MASK) != 0) {
    }
}

static int verify_vadd_result()
{
    int failures = 0;

    for (int index = 0; index < 16; ++index) {
        const int8_t expected = (int8_t)(input_a[index] + input_b[index]);
        if (output[index] != expected) {
            printf_("VADD FAIL: index=%d expected=%d actual=%d\n",
                    index, expected, output[index]);
            ++failures;
        }
    }

    return failures;
}

void main()
{
    malloc_initial();
    printf_("VEU VADD minimal test start\n");

    for (int index = 0; index < 16; ++index) {
        input_a[index] = (int8_t)(index + 1);
        input_b[index] = 1;
        output[index] = 0;
    }

    const uint32_t veu_cfg = RESET(0) | MODE(CFG_I8) |
                             CLEAR_OB(1) | WRITE_BACK(1) | SCALAR_EN(0);
    const uint32_t raddr1 = (uint32_t)(uintptr_t)input_a;
    const uint32_t raddr2 = (uint32_t)(uintptr_t)input_b;
    const uint32_t waddr = (uint32_t)(uintptr_t)output;

    __kuiloong_ace_vsetcsr(veu_cfg, VEUCFG);
    __kuiloong_ace_vsetcsr(128, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);

    wait_veu_idle();
    __kuiloong_ace_vadd(raddr1, raddr2);
    wait_veu_idle();

    const int failures = verify_vadd_result();
    if (failures == 0) {
        printf_("VADD PASS: output=[%d, %d, %d, %d, ..., %d]\n",
                output[0], output[1], output[2], output[3], output[15]);
    } else {
        printf_("VADD FAIL: %d mismatches\n", failures);
    }

    finish_npu();
}
