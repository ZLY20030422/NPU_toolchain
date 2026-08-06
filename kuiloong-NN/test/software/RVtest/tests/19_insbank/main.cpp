// component
#include "stdint.h"
#include "string.h"
#include "printf.hpp"
#include "common/csr.hpp"

#define REG32(addr) (*(volatile uint32_t *)(addr))

int main()
{
	int result;
	result = 0;
    printf_("start insbank test!\n");
    unsigned int HEAP_BASE_ADDR  = 0x2000C000u;
    unsigned int STACK_BASE_ADDR = 0x20010000u;

    printf_("loop start over!\n");

    /* heap 起始地址 0x2000C000：写 1000 次，每次 128-bit */
    for (unsigned int i = 0; i < 10u; i++) {
        printf_("ins bank %d\n", i);
        REG32(HEAP_BASE_ADDR) = (unsigned int)i;
    }

    /* stack 起始地址 0x2001000：写 1000 次，每次 128-bit */
    for (unsigned int i = 0; i < 10u; i++) {
        printf_("stk bank %d\n", i);
        REG32(STACK_BASE_ADDR) = (unsigned int)i;
    }

    printf_("end insbank test!\n");
	if (result == 0)
		set_npu_done();
	else
		set_npu_error();
}
