//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu                                                  //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       printf.hpp                                                  //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Print characters to UART                                    //
// refer: https://github.com/mpaland/printf/tree/master                         //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#pragma once
#ifndef __PRINTF_HPP__
#define __PRINTF_HPP__

#include "stdlib/uart.hpp"
#include "stdlib/config.hpp"

#include "stdbool.h"
#include "stdint.h"
#include "stddef.h"
#include "stdarg.h"

#ifdef __cplusplus
extern "C" {
#endif


static inline void acenn_debug_lite_put_unsigned(unsigned int value)
{
    char digits[10];
    unsigned int pos = 0;

    if (value == 0U) {
        uart_putc('0');
        return;
    }

    while (value != 0U && pos < sizeof(digits)) {
        digits[pos++] = (char)('0' + (value % 10U));
        value /= 10U;
    }

    while (pos != 0U) {
        uart_putc(digits[--pos]);
    }
}

static inline void acenn_debug_lite_code_put(int code, int value)
{
    uart_putc('L');
    acenn_debug_lite_put_unsigned(code < 0 ? (unsigned int)(-code) : (unsigned int)code);
    uart_putc(' ');
    if (value < 0) {
        uart_putc('-');
        acenn_debug_lite_put_unsigned((unsigned int)(-value));
    } else {
        acenn_debug_lite_put_unsigned((unsigned int)value);
    }
    uart_putc('\n');
}

// 条件编译 print功能是否执行， 不执行可以减少cpu操作数
#ifdef KUILOONG_DEBUG_LITE

#define ACENN_DEBUG(fmt,...);  do { \
} while(0);

#define ACENN_DEBUG_LITE(fmt,...);  do { \
} while(0);
#define ACENN_DEBUG_LITE_CODE(code, value, fmt,...);  do { \
acenn_debug_lite_code_put((int)(code), (int)(value)); \
} while(0);

#define ACENN_DEBUG_VEC(ptr, N, efmt);  do { \
} while(0);

#elif !defined(KUILOONG_DEBUG)

#define ACENN_DEBUG(fmt,...);  do { \
} while(0);

#define ACENN_DEBUG_LITE(fmt,...);  do { \
} while(0);
#define ACENN_DEBUG_LITE_CODE(code, value, fmt,...);  do { \
} while(0);

#define ACENN_DEBUG_VEC(ptr, N, efmt);  do { \
} while(0);
#else

#ifdef KUILOONG_DEBUG_VERBOSE
#define ACENN_DEBUG(fmt,...);  do { \
    printf_("[%s : %s : %05d] ", __FILE__ , __func__, __LINE__); \
    printf_(fmt, ## __VA_ARGS__); \
    printf_("\n"); \
} while(0);

#define ACENN_DEBUG_LITE(fmt,...);  do { \
    printf_("[%s : %s : %05d] ", __FILE__ , __func__, __LINE__); \
    printf_(fmt, ## __VA_ARGS__); \
    printf_("\n"); \
} while(0);
#define ACENN_DEBUG_LITE_CODE(code, value, fmt,...);  do { \
printf_("[L%d:%d] ", (int)(code), (int)(value)); \
printf_(fmt, ## __VA_ARGS__); \
printf_("\n"); \
} while(0);

#define ACENN_DEBUG_VEC(ptr, N, efmt);  do { \
    printf_("[%s : %s : %05d] \n[size, %d][", __FILE__ , __func__, __LINE__, (int)(N)); \
    size_t __acenn_dbg_i; \
    for (__acenn_dbg_i = 0; __acenn_dbg_i < (size_t)(N); ++__acenn_dbg_i) { \
        printf_(efmt, (ptr)[__acenn_dbg_i]); \
        if (__acenn_dbg_i + 1 < (size_t)(N)) printf_(", "); \
    } \
    printf_("]\n"); \
} while(0);
#else
#define ACENN_DEBUG(fmt,...);  do { \
    printf_(fmt, ## __VA_ARGS__); \
    printf_("\n"); \
} while(0);

#define ACENN_DEBUG_LITE(fmt,...);  do { \
    printf_(fmt, ## __VA_ARGS__); \
    printf_("\n"); \
} while(0);
#define ACENN_DEBUG_LITE_CODE(code, value, fmt,...);  do { \
printf_(fmt, ## __VA_ARGS__); \
printf_("\n"); \
} while(0);

#define ACENN_DEBUG_VEC(ptr, N, efmt);  do { \
    printf_("[size, %d][", (int)(N)); \
    size_t __acenn_dbg_i; \
    for (__acenn_dbg_i = 0; __acenn_dbg_i < (size_t)(N); ++__acenn_dbg_i) { \
        printf_(efmt, (ptr)[__acenn_dbg_i]); \
        if (__acenn_dbg_i + 1 < (size_t)(N)) printf_(", "); \
    } \
    printf_("]\n"); \
} while(0);
#endif

#endif

int printf_(const char* format, ...);

void test_printf_(void);

#ifdef __cplusplus
}
#endif

#endif
