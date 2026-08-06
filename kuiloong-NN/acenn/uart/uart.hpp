//////////////////////////////////////////////////////////////////////////////////
// NPU SoC UART (P0.1 RX / P0.2 TX) — same addressing as MCU uart_cover_io3
//////////////////////////////////////////////////////////////////////////////////

#pragma once
#ifndef __ACENN_NPU_UART_HPP__
#define __ACENN_NPU_UART_HPP__

#include <stdint.h>

#define NPU_SOC_GPIO0_BASE       0x40016400U
#define NPU_SOC_UART0_BASE       0x40012000U
#define NPU_GPIO0_REG_PIE        (NPU_SOC_GPIO0_BASE + 0x00U)
#define NPU_GPIO0_REG_POE        (NPU_SOC_GPIO0_BASE + 0x04U)
#define NPU_GPIO0_REG_PUE        (NPU_SOC_GPIO0_BASE + 0x0CU)
#define NPU_GPIO0_REG_F3210      (NPU_SOC_GPIO0_BASE + 0x20U)
#define NPU_UART0_REG_CTRL       (NPU_SOC_UART0_BASE + 0x00U)
#define NPU_UART0_REG_DIVH       (NPU_SOC_UART0_BASE + 0x04U)
#define NPU_UART0_REG_DIVL       (NPU_SOC_UART0_BASE + 0x08U)
#define NPU_UART0_REG_BUFF       (NPU_SOC_UART0_BASE + 0x0CU)
#define NPU_UART0_REG_IF         (NPU_SOC_UART0_BASE + 0x20U)
#define NPU_UART0_PINMUX_F3210   0x0440U
#define NPU_UART0_IF_IRQ_TX      (1U << 0)

#define NPU_REG32(addr_) (*(volatile uint32_t *)(uintptr_t)(addr_))

static inline void npu_uart_p01_p02_init(uint32_t divh, uint32_t divl)
{
    NPU_REG32(NPU_GPIO0_REG_F3210) = NPU_UART0_PINMUX_F3210;
    NPU_REG32(NPU_GPIO0_REG_POE)   = (1U << 2);
    NPU_REG32(NPU_GPIO0_REG_PIE)   = (1U << 1);
    NPU_REG32(NPU_GPIO0_REG_PUE)   = (1U << 2);
    NPU_REG32(NPU_UART0_REG_CTRL)  = 0U;
    NPU_REG32(NPU_UART0_REG_DIVH)  = divh;
    NPU_REG32(NPU_UART0_REG_DIVL)  = divl;
    NPU_REG32(NPU_UART0_REG_IF)    = 0xFFU;
}

static inline void npu_uart_p01_p02_init_default(void)
{
    npu_uart_p01_p02_init(0x0U, 0x10U);
}

static inline void npu_uart_wait_tx_done(void)
{
    volatile uint32_t *uif = (volatile uint32_t *)(uintptr_t)NPU_UART0_REG_IF;
    while ((*uif & NPU_UART0_IF_IRQ_TX) == 0U) {
    }
    NPU_REG32(NPU_UART0_REG_IF) = NPU_UART0_IF_IRQ_TX;
}

static inline void npu_uart_putc(int ch)
{
    NPU_REG32(NPU_UART0_REG_BUFF) = (uint32_t)(unsigned char)ch;
    npu_uart_wait_tx_done();
}

static inline void npu_uart_puts(const char *s)
{
    if (s == 0) {
        return;
    }
    while (*s != '\0') {
        npu_uart_putc((int)(unsigned char)*s);
        ++s;
    }
}

static inline void npu_uart_puts_ln(const char *s)
{
    npu_uart_puts(s);
    npu_uart_putc((int)'\n');
}

#endif /* __ACENN_NPU_UART_HPP__ */

