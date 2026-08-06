#include <stdint.h>
#include "util.h"
#include "printf.hpp"
#include "string.h"
#include "stdlib/time.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"
#define REG32(addr) (*(volatile uint32_t *)(addr))
#define TIMER3_TH     REG32(0x40014310)
#define TIMER3_CMP0   REG32(0x40014318)
#define TIMER3_CMP1   REG32(0x4001431C)
#define TIMER3_IF     REG32(0x4001432C)
#define TIMER3_IE     REG32(0x40014328)
#define TIMER3_CFG2   REG32(0x40014308)

#define TB_IO_BASE 0x4001E000u
#define TB_SET_IRQ (TB_IO_BASE + 0x108u)
#define TB_CLR_IRQ (TB_IO_BASE + 0x10Cu)

#define MIE_MSIE 0x00000080u //BIT7
#define MCAUSE_INTERRUPT_BIT 0x80000000u
#define MCAUSE_CODE_MASK 0x7fffffffu
#define MCAUSE_MACHINE_SOFTWARE 0u

#define TEST_SOFTIRQ_INDEX 0u
static volatile uint32_t g_irq_enter_count = 0;
static volatile uint32_t g_irq_handler_done = 0;
static volatile uint32_t g_irq_mcause = 0;
static volatile uint32_t g_irq_mepc = 0;
static volatile uint32_t g_irq_mip = 0;

void __attribute__((interrupt("machine"), aligned(4))) machine_irq_isr(void) {
    printf_("input irq isr g_irq_handler_done:%u\n", g_irq_handler_done);
    g_irq_enter_count++;
    g_irq_mcause = (uint32_t)read_csr(mcause);
    g_irq_mepc = (uint32_t)read_csr(mepc);
    g_irq_mip = (uint32_t)read_csr(mip);
    
    //REG_WRITE(TB_CLR_IRQ, 1u << TEST_SOFTIRQ_INDEX);
    TIMER3_IF = 0xffffffff;
    g_irq_handler_done = 1;

}

void main()
{
    malloc_initial();
    //(void)argc;
    //(void)argv;
    printf_("12_rv32imc_timer_irq  irq test begin\n");

    uintptr_t isr_addr = (uintptr_t)machine_irq_isr;
    uintptr_t mtvec_base = isr_addr & ~(uintptr_t)0x3u;
    write_csr(mtvec, mtvec_base);

    printf_("write_csr mtvec=0x%08x (isr=0x%08x)\n", (uint32_t)mtvec_base, (uint32_t)isr_addr);
    REG_WRITE(TB_CLR_IRQ, 0xFFFFFFFFu);
    printf_("clear all pending soft irqs\n");

    set_csr(mie, MIE_MSIE);
    set_csr(mstatus, MSTATUS_MIE);

    TIMER3_TH = 0xF00;
    TIMER3_CMP0 = 0x400;
    TIMER3_CMP1 = 0xA00;
    TIMER3_IF = 0xFF;
    TIMER3_IE = 0x7;
    TIMER3_CFG2 |= 0x8000; //TON
    TIMER3_CFG2 |=    0x10 ; //2div

	int pass = 1;
	int timeout = 1000000u;

    while(g_irq_handler_done==0)
    {
		if(g_irq_handler_done==1)
		{
			printf_("irq come, g_irq_handler_done:%u\n", g_irq_handler_done);
			break;
		}
		if(timeout-- == 0)
		{
			printf_("wait timer irq timeout\n");
			break;
		}
		timeout--;
	}
	finish_npu();
}