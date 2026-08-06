#include <stdint.h>
#include "util.h"
#include "encoding.h"
#include "hazard3_csr.h"
#include "printf.hpp"
#include "common/csr.hpp"

#define TB_IO_BASE 0x4001E000u
#define TB_SET_IRQ (TB_IO_BASE + 0x108u)

#define MIE_MSIE 0x00000008u
#define MCAUSE_INTERRUPT_BIT 0x80000000u
#define MCAUSE_CODE_MASK 0x7fffffffu
#define MCAUSE_MACHINE_SOFTWARE 3u

#define TEST_SOFTIRQ_INDEX 0u

static volatile uint32_t g_irq_enter_count = 0;
static volatile uint32_t g_irq_handler_done = 0;
static volatile uint32_t g_irq_mcause = 0;
static volatile uint32_t g_irq_mcause_new = 0;
static volatile uint32_t g_irq_mepc = 0;
static volatile uint32_t g_irq_mip = 0;

void __attribute__((interrupt("machine"), aligned(4))) machine_irq_isr(void) {
    printf_("input irq isr g_irq_handler_done:%u\n", g_irq_handler_done);
    g_irq_enter_count++;
    g_irq_mcause = (uint32_t)read_csr(mcause);
    g_irq_mepc = (uint32_t)read_csr(mepc);
    g_irq_mip = (uint32_t)read_csr(mip);
    printf_("irq isr enter count=%u, mcause=0x%08x, mepc=0x%08x, mip=0x%08x\n", g_irq_enter_count, g_irq_mcause, g_irq_mepc, g_irq_mip);

    REG_WRITE(TB_SET_IRQ, 0u);
    write_csr(mcause, 0u);

    g_irq_mcause_new = (uint32_t)read_csr(mcause);
    g_irq_mepc = (uint32_t)read_csr(mepc);
    g_irq_mip = (uint32_t)read_csr(mip);
    printf_("irq isr enter count=%u, mcause=0x%08x, mepc=0x%08x, mip=0x%08x\n", g_irq_enter_count, g_irq_mcause_new, g_irq_mepc, g_irq_mip);

    g_irq_handler_done = 1;
    printf_("output irq isr g_irq_handler_done:%u\n", g_irq_handler_done);
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;
    printf_("12_rv32imc_irq software irq test begin\n");

    uintptr_t isr_addr = (uintptr_t)machine_irq_isr;
    uintptr_t mtvec_base = isr_addr & ~(uintptr_t)0x3u;
    write_csr(mtvec, mtvec_base);
    printf_("write_csr mtvec=0x%08x (isr=0x%08x)\n", (uint32_t)mtvec_base, (uint32_t)isr_addr);

    REG_WRITE(TB_SET_IRQ, 0u);
    printf_("clear all pending soft irqs\n");

    // set RC soft IRQ enable 
    set_csr(mie, MIE_MSIE);
    set_csr(mstatus, MSTATUS_MIE);
    printf_("set irq internal regs for mie=0x%08x, mstatus=0x%08x\n", (uint32_t)read_csr(mie), (uint32_t)read_csr(mstatus));

    // set soft IRQ
    int pass = 1;
    printf_("Setting soft IRQ %u\n", TEST_SOFTIRQ_INDEX);
    REG_WRITE(TB_SET_IRQ, 1u << TEST_SOFTIRQ_INDEX);

    // wait irq handler done
    uint32_t timeout = 1000000u;
    while (!g_irq_handler_done && timeout > 0u) {
        timeout--;
    }

    // check irq handler result
    uint32_t cause_interrupt = g_irq_mcause & MCAUSE_INTERRUPT_BIT;
    uint32_t cause_code = g_irq_mcause & MCAUSE_CODE_MASK;

    if (timeout == 0u && !g_irq_handler_done) {
        printf_("FAIL: software irq timeout\n");
        pass = 0;
    }
    if (cause_interrupt == 0u || cause_code != MCAUSE_MACHINE_SOFTWARE) {
        printf_("FAIL: software irq mcause=0x%08x expect code=%u\n",
                g_irq_mcause, MCAUSE_MACHINE_SOFTWARE);
        pass = 0;
    }
    if (g_irq_enter_count != 1u) {
        printf_("FAIL: unexpected irq enter count=%u\n", g_irq_enter_count);
        pass = 0;
    }

    // clear RV csr
    clear_csr(mstatus, MSTATUS_MIE);
    clear_csr(mie, MIE_MSIE);

    if (!pass) {
        uint32_t dbg_mstatus = (uint32_t)read_csr(mstatus);
        uint32_t dbg_mie = (uint32_t)read_csr(mie);
        uint32_t dbg_mip = (uint32_t)read_csr(mip);
        printf_("DBG: mstatus=0x%08x mie=0x%08x mip=0x%08x mepc=0x%08x\n",
                dbg_mstatus, dbg_mie, dbg_mip, g_irq_mepc);
        set_npu_error();
    }

    if (pass) {
        printf_("PASS: software irq single-shot flow verified\n");
        set_npu_done();
    }

    return 0;
}
