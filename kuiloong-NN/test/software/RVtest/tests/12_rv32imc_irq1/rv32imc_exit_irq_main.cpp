#include <stdint.h>
#include "printf.hpp"
#include "encoding.h"
#include "hazard3_irq.h"
#include "uart.hpp"

#define TB_IO_BASE 0x4001E000u
#define TB_EXT_ENA (TB_IO_BASE + 0x100u)
#define TB_EXT_IRQ (TB_IO_BASE + 0x104u)
#define TB_EXT_CLR (TB_IO_BASE + 0x10cu)

#define MCAUSE_INTERRUPT_BIT 0x80000000u
#define MCAUSE_CODE_MASK 0x7fffffffu
#define MCAUSE_MACHINE_EXTERNAL 11u

#define EXT_IRQ_NUM 32u

static volatile uint32_t g_irq_enter_count = 0;
static volatile uint32_t g_irq_handler_done = 0;
static volatile uint32_t g_irq_mcause = 0;
static volatile uint32_t g_irq_mepc = 0;
static volatile uint32_t g_irq_mip = 0;
static volatile uint32_t g_irq_seen_mask = 0;
static volatile uint32_t g_irq_printed_mask = 0;
static volatile uint32_t g_irq_last_pending = 0;
static volatile uint32_t g_irq_multi_pending_seen = 0;
static volatile uint32_t g_irq_nested_seen = 0;
static volatile uint32_t g_irq_depth = 0;
static volatile uint32_t g_irq_max_depth = 0;
static volatile uint32_t g_irq_bit_count[EXT_IRQ_NUM] = {0};

typedef void (*irq_handler_t)(void);

#define DEFINE_EXT_IRQ_HANDLER(n) \
    static void ext_irq_handler_##n(void) { ext_irq_common((n)); }

static void ext_irq_common(uint32_t irq) {
    volatile uint32_t spin;
    uint32_t pending;

    g_irq_depth++;
    if (g_irq_depth > g_irq_max_depth) {
        g_irq_max_depth = g_irq_depth;
    }
    if (g_irq_depth > 1u) {
        g_irq_nested_seen = 1u;
    }

    g_irq_enter_count++;
    g_irq_mcause = (uint32_t)read_csr(mcause);
    g_irq_mepc = (uint32_t)read_csr(mepc);
    g_irq_mip = (uint32_t)read_csr(mip);

    pending = REG_READ(TB_EXT_IRQ);
    g_irq_last_pending = pending;
    if ((pending & (pending - 1u)) != 0u) {
        g_irq_multi_pending_seen = 1u;
    }

    g_irq_bit_count[irq]++;
    g_irq_seen_mask |= (1u << irq);
    if ((g_irq_printed_mask & (1u << irq)) == 0u) {
        printf_("EXT IRQ bit %u handled\n", irq);
        g_irq_printed_mask |= (1u << irq);
    }

    REG_WRITE(TB_EXT_CLR, 1u << irq);

    // // Keep handler active briefly to expose preemption window for nesting.
    // for (spin = 0u; spin < 1024u; spin++) {
    //     asm volatile("nop");
    // }

    g_irq_depth--;
}

DEFINE_EXT_IRQ_HANDLER(0)
DEFINE_EXT_IRQ_HANDLER(1)
DEFINE_EXT_IRQ_HANDLER(2)
DEFINE_EXT_IRQ_HANDLER(3)
DEFINE_EXT_IRQ_HANDLER(4)
DEFINE_EXT_IRQ_HANDLER(5)
DEFINE_EXT_IRQ_HANDLER(6)
DEFINE_EXT_IRQ_HANDLER(7)
DEFINE_EXT_IRQ_HANDLER(8)
DEFINE_EXT_IRQ_HANDLER(9)
DEFINE_EXT_IRQ_HANDLER(10)
DEFINE_EXT_IRQ_HANDLER(11)
DEFINE_EXT_IRQ_HANDLER(12)
DEFINE_EXT_IRQ_HANDLER(13)
DEFINE_EXT_IRQ_HANDLER(14)
DEFINE_EXT_IRQ_HANDLER(15)
DEFINE_EXT_IRQ_HANDLER(16)
DEFINE_EXT_IRQ_HANDLER(17)
DEFINE_EXT_IRQ_HANDLER(18)
DEFINE_EXT_IRQ_HANDLER(19)
DEFINE_EXT_IRQ_HANDLER(20)
DEFINE_EXT_IRQ_HANDLER(21)
DEFINE_EXT_IRQ_HANDLER(22)
DEFINE_EXT_IRQ_HANDLER(23)
DEFINE_EXT_IRQ_HANDLER(24)
DEFINE_EXT_IRQ_HANDLER(25)
DEFINE_EXT_IRQ_HANDLER(26)
DEFINE_EXT_IRQ_HANDLER(27)
DEFINE_EXT_IRQ_HANDLER(28)
DEFINE_EXT_IRQ_HANDLER(29)
DEFINE_EXT_IRQ_HANDLER(30)
DEFINE_EXT_IRQ_HANDLER(31)

static const irq_handler_t g_ext_irq_handlers[EXT_IRQ_NUM] = {
    ext_irq_handler_0,  ext_irq_handler_1,  ext_irq_handler_2,  ext_irq_handler_3,
    ext_irq_handler_4,  ext_irq_handler_5,  ext_irq_handler_6,  ext_irq_handler_7,
    ext_irq_handler_8,  ext_irq_handler_9,  ext_irq_handler_10, ext_irq_handler_11,
    ext_irq_handler_12, ext_irq_handler_13, ext_irq_handler_14, ext_irq_handler_15,
    ext_irq_handler_16, ext_irq_handler_17, ext_irq_handler_18, ext_irq_handler_19,
    ext_irq_handler_20, ext_irq_handler_21, ext_irq_handler_22, ext_irq_handler_23,
    ext_irq_handler_24, ext_irq_handler_25, ext_irq_handler_26, ext_irq_handler_27,
    ext_irq_handler_28, ext_irq_handler_29, ext_irq_handler_30, ext_irq_handler_31,
};

int main(int argc, char *argv[]) {
    uint32_t timeout;
    uint32_t settle_timeout;
    uint32_t cause_interrupt;
    uint32_t cause_code;
    uint32_t i;
    int pass = 1;

    (void)argc;
    (void)argv;

    printf_("12_rv32imc_irq external irq test begin\n");

    for (i = 0u; i < EXT_IRQ_NUM; i++) {
        h3irq_set_handler(i, g_ext_irq_handlers[i]);
        h3irq_enable(i, true);
        h3irq_set_priority(i, i & 0x0fu);
    }

    external_irq_enable(true);
    global_irq_enable(true);
    printf_("hazard3 irq setup done: mie=0x%08x mstatus=0x%08x\n",
            (uint32_t)read_csr(mie), (uint32_t)read_csr(mstatus));

    printf_("waiting RTL external irq stimulus from TB_EXT_IRQ=0x%08x\n", (uint32_t)TB_EXT_IRQ);

    printf_("set TB_EXT_ENA=0x%08x\n", (uint32_t)REG_READ(TB_EXT_ENA));
    REG_WRITE(TB_EXT_ENA, 0xFFFFFFFFu);

    timeout = 8000000u;
    while (g_irq_enter_count == 0u && timeout > 0u) {
	    printf_("wait irq in timeout 0x%08x\n", timeout);
        timeout--;
    }

    g_irq_handler_done = (g_irq_enter_count != 0u) ? 1u : 0u;

    settle_timeout = 2000000u;
    while (settle_timeout > 0u) {
        settle_timeout--;
    }

    external_irq_enable(false);
    global_irq_enable(false);

    cause_interrupt = g_irq_mcause & MCAUSE_INTERRUPT_BIT;
    cause_code = g_irq_mcause & MCAUSE_CODE_MASK;

    if (timeout == 0u && g_irq_enter_count == 0u) {
        printf_("FAIL: external irq timeout, no interrupt observed\n");
        pass = 0;
    }
    if (cause_interrupt == 0u || cause_code != MCAUSE_MACHINE_EXTERNAL) {
        printf_("FAIL: external irq mcause=0x%08x expect code=%u\n",
                g_irq_mcause, MCAUSE_MACHINE_EXTERNAL);
        pass = 0;
    }
    if (g_irq_seen_mask == 0u) {
        printf_("FAIL: no external irq bit was dispatched\n");
        pass = 0;
    }
    if (g_irq_multi_pending_seen == 0u) {
        printf_("FAIL: no simultaneous multi-bit pending observed on TB_EXT_IRQ\n");
        pass = 0;
    }
    if (g_irq_nested_seen == 0u && _external_irq_entry_count < 2u) {
        printf_("FAIL: no nested external irq observed (depth=%u, eirq_entry=%u)\n",
                g_irq_max_depth, _external_irq_entry_count);
        pass = 0;
    }

    printf_("summary: enter_count=%u handler_done=%u max_depth=%u eirq_entry=%u nested=%u seen_mask=0x%08x last_pending=0x%08x\n",
            g_irq_enter_count,
            g_irq_handler_done,
            g_irq_max_depth,
            _external_irq_entry_count,
            g_irq_nested_seen,
            g_irq_seen_mask,
            g_irq_last_pending);
    for (i = 0u; i < EXT_IRQ_NUM; i++) {
        if (g_irq_bit_count[i] != 0u) {
            printf_("irq[%u] count=%u\n", i, g_irq_bit_count[i]);
        }
    }

    if (!pass) {
        uint32_t dbg_mstatus = (uint32_t)read_csr(mstatus);
        uint32_t dbg_mie = (uint32_t)read_csr(mie);
        uint32_t dbg_mip = (uint32_t)read_csr(mip);
        printf_("DBG: mstatus=0x%08x mie=0x%08x mip=0x%08x mepc=0x%08x\n",
                dbg_mstatus, dbg_mie, dbg_mip, g_irq_mepc);
    }

    if (pass) {
        printf_("PASS: hazard3 external irq nesting flow verified\n");
    }

    asm("ebreak;");
    return pass ? 0 : 1;
}
