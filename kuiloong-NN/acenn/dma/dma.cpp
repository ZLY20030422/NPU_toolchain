#ifndef __DMA_CPP__
#define __DMA_CPP__

#include "dma.hpp"
#include "stdlib/ctrl_reg.hpp"

#ifdef ACENN_DMA_USE_HAZARD3_IRQ
#include "common/hazard3_irq.h"
#endif

// 寄存器访问宏
#define REG32(addr) (*(volatile uint32_t *)(addr))

// DMA 寄存器基地址和偏移量
#define DMA_BASE_ADDR         0x40019E00
#define DMA_CHANNEL_OFFSET    0x14

// 寄存器偏移定义
#define DMA_CTRL_REG_OFFSET   0x00  // CCRn
#define DMA_TRIG_REG_OFFSET   0x04  // RENn
#define DMA_COUNT_REG_OFFSET  0x08  // CTMSn, in 32-bit words
#define DMA_SRC_ADDR_OFFSET   0x0C  // SADRn
#define DMA_DST_ADDR_OFFSET   0x10  // DADRn

// 全局控制寄存器偏移
#define DMA_GLOBAL_CTRL_REG   0x50
#define DMA_IRQ_CONFIG_REG    0x54
#define DMA_IRQ_READ_REG      0x58

#define DMA_CHANNEL_MASK      0x0F

// DMA1_CCRx: word->word, src/dst increment, single-round, enable, decompress off.
#define DMA_FIXED_CTRL_VALUE  0x0A51
#define DMA_FIXED_TRIG_VALUE  (0x1 << 31) // 软件触发 (最高位设为1)

// SRAM 控制寄存器
#define NPU_CTRL_REG         0x4001E000

static volatile uint32_t g_dma_done_mask = 0;
static DMA_IrqCallback g_dma_irq_callback = 0;

static bool dma_channel_valid(DMA_Channel channel) {
    return channel >= DMA_CH1 && channel <= DMA_CH4;
}

static uint32_t dma_channel_mask(DMA_Channel channel) {
    return (uint32_t)1U << (channel - 1);
}

static void dma_wait_done(DMA_Channel channel) {
    uint32_t channel_mask = dma_channel_mask(channel);
    while ((REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) & channel_mask) == 0U) {
    }
    REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) = channel_mask;
    REG32(CTRL_REG_EXT_IRQ_PENDING) = CTRL_EXT_IRQ_DMA_DONE_MASK;
}

static bool dma_configure_and_trigger(DMA_Channel channel, const DMA_Config* config) {
    if (!dma_channel_valid(channel)) return false;
    if (config == 0 || config->transfer_count == 0) return false;
    
    // 计算通道基地址
    uint32_t channel_base = DMA_BASE_ADDR + (channel - 1) * DMA_CHANNEL_OFFSET;
    uint32_t channel_mask = dma_channel_mask(channel);
    
    // DMA_CTRL.EN must be high before programming CTMS on this hardware.
    REG32(DMA_BASE_ADDR + DMA_GLOBAL_CTRL_REG) = 0x01;

    // 清除当前通道旧完成标志，并打开当前通道完成中断/标志
    g_dma_done_mask &= ~channel_mask;
    REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) = channel_mask;
    REG32(DMA_BASE_ADDR + DMA_IRQ_CONFIG_REG) =
        (REG32(DMA_BASE_ADDR + DMA_IRQ_CONFIG_REG) | channel_mask) & DMA_CHANNEL_MASK;
    
    // 配置传输参数
    REG32(channel_base + DMA_COUNT_REG_OFFSET) = config->transfer_count;
    REG32(channel_base + DMA_SRC_ADDR_OFFSET) = config->src_addr;
    REG32(channel_base + DMA_DST_ADDR_OFFSET) = config->dst_addr;

    // 配置控制寄存器
    REG32(channel_base + DMA_CTRL_REG_OFFSET) = DMA_FIXED_CTRL_VALUE;

    // 最后写 SW_TRIG 发起软件请求
    REG32(channel_base + DMA_TRIG_REG_OFFSET) = DMA_FIXED_TRIG_VALUE;

    return true;
}

void dma_transfer_start(DMA_Channel channel, const DMA_Config* config) {
    if (!dma_configure_and_trigger(channel, config)) return;

    dma_wait_done(channel);
}

void dma_transfer_start_async(DMA_Channel channel, const DMA_Config* config) {
    if (!dma_channel_valid(channel)) return;
    if (config == 0 || config->transfer_count == 0) return;

    // 清系统 pending，打开 controller_register 外部中断 bit[8]。
    REG32(CTRL_REG_EXT_IRQ_PENDING) = CTRL_EXT_IRQ_DMA_DONE_MASK;
    REG32(CTRL_REG_EXT_IRQ_ENABLE) =
        REG32(CTRL_REG_EXT_IRQ_ENABLE) | CTRL_EXT_IRQ_DMA_DONE_MASK;

    dma_configure_and_trigger(channel, config);
}

void dma_irq_init(void) {
    g_dma_done_mask = 0;
    g_dma_irq_callback = 0;

    REG32(DMA_BASE_ADDR + DMA_GLOBAL_CTRL_REG) = 0x01;
    REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) = DMA_CHANNEL_MASK;
    REG32(DMA_BASE_ADDR + DMA_IRQ_CONFIG_REG) = 0x00;

    REG32(CTRL_REG_EXT_IRQ_PENDING) = CTRL_EXT_IRQ_DMA_DONE_MASK;
    REG32(CTRL_REG_EXT_IRQ_ENABLE) =
        REG32(CTRL_REG_EXT_IRQ_ENABLE) | CTRL_EXT_IRQ_DMA_DONE_MASK;
}

void dma_irq_set_callback(DMA_IrqCallback callback) {
    g_dma_irq_callback = callback;
}

void dma_irq_handler(void) {
    uint32_t pending = REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) &
                       REG32(DMA_BASE_ADDR + DMA_IRQ_CONFIG_REG) &
                       DMA_CHANNEL_MASK;

    if (pending == 0U) {
        REG32(CTRL_REG_EXT_IRQ_PENDING) = CTRL_EXT_IRQ_DMA_DONE_MASK;
        return;
    }

    // 先清 DMA 源中断，再清 controller_register 的外部 pending。
    REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) = pending;
    REG32(CTRL_REG_EXT_IRQ_PENDING) = CTRL_EXT_IRQ_DMA_DONE_MASK;

    g_dma_done_mask |= pending;

    if (g_dma_irq_callback != 0) {
        for (uint32_t index = 0; index < 4; ++index) {
            if ((pending & (1U << index)) != 0U) {
                g_dma_irq_callback((DMA_Channel)(index + 1U));
            }
        }
    }
}

uint32_t dma_irq_pending(void) {
    return REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) & DMA_CHANNEL_MASK;
}

bool dma_transfer_done(DMA_Channel channel) {
    if (!dma_channel_valid(channel)) return false;
    return (g_dma_done_mask & dma_channel_mask(channel)) != 0U;
}

void dma_transfer_clear_done(DMA_Channel channel) {
    if (!dma_channel_valid(channel)) return;

    uint32_t channel_mask = dma_channel_mask(channel);
    g_dma_done_mask &= ~channel_mask;
    REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) = channel_mask;
    REG32(CTRL_REG_EXT_IRQ_PENDING) = CTRL_EXT_IRQ_DMA_DONE_MASK;
}

void dma_transfer_wait_irq(DMA_Channel channel) {
    if (!dma_channel_valid(channel)) return;

    while (!dma_transfer_done(channel)) {
        __asm__ volatile ("wfi");
    }
}

#ifdef ACENN_DMA_USE_HAZARD3_IRQ
void dma_irq_install_hazard3(void) {
    h3irq_set_handler(CTRL_EXT_IRQ_DMA_DONE_NUM, dma_irq_handler);
    h3irq_enable(CTRL_EXT_IRQ_DMA_DONE_NUM, true);
    h3irq_set_priority(CTRL_EXT_IRQ_DMA_DONE_NUM, MAX_PRIORITY);
    external_irq_enable(true);
    global_irq_enable(true);
}
#endif

#if 0
// Legacy SRAM ownership controls; current DMA1 path does not use them.
void sram_transfer_control(SRAM_Block block, TransferDirection dir) {
    volatile uint32_t* sram_ctrl = (volatile uint32_t*)NPU_CTRL_REG;
    
    if (block == SRAM_BLOCK2) {
        if (dir == MCU_TO_NPU) {
            // 对应 sram2_mcu2npu
            *sram_ctrl |= 0x00000021;
            while ((*sram_ctrl & 0x000000A0) != 0x000000A0);
        } else { // NPU_TO_MCU
            // 对应 sram2_npu2mcu
            *sram_ctrl &= 0x00000101;
            while ((*sram_ctrl & 0x00000040) != 0x00000040);
        }
    } else { // SRAM_BLOCK3
        if (dir == MCU_TO_NPU) {
            // 对应 sram3_mcu2npu
            *sram_ctrl |= 0x00000101;
            while ((*sram_ctrl & 0x00000500) != 0x00000500);
        } else { // NPU_TO_MCU
            // 对应 sram3_npu2mcu
            *sram_ctrl &= 0x00000021;
            while ((*sram_ctrl & 0x00000200) != 0x00000200);
        }
    }
}
#endif

void slice_weights_init(uint32_t slice_lma_start, uint32_t slice_vma_start, uint32_t slice_size) {
	// 这里可以添加对 slice1 权重的初始化代码，例如从 flash 加载权重到内存
	// 目前假设权重已经包含在输入数据中，无需额外加载
	if (slice_size == 0) return;
	DMA_Config dma_s1;
	dma_s1.src_addr = (uint32_t)slice_lma_start; // 转换为物理flash偏移
	dma_s1.dst_addr = (uint32_t)slice_vma_start; // 0x20018000
	dma_s1.transfer_count = (slice_size + 3) / 4;
	dma_transfer_start(DMA_CH1, &dma_s1);
}

#endif // __DMA_CPP__
