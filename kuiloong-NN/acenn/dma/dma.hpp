#ifndef __DMA_HPP__
#define __DMA_HPP__

#include <stdint.h>
#include <stdbool.h>

// DMA 通道号定义
typedef enum {
    DMA_CH1 = 1,
    DMA_CH2,
    DMA_CH3,
    DMA_CH4
} DMA_Channel;

// DMA 配置结构体
typedef struct {
    uint32_t src_addr;
    uint32_t dst_addr;
    uint16_t transfer_count;
} DMA_Config;

typedef void (*DMA_IrqCallback)(DMA_Channel channel);

// 初始化并启动 DMA 传输
void dma_transfer_start(DMA_Channel channel, const DMA_Config* config);

// 启动 DMA 后立即返回，完成事件由 dma_irq_handler 捕获
void dma_transfer_start_async(DMA_Channel channel, const DMA_Config* config);

// 初始化 DMA 中断源和系统外部中断 pending/enable
void dma_irq_init(void);

void dma_irq_set_callback(DMA_IrqCallback callback);

// 外部中断 bit[8] 的处理函数，用户的 IRQ 分发入口应调用它
void dma_irq_handler(void);

uint32_t dma_irq_pending(void);

bool dma_transfer_done(DMA_Channel channel);

void dma_transfer_clear_done(DMA_Channel channel);

// 等待 ISR 设置完成标志；需要先安装并打开 CPU 外部中断
void dma_transfer_wait_irq(DMA_Channel channel);

#ifdef ACENN_DMA_USE_HAZARD3_IRQ
void dma_irq_install_hazard3(void);
#endif

#if 0
// Legacy SRAM ownership controls; current DMA1 path does not use them.
// SRAM 块选择
typedef enum {
    SRAM_BLOCK2 = 0,
    SRAM_BLOCK3
} SRAM_Block;

// 传输方向
typedef enum {
    MCU_TO_NPU = 0,
    NPU_TO_MCU
} TransferDirection;

// SRAM 方向控制函数
void sram_transfer_control(SRAM_Block block, TransferDirection dir);
#endif

// weight load func
void slice_weights_init(uint32_t slice_lma_start, uint32_t slice_vma_start, uint32_t slice_size);

#endif // __DMA_HPP__
