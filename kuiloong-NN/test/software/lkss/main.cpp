// ----- kuiloong
#include "kuiloong.hpp"
#include "testdata.hpp"
// component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "stdlib/ctrl_reg.hpp"
#include "vector/vmv.hpp"


#define SRAM1_BASE_ADDR 0x20010000
#define SRAM2_BASE_ADDR 0x20020000
#define OUTPUT_OFFSET_SLICE1 0x0000
#define OUTPUT_OFFSET_SLICE2 0x0200
#define OUTPUT_OFFSET_SLICE3 0x02c0
#define OUTPUT_OFFSET_SLICE4 0x03c0
#define OUTPUT_OFFSET_SLICE5 0x04c0
#define OUTPUT_OFFSET_SLICE6 0x05c0
#define OUTPUT_OFFSET_SLICE7 0x06c0
#define OUTPUT_OFFSET_SLICE8 0x0700
#define OUTPUT_OFFSET_SLICE9 0x0760

// DMA 通道号定义
typedef enum {
    DMA_CH1 = 1,
    DMA_CH2,
    DMA_CH3,
    DMA_CH4,
    DMA_CH5,
    DMA_CH6,
    DMA_CH7,
    DMA_CH8
} DMA_Channel;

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

// DMA 配置结构体
typedef struct {
    uint32_t src_addr;
    uint32_t dst_addr;
    uint16_t transfer_count;
} DMA_Config;


#define Printf printf_
// 寄存器访问宏
#define REG32(addr) (*(volatile uint32_t *)(addr))

// DMA 寄存器基地址和偏移量
#define DMA_BASE_ADDR         0x40019C00
#define DMA_CHANNEL_OFFSET    0x18

// 寄存器偏移定义
#define DMA_CTRL_REG_OFFSET   0x00
#define DMA_TRIG_REG_OFFSET   0x04
#define DMA_SRC_ADDR_OFFSET   0x10
#define DMA_DST_ADDR_OFFSET   0x14
#define DMA_COUNT_REG_OFFSET  0x0C

// 全局控制寄存器偏移
#define DMA_GLOBAL_CTRL_REG   0xC0
#define DMA_IRQ_CONFIG_REG    0xC4
#define DMA_IRQ_READ_REG      0xC8

// 更新配置值 (根据补充信息)
#define DMA_FIXED_CTRL_VALUE  0x0AF1      // 控制寄存器固定值
#define DMA_FIXED_TRIG_VALUE  (0x1 << 31) // 软件触发 (最高位设为1)
#define DMA_IRQ_ENABLE_MASK   0x000001FF  // 使能所有通道中断

// SRAM 控制寄存器
#define NPU_CTRL_REG         0x4001E000

void dma_transfer_start(DMA_Channel channel, const DMA_Config* config) {
    // 验证通道号有效性 (1-8)
    if (channel < DMA_CH1 || channel > DMA_CH8) return;
    
    // 计算通道基地址
    uint32_t channel_base = DMA_BASE_ADDR + (channel - 1) * DMA_CHANNEL_OFFSET;
    
    // 配置全局中断
    REG32(DMA_BASE_ADDR + DMA_IRQ_CONFIG_REG) = DMA_IRQ_ENABLE_MASK;
    
    // 配置传输参数
    REG32(channel_base + DMA_COUNT_REG_OFFSET) = config->transfer_count + 1;
    REG32(channel_base + DMA_SRC_ADDR_OFFSET) = config->src_addr;
    REG32(channel_base + DMA_DST_ADDR_OFFSET) = config->dst_addr;
    
    // 配置触发方式 (软件触发)
    REG32(channel_base + DMA_TRIG_REG_OFFSET) = DMA_FIXED_TRIG_VALUE;
    
    // 配置控制寄存器
    REG32(channel_base + DMA_CTRL_REG_OFFSET) = DMA_FIXED_CTRL_VALUE;
    
    // 使能全局 DMA
    REG32(DMA_BASE_ADDR + DMA_GLOBAL_CTRL_REG) = 0x01;
}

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

void dma_is_finished(void) {
    while(1){
        if((REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) & 0xff) != 0)
        {REG32(DMA_BASE_ADDR + DMA_IRQ_READ_REG) = 0xFF;break;}
    }

}

// 从链接脚本中引入符号（链接器自动提供地址和大小）
extern uint8_t __slice1_lma_start[], __slice1_vma_start[];
extern uint32_t __slice1_size;
extern uint8_t __slice2_lma_start[], __slice2_vma_start[];
extern uint32_t __slice2_size;
extern uint8_t __slice3_lma_start[], __slice3_vma_start[];
extern uint32_t __slice3_size;
extern uint8_t __slice4_lma_start[], __slice4_vma_start[];
extern uint32_t __slice4_size;
extern uint8_t __slice5_lma_start[], __slice5_vma_start[];
extern uint32_t __slice5_size;
extern uint8_t __slice6_lma_start[], __slice6_vma_start[];
extern uint32_t __slice6_size;
extern uint8_t __slice7_lma_start[], __slice7_vma_start[];
extern uint32_t __slice7_size;
extern uint8_t __slice8_lma_start[], __slice8_vma_start[];
extern uint32_t __slice8_size;
extern uint8_t __slice9_lma_start[], __slice9_vma_start[];
extern uint32_t __slice9_size;

// 直接设置mscratch寄存器的值，不关心旧值
static inline void set_mscratch(int value) {
    __asm__ __volatile__(
        "csrw mscratch, %0"  // 将value写入mscratch寄存器
        :                   // 无输出参数
        : "r" ((uint32_t)value)  // 输入：要设置的值（强转为32位）
        : "memory"          // 确保内存可见性，避免编译器优化导致异常
    );
}

// 声明
void setup_dma_next(DMA_Config *cfg, int slice_id);
int8_t* get_input_addr(int slice_n);
int8_t* model_inference(int8_t* input_data,int slice_n);
uint32_t get_output_addr(int slice_n);
uint32_t get_output_lens(int slice_n);
bool slice_output_move(uint32_t cache_data_from, uint32_t cache_data_to, int len);




__attribute__((section(".setup_c_section"))) int setup(int arg) {
	volatile int arg_value = arg;
	if(arg_value == 1){
		// DMA
		DMA_Config dma_cfg;

		dma_cfg.src_addr = (uint32_t)&__slice1_lma_start;
		dma_cfg.dst_addr = (uint32_t)&__slice1_vma_start;
		dma_cfg.transfer_count = (uint16_t)((uint32_t)&__slice1_size / 4);

		dma_transfer_start(DMA_CH1, &dma_cfg);
		dma_is_finished();

		sram_transfer_control(SRAM_BLOCK2, MCU_TO_NPU);
		arg_value += 1;
	}

	/* DMA REG operate
	// DMA_CTMS0
	// REG32(0x40019C0C) = 0x32;
	// if(REG32(0x40019C0C) != 0x32)
	// 	REG32(0x40019C0C) = 0x33;
	*/

	/* DMA start and wait example
	// DMA_Config dma_cfg = {
	// 	.src_addr = 0x00004000,   // 源地址 (SRAM)
	// 	.dst_addr = 0x20010000,   // 目标地址 (外设)
	// 	.transfer_count = 0x8000    // 传输数量
	// };
	// dma_transfer_start(DMA_CH1, &dma_cfg);
	// dma_is_finished();
	*/
	
	/* sram switch example
	// sram_transfer_control(SRAM_BLOCK2, MCU_TO_NPU);
	// sram_transfer_control(SRAM_BLOCK2, NPU_TO_MCU);
	// sram_transfer_control(SRAM_BLOCK3, MCU_TO_NPU);
	// sram_transfer_control(SRAM_BLOCK3, NPU_TO_MCU);
	*/
	return arg_value;
}


int main(int arg)
{
	// get arg reg
	volatile int slice_n = arg - 1;
	int8_t *input_data = NULL;
	// switch anathor SRAM to MCU clk
	if(slice_n & 0x1){
		sram_transfer_control(SRAM_BLOCK3, NPU_TO_MCU);
		set_mscratch(0);
	}
	else
	{
		sram_transfer_control(SRAM_BLOCK2,NPU_TO_MCU);
		set_mscratch(1);
	}
	
	// 获取slice输入数据指针
	input_data = get_input_addr(slice_n);

	// send DMA req, transfer next slice weight data
	DMA_Config dma_cfg;
	setup_dma_next(&dma_cfg, slice_n);
	dma_transfer_start(DMA_CH1, &dma_cfg);

	// ----------------------------- real npu main process start -----------------------------
	// slice run

	malloc_initial();
	
	int8_t* output_data = model_inference(input_data, slice_n);
	
	// ----------------------------- real npu main process end -----------------------------

	// wait for anathor SRAM back NPU clk
	dma_is_finished();

	uint32_t cache_output_addr = get_output_addr(slice_n);
	uint32_t cache_output_lens = get_output_lens(slice_n);
	bool result = slice_output_move((uint32_t)output_data, cache_output_addr, cache_output_lens);

	// 中转数据缓存
	if(slice_n & 0x1){
		sram_transfer_control(SRAM_BLOCK3, MCU_TO_NPU);
		bool result = slice_output_move(SRAM1_BASE_ADDR, SRAM2_BASE_ADDR, 4096);
	}
	else
	{
		sram_transfer_control(SRAM_BLOCK2, MCU_TO_NPU);
		bool result = slice_output_move(SRAM2_BASE_ADDR, SRAM1_BASE_ADDR, 4096);
	}

	if(slice_n == 9){
		npu_finish();
		// while(1){
		// 		npu_error();
		// };
	}

	set_zero_heap_initialized();
	return slice_n + 2;
}

void setup_dma_next(DMA_Config *cfg, int slice_id)
{
	if (slice_id == 1) {
        cfg->src_addr = (uint32_t)&__slice2_lma_start;
        cfg->dst_addr = (uint32_t)&__slice2_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice2_size / 4);
    } else if (slice_id == 2) {
        cfg->src_addr = (uint32_t)&__slice3_lma_start;
        cfg->dst_addr = (uint32_t)&__slice3_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice3_size / 4);
    } else if (slice_id == 3) {
        cfg->src_addr = (uint32_t)&__slice4_lma_start;
        cfg->dst_addr = (uint32_t)&__slice4_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice4_size / 4);
    } else if (slice_id == 4) {
        cfg->src_addr = (uint32_t)&__slice5_lma_start;
        cfg->dst_addr = (uint32_t)&__slice5_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice5_size / 4);
    } else if (slice_id == 5) {
        cfg->src_addr = (uint32_t)&__slice6_lma_start;
        cfg->dst_addr = (uint32_t)&__slice6_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice6_size / 4);
    } else if (slice_id == 6) {
        cfg->src_addr = (uint32_t)&__slice7_lma_start;
        cfg->dst_addr = (uint32_t)&__slice7_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice7_size / 4);
    } else if (slice_id == 7) {
        cfg->src_addr = (uint32_t)&__slice8_lma_start;
        cfg->dst_addr = (uint32_t)&__slice8_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice8_size / 4);
    } else if (slice_id == 8) {
        cfg->src_addr = (uint32_t)&__slice9_lma_start;
        cfg->dst_addr = (uint32_t)&__slice9_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice9_size / 4);
	} else if (slice_id == 9) {
        cfg->src_addr = (uint32_t)&__slice9_lma_start;
        cfg->dst_addr = (uint32_t)&__slice9_vma_start;
        cfg->transfer_count = (uint16_t)((uint32_t)&__slice9_size / 4);
    } else {
        cfg->src_addr = 0;
        cfg->dst_addr = 0;
        cfg->transfer_count = 0;
    }
}


int8_t* get_input_addr(int slice_n){
	if(slice_n == 1){
		return (int8_t *)model_dense_MatMul_input;
	}
	else if(slice_n == 2){
		return (int8_t *)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 3){
		return (int8_t *)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 4){
		return (int8_t *)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 5){
		return (int8_t *)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 6){
		return (int8_t *)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 7){
		return (int8_t *)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE2);
	}
	else if(slice_n == 8){
		return (int8_t *)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE2);
	}
	else if(slice_n == 9){
		return (int8_t *)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE2);
	}
}


// int8_t* model_inference(int8_t *input_data, int slice_n){
int8_t* model_inference(int8_t* input_data, int slice_n){

	if (slice_n == 1){
		int8_t *input_0 = input_data;
		int8_t *input_1 = (int8_t *)malloc(512 * sizeof(int8_t));

		input_1 = main_slice1(input_0);
		return input_1;
	}
	else if (slice_n == 2)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_2 = (int8_t *)malloc(512 * sizeof(int8_t));

		output_matrix_2 = main_slice2(input_1);
		return output_matrix_2;
	}
	else if (slice_n == 3)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_3 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_3 = main_slice3(input_1);
		return output_matrix_3;
	}
	else if (slice_n == 4)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_4 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_4 = main_slice4(input_1);
		return output_matrix_4;
	}
	else if (slice_n == 5)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_5 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_5 = main_slice5(input_1);
		return output_matrix_5;
	}
	else if (slice_n == 6)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_6 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_6 = main_slice6(input_1);
		return output_matrix_6;
	}
	else if (slice_n == 7)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_7  = (int8_t *)malloc(128 * sizeof(int8_t));

		output_matrix_7 = main_slice7(input_1+192, input_1);
		return output_matrix_7;
	}
	else if (slice_n == 8)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_8  = (int8_t *)malloc(128 * sizeof(int8_t));

		output_matrix_8 = main_slice8(input_1+192, input_1+32);
		return output_matrix_8;
	}
	else if (slice_n == 9)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_9  = (int8_t *)malloc(128 * sizeof(int8_t));

		output_matrix_9 = main_slice9(input_1+192, input_1+64);
		return output_matrix_9;
	}
}


uint32_t get_output_addr(int slice_n){
	if(slice_n == 1){
		return (uint32_t)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 2){
		return (uint32_t)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE2);
	}
	else if(slice_n == 3){
		return (uint32_t)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE3);
	}
	else if(slice_n == 4){
		return (uint32_t)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE4);
	}
	else if(slice_n == 5){
		return (uint32_t)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE5);
	}
	else if(slice_n == 6){
		return (uint32_t)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE6);
	}
	else if(slice_n == 7){
		return (uint32_t)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE7);
	}
	else if(slice_n == 8){
		return (uint32_t)(SRAM2_BASE_ADDR + OUTPUT_OFFSET_SLICE8);
	}
	else if(slice_n == 9){
		return (uint32_t)(SRAM1_BASE_ADDR + OUTPUT_OFFSET_SLICE9);
	}
}

uint32_t get_output_lens(int slice_n){
	if(slice_n == 1){
		return (uint32_t)(OUTPUT_OFFSET_SLICE2 - OUTPUT_OFFSET_SLICE1);
	}
	else if(slice_n == 2){
		return (uint32_t)(OUTPUT_OFFSET_SLICE3 - OUTPUT_OFFSET_SLICE2);
	}
	else if(slice_n == 3){
		return (uint32_t)(OUTPUT_OFFSET_SLICE4 - OUTPUT_OFFSET_SLICE3);
	}
	else if(slice_n == 4){
		return (uint32_t)(OUTPUT_OFFSET_SLICE5 - OUTPUT_OFFSET_SLICE4);
	}
	else if(slice_n == 5){
		return (uint32_t)(OUTPUT_OFFSET_SLICE6 - OUTPUT_OFFSET_SLICE5);
	}
	else if(slice_n == 6){
		return (uint32_t)(OUTPUT_OFFSET_SLICE7 - OUTPUT_OFFSET_SLICE6);
	}
	else if(slice_n == 7){
		return (uint32_t)(OUTPUT_OFFSET_SLICE8 - OUTPUT_OFFSET_SLICE7);
	}
	else if(slice_n == 8){
		return (uint32_t)(OUTPUT_OFFSET_SLICE9 - OUTPUT_OFFSET_SLICE8);
	}
	else if(slice_n == 9){
		return (uint32_t)(256);
	}
}



bool slice_output_move(uint32_t cache_data_from, uint32_t cache_data_to, int len){
	bool result = vector_mv_cache(cache_data_from, cache_data_to, len);
	ACENN_DEBUG("move success!");
	return result;
}