// main.cpp - DAG主程序入口
// 自动生成 - 由 generate_batch.py 生成

#include "kuiloong.hpp"
// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

extern uint8_t __common_lma_end__[];

void system_init() {
	// 初始化系统组件
	
	const uint32_t common_lma_start = 0x00046000;
	const uint32_t common_vma_start = 0x2000E000;
	uint32_t common_bytes = (uint32_t)(uintptr_t)__common_lma_end__ - common_lma_start;
	uint32_t transfer_words = (common_bytes + 3U) / 4U;
	
	DMA_Config dma_config;
	dma_config.src_addr = common_lma_start;
	dma_config.dst_addr = common_vma_start;
	dma_config.transfer_count = (uint16_t)transfer_words;
	dma_transfer_start(DMA_CH1, &dma_config);
	ACENN_DEBUG("DMA init copy: bytes=%u, words=%u, src=0x%x, dst=0x%x",
		common_bytes, transfer_words, dma_config.src_addr, dma_config.dst_addr);
	ACENN_DEBUG("System initialized!");
}
int main()
{
	system_init();
	ACENN_DEBUG("Kuiloong DAG sys started!");
	malloc_initial();
	ACENN_DEBUG("Allocating input buffers...");
	// 输入0: global input 0
	ACENN_DEBUG("Allocate init over!");
	int8_t *input_0 = (int8_t *)malloc(2400 * sizeof(int8_t));
	for(int j = 0; j < 2400; j++){
		input_0[j] = (int8_t)(j % 256);
	}
	// 输入1: global input 1
	ACENN_DEBUG("Allocate init over!");
	int8_t *input_1 = (int8_t *)malloc(512 * sizeof(int8_t));
	for(int j = 0; j < 512; j++){
		input_1[j] = (int8_t)(j % 256);
	}

	ACENN_DEBUG("Calling main_graph()...");
	int8_t *final_output = main_graph(input_0, input_1);

	// 输出结果验证
	ACENN_DEBUG("Final output received!");
	// TODO: 验证输出结果

	// 释放内存
	free(final_output);
	// main_graph transfers input ownership to the last entry consumer.

	ACENN_DEBUG("kuiloongNN DAG execution completed!");

    finish_npu();
}
