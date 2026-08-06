// main.cpp - 主程序入口
#include "kuiloong.hpp"
// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

#define Printf printf_

void system_init() {
	// 初始化系统组件
	ACENN_DEBUG("System initialization...");
	DMA_Config dma_config;
	dma_config.src_addr = 0x00004000; // 示例源地址
	dma_config.dst_addr = 0x20040000; // 示例目的地址
	dma_config.transfer_count = 4000; // 示例传输大小
	dma_transfer_start(DMA_CH1, &dma_config);
}

int main()
{

	system_init();
	ACENN_DEBUG("Kuiloong sys started!");
	malloc_initial();
	ACENN_DEBUG("Allocating input buffers...");
	
	// 输入0: input_1_processed
	// 原始维度: 1 x 640, 原始大小: 640
	// 对齐维度: 1 x 640, 对齐大小: 640 (16字节对齐)
	ACENN_DEBUG("Allocate init over!");
	int8_t *input_0 = (int8_t *)malloc(16*640 * sizeof(int8_t));
	for(int j = 0; j < 640; j++){
		input_0[j] = (int8_t)(j % 256); // 测试数据填充
	}

	// 调用主图函数
	ACENN_DEBUG("Calling main_graph()...");
	int8_t *final_output = main_graph(input_0);
	
	// 输出结果验证
	ACENN_DEBUG("Final output received!");
	// TODO: 验证输出结果
	
	// 释放内存
	free(final_output);
	free(input_0);

	// 结束 NPU 运行
	ACENN_DEBUG("kuiloongNN execution completed!");	
    finish_npu();
}
