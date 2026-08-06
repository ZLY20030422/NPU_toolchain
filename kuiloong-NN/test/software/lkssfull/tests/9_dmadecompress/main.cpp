// component
#include "stdint.h"
#include "string.h"
#include "stdlib/config.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

// 测试1: 基本DMA传输测试，原块传输
void test_dma_basic_transfer() {
	ACENN_DEBUG("[Test 1] Basic DMA Transfer - Using static buffers");
	
	const uint16_t data_size = 256;
	
	// 使用静态数组而不是malloc，避免破坏堆结构
	static uint8_t src_buffer[256] __attribute__((aligned(4)));
	static uint8_t dst_buffer[256] __attribute__((aligned(4)));
	
	ACENN_DEBUG("[Test 1] Buffer addresses - SRC: 0x%08X, DST: 0x%08X", 
		(uint32_t)src_buffer, (uint32_t)dst_buffer);
	
	// 初始化源缓冲区数据
	for (uint16_t i = 0; i < data_size; i++) {
		src_buffer[i] = i & 0xFF;
	}
	memset(dst_buffer, 0, data_size);
	
	// 配置DMA传输
	DMA_Config dma_config;
	dma_config.src_addr = (uint32_t)src_buffer;
	dma_config.dst_addr = (uint32_t)dst_buffer;
	dma_config.transfer_count = data_size;
	
	ACENN_DEBUG("DMA Config - SRC: 0x%08X, DST: 0x%08X, Size: %d", 
		dma_config.src_addr, dma_config.dst_addr, dma_config.transfer_count);
	
	dma_transfer_start(DMA_CH1, &dma_config);
	
	// 验证结果
	uint16_t error_count = 0;
	for (uint16_t i = 0; i < data_size; i++) {
		if (src_buffer[i] != dst_buffer[i]) {
			error_count++;
			if (error_count <= 5) {
				ACENN_DEBUG("Mismatch at offset %d: src=0x%02X, dst=0x%02X", 
					i, src_buffer[i], dst_buffer[i]);
			}
		}
	}
	
	ACENN_DEBUG("Result: %s (%d errors)", 
		error_count == 0 ? "PASS" : "FAIL", error_count);
}


// 测试1: 基本DMA传输测试，原块传输
void test_dma_flash_transfer() {
	ACENN_DEBUG("[Test 1] Basic DMA Transfer0");
	
	const uint16_t data_size = 256;
	
	uint32_t src_buffer = FLASH_START + 0x4000;
	uint32_t dst_buffer = GLOBALB_START;
	
	if (src_buffer == NULL || dst_buffer == NULL) {
		ACENN_DEBUG("Memory allocation failed!");
		return;
	}
	
	// 配置DMA传输
	ACENN_DEBUG("[Test 1] Basic DMA Transfer3");
	
	DMA_Config dma_config;
	dma_config.src_addr = src_buffer;
	dma_config.dst_addr = dst_buffer;
	dma_config.transfer_count = data_size;
	
	ACENN_DEBUG("SRC: 0x%08X, DST: 0x%08X, Size: %d", 
		dma_config.src_addr, dma_config.dst_addr, dma_config.transfer_count);
	
	dma_transfer_start(DMA_CH1, &dma_config);
	
	// 等待传输完成
	// for (volatile uint32_t delay = 0; delay < 10000; delay++);
	
	// 验证结果 - 将地址转换为指针进行比较
	uint8_t* src_ptr = (uint8_t*)src_buffer;
	uint8_t* dst_ptr = (uint8_t*)dst_buffer;
	
	uint16_t error_count = 0;
	for (uint16_t i = 0; i < data_size; i++) {
		if (src_ptr[i] != dst_ptr[i]) {
			error_count++;
			if (error_count <= 5) {  // 只打印前5个错误
				ACENN_DEBUG("Mismatch at offset %d: src=0x%02X, dst=0x%02X", 
					i, src_ptr[i], dst_ptr[i]);
			}
		}
	}
	
	ACENN_DEBUG("Result: %s (%d errors)", 
		error_count == 0 ? "PASS" : "FAIL", error_count);
	
	// Flash和SRAM地址不需要free
}


// 测试1: 基本DMA传输测试，原块传输
void test_dma_sram_transfer() {
	ACENN_DEBUG("[Test 1] Basic DMA Transfer0");
	
	const uint16_t data_size = 256;
	
	uint32_t src_buffer = GLOBALB_START;
	uint32_t dst_buffer = FLASH_START + 0x4000;
	
	if (src_buffer == NULL || dst_buffer == NULL) {
		ACENN_DEBUG("Memory allocation failed!");
		return;
	}
	
	// 配置DMA传输
	ACENN_DEBUG("[Test 1] Basic DMA Transfer3");
	
	DMA_Config dma_config;
	dma_config.src_addr = src_buffer;
	dma_config.dst_addr = dst_buffer;
	dma_config.transfer_count = data_size;
	
	ACENN_DEBUG("SRC: 0x%08X, DST: 0x%08X, Size: %d", 
		dma_config.src_addr, dma_config.dst_addr, dma_config.transfer_count);
	
	dma_transfer_start(DMA_CH1, &dma_config);
	
	// 等待传输完成
	// for (volatile uint32_t delay = 0; delay < 10000; delay++);
	
	// 验证结果 - 将地址转换为指针进行比较
	uint8_t* src_ptr = (uint8_t*)src_buffer;
	uint8_t* dst_ptr = (uint8_t*)dst_buffer;
	
	uint16_t error_count = 0;
	for (uint16_t i = 0; i < data_size; i++) {
		if (src_ptr[i] != dst_ptr[i]) {
			error_count++;
			if (error_count <= 5) {  // 只打印前5个错误
				ACENN_DEBUG("Mismatch at offset %d: src=0x%02X, dst=0x%02X", 
					i, src_ptr[i], dst_ptr[i]);
			}
		}
	}
	
	ACENN_DEBUG("Result: %s (%d errors)", 
		error_count == 0 ? "PASS" : "FAIL", error_count);
	
	// Flash和SRAM地址不需要free
}

// DMA测试主函数
void test_dma(){
	ACENN_DEBUG("========== DMA Test Suite ==========");
	
	ACENN_DEBUG("========== DMA Test Suite1 ==========");
	test_dma_basic_transfer();
	ACENN_DEBUG("========== DMA Test Suite2 ==========");
	test_dma_flash_transfer();
	ACENN_DEBUG("========== DMA Test Suite3 ==========");

	test_dma_sram_transfer();
	
	ACENN_DEBUG("========== All Tests Complete ==========");
}


void main()
{
	// malloc初始化
	malloc_initial();
	ACENN_DEBUG("-------- test benchmark start! --------");

	
	// 软件dma驱动测试
	test_dma();

	ACENN_DEBUG("-------- test benchmark over! --------");

	// 完成NPU的状态转换
	finish_npu();
}

