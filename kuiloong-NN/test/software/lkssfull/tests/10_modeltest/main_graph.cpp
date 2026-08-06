// main_graph.cpp - 批处理版本（乒乓计算优化）
#include "kuiloong.hpp"

// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

#define Printf printf_

int8_t* main_graph(int8_t* input_0)
{
	ACENN_DEBUG("main_graph() started - batch processing with ping-pong buffers");
	
	// 乒乓缓冲区定义（用于全局区数据加载）
	int8_t *ping_buffer = nullptr;
	int8_t *pong_buffer = nullptr;
	int current_buffer = 0; // 0=ping, 1=pong
	
	// 中间结果缓冲区
	int8_t* main_act1_graph_io_output = nullptr;
	int8_t* main_act2_graph_io_output = nullptr;
	int8_t* main_act3_graph_io_output = nullptr;
	int8_t* main_act4_graph_io_output = nullptr;
	int8_t* main_act5_graph_io_output = nullptr;
	int8_t* main_act6_graph_io_output = nullptr;
	int8_t* main_act7_graph_io_output = nullptr;
	int8_t* main_act8_graph_io_output = nullptr;

	// ===== Step 1: 执行第一个slice =====
	ACENN_DEBUG("Executing main_act1_graph_io...");
	
	main_act1_graph_io_output = main_act1(input_0);

	// ===== Step 2: DMA加载第二个slice的全局区到ping缓冲区 =====
	// TODO: 根据实际全局区大小分配和加载
	// ping_buffer = (int8_t *)malloc(GLOBAL_SIZE * sizeof(int8_t));
	// dma_load_global_data(ping_buffer, slice2_global_addr, GLOBAL_SIZE);
	
	// ===== Step 3: 乒乓计算处理剩余slices =====
	
	// ----- 执行 main_act2_graph_io -----
	ACENN_DEBUG("Executing main_act2_graph_io with pong buffer...");
	
	main_act2_graph_io_output = main_act2(main_act1_graph_io_output);
	
	// 预加载 main_act3_graph_io 的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, main_act3_graph_io_global_addr, GLOBAL_SIZE);
	
	// ----- 执行 main_act3_graph_io -----
	ACENN_DEBUG("Executing main_act3_graph_io with ping buffer...");
	
	main_act3_graph_io_output = main_act3(main_act2_graph_io_output);
	
	// 预加载 main_act4_graph_io 的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, main_act4_graph_io_global_addr, GLOBAL_SIZE);
	
	// ----- 执行 main_act4_graph_io -----
	ACENN_DEBUG("Executing main_act4_graph_io with pong buffer...");
	
	main_act4_graph_io_output = main_act4(main_act3_graph_io_output);
	
	// 预加载 main_act5_graph_io 的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, main_act5_graph_io_global_addr, GLOBAL_SIZE);
	
	// ----- 执行 main_act5_graph_io -----
	ACENN_DEBUG("Executing main_act5_graph_io with ping buffer...");
	
	main_act5_graph_io_output = main_act5(main_act4_graph_io_output);
	
	// 预加载 main_act6_graph_io 的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, main_act6_graph_io_global_addr, GLOBAL_SIZE);
	
	// ----- 执行 main_act6_graph_io -----
	ACENN_DEBUG("Executing main_act6_graph_io with pong buffer...");
	
	main_act6_graph_io_output = main_act6(main_act5_graph_io_output);
	
	// 预加载 main_act7_graph_io 的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, main_act7_graph_io_global_addr, GLOBAL_SIZE);
	
	// ----- 执行 main_act7_graph_io -----
	ACENN_DEBUG("Executing main_act7_graph_io with ping buffer...");
	
	main_act7_graph_io_output = main_act7(main_act6_graph_io_output);
	
	// 预加载 main_act8_graph_io 的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, main_act8_graph_io_global_addr, GLOBAL_SIZE);
	
	// ----- 执行 main_act8_graph_io -----
	ACENN_DEBUG("Executing main_act8_graph_io with pong buffer...");
	
	main_act8_graph_io_output = main_act8(main_act7_graph_io_output);

	// ===== Step 4: 返回最终结果 =====
	ACENN_DEBUG("main_graph() completed!");
	
	return main_act8_graph_io_output;
}
