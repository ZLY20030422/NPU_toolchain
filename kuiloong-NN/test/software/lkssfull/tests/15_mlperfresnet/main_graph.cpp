// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: 28

#include "kuiloong.hpp"

// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"

int8_t* main_graph(int8_t* input_0)
{
	ACENN_DEBUG("main_graph() started - DAG execution with 28 nodes");
	
	// 乒乓缓冲区定义（用于全局区数据加载）
	int8_t *ping_buffer = nullptr;
	int8_t *pong_buffer = nullptr;
	int current_buffer = 0; // 0=ping, 1=pong
	
	// ===== 中间结果缓冲区 =====
	int8_t* slice1_output = nullptr;
	int8_t* slice2_output = nullptr;
	int8_t* slice3_output = nullptr;
	int8_t* slice4_output = nullptr;
	int8_t* slice5_output = nullptr;
	int8_t* slice6_output = nullptr;
	int8_t* slice7_output = nullptr;
	int8_t* slice8_output = nullptr;
	int8_t* slice9_output = nullptr;
	int8_t* slice10_output = nullptr;
	int8_t* slice11_output = nullptr;
	int8_t* slice12_output = nullptr;
	int8_t* slice13_output = nullptr;
	int8_t* slice14_output = nullptr;
	int8_t* slice15_output = nullptr;
	int8_t* slice16_output = nullptr;
	int8_t* slice17_output = nullptr;
	int8_t* slice18_output = nullptr;
	int8_t* slice19_output = nullptr;
	int8_t* slice20_output = nullptr;
	int8_t* slice21_output = nullptr;
	int8_t* slice22_output = nullptr;
	int8_t* slice23_output = nullptr;
	int8_t* slice24_output = nullptr;
	int8_t* slice25_output = nullptr;
	int8_t* slice26_output = nullptr;
	int8_t* slice27_output = nullptr;
	int8_t* slice28_output = nullptr;

	// ===== DAG执行 =====
	
	// ----- slice1 ----- [ENTRY]
	ACENN_DEBUG("Executing slice1...");
	
	// 入口节点：使用原始输入
	slice1_output = main_slice1(input_0);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice2 ----- [ENTRY]
	ACENN_DEBUG("Executing slice2...");
	
	// 入口节点：使用原始输入
	slice2_output = main_slice2(input_0);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice3 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice3...");
	
	// 合并节点：多输入
	slice3_output = main_slice3(slice1_output, slice2_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice4 -----
	ACENN_DEBUG("Executing slice4...");
	
	// 普通节点：单输入
	slice4_output = main_slice4(slice3_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice5 -----
	ACENN_DEBUG("Executing slice5...");
	
	// 普通节点：单输入
	slice5_output = main_slice5(slice4_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice6 -----
	ACENN_DEBUG("Executing slice6...");
	
	// 普通节点：单输入
	slice6_output = main_slice6(slice4_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice7 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice7...");
	
	// 合并节点：多输入
	slice7_output = main_slice7(slice5_output, slice6_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice8 -----
	ACENN_DEBUG("Executing slice8...");
	
	// 普通节点：单输入
	slice8_output = main_slice8(slice7_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice9 -----
	ACENN_DEBUG("Executing slice9...");
	
	// 普通节点：单输入
	slice9_output = main_slice9(slice8_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice10 -----
	ACENN_DEBUG("Executing slice10...");
	
	// 普通节点：单输入
	slice10_output = main_slice10(slice8_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice11 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice11...");
	
	// 合并节点：多输入
	slice11_output = main_slice11(slice9_output, slice10_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice12 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice12...");
	
	// 合并节点：多输入
	slice12_output = main_slice12(slice11_output, slice4_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice13 -----
	ACENN_DEBUG("Executing slice13...");
	
	// 普通节点：单输入
	slice13_output = main_slice13(slice12_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice14 -----
	ACENN_DEBUG("Executing slice14...");
	
	// 普通节点：单输入
	slice14_output = main_slice14(slice13_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice15 -----
	ACENN_DEBUG("Executing slice15...");
	
	// 普通节点：单输入
	slice15_output = main_slice15(slice14_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice16 -----
	ACENN_DEBUG("Executing slice16...");
	
	// 普通节点：单输入
	slice16_output = main_slice16(slice13_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice17 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice17...");
	
	// 合并节点：多输入
	slice17_output = main_slice17(slice15_output, slice16_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice18 -----
	ACENN_DEBUG("Executing slice18...");
	
	// 普通节点：单输入
	slice18_output = main_slice18(slice17_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice19 -----
	ACENN_DEBUG("Executing slice19...");
	
	// 普通节点：单输入
	slice19_output = main_slice19(slice18_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice20 -----
	ACENN_DEBUG("Executing slice20...");
	
	// 普通节点：单输入
	slice20_output = main_slice20(slice18_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice21 -----
	ACENN_DEBUG("Executing slice21...");
	
	// 普通节点：单输入
	slice21_output = main_slice21(slice18_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice22 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice22...");
	
	// 合并节点：多输入
	slice22_output = main_slice22(slice19_output, slice20_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice23 -----
	ACENN_DEBUG("Executing slice23...");
	
	// 普通节点：单输入
	slice23_output = main_slice23(slice22_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice24 -----
	ACENN_DEBUG("Executing slice24...");
	
	// 普通节点：单输入
	slice24_output = main_slice24(slice23_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice25 -----
	ACENN_DEBUG("Executing slice25...");
	
	// 普通节点：单输入
	slice25_output = main_slice25(slice23_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice26 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice26...");
	
	// 合并节点：多输入
	slice26_output = main_slice26(slice24_output, slice25_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice27 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice27...");
	
	// 合并节点：多输入
	slice27_output = main_slice27(slice26_output, slice21_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice28 ----- [EXIT]
	ACENN_DEBUG("Executing slice28...");
	
	// 普通节点：单输入
	slice28_output = main_slice28(slice27_output);

	// ===== 返回最终结果 =====
	ACENN_DEBUG("main_graph() completed!");
	
	return slice28_output;
}
