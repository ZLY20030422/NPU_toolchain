// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: 60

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
	ACENN_DEBUG("main_graph() started - DAG execution with 60 nodes");
	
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
	int8_t* slice29_output = nullptr;
	int8_t* slice30_output = nullptr;
	int8_t* slice31_output = nullptr;
	int8_t* slice32_output = nullptr;
	int8_t* slice33_output = nullptr;
	int8_t* slice34_output = nullptr;
	int8_t* slice35_output = nullptr;
	int8_t* slice36_output = nullptr;
	int8_t* slice37_output = nullptr;
	int8_t* slice38_output = nullptr;
	int8_t* slice39_output = nullptr;
	int8_t* slice40_output = nullptr;
	int8_t* slice41_output = nullptr;
	int8_t* slice42_output = nullptr;
	int8_t* slice43_output = nullptr;
	int8_t* slice44_output = nullptr;
	int8_t* slice45_output = nullptr;
	int8_t* slice46_output = nullptr;
	int8_t* slice47_output = nullptr;
	int8_t* slice48_output = nullptr;
	int8_t* slice49_output = nullptr;
	int8_t* slice50_output = nullptr;
	int8_t* slice51_output = nullptr;
	int8_t* slice52_output = nullptr;
	int8_t* slice53_output = nullptr;
	int8_t* slice54_output = nullptr;
	int8_t* slice55_output = nullptr;
	int8_t* slice56_output = nullptr;
	int8_t* slice57_output = nullptr;
	int8_t* slice58_output = nullptr;
	int8_t* slice59_output = nullptr;
	int8_t* slice60_output = nullptr;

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
	
	// ----- slice3 ----- [ENTRY]
	ACENN_DEBUG("Executing slice3...");
	
	// 入口节点：使用原始输入
	slice3_output = main_slice3(input_0);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice4 ----- [ENTRY]
	ACENN_DEBUG("Executing slice4...");
	
	// 入口节点：使用原始输入
	slice4_output = main_slice4(input_0);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice5 ----- [ENTRY]
	ACENN_DEBUG("Executing slice5...");
	
	// 入口节点：使用原始输入
	slice5_output = main_slice5(input_0);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice6 ----- [ENTRY]
	ACENN_DEBUG("Executing slice6...");
	
	// 入口节点：使用原始输入
	slice6_output = main_slice6(input_0);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice7 ----- [ENTRY]
	ACENN_DEBUG("Executing slice7...");
	
	// 入口节点：使用原始输入
	slice7_output = main_slice7(input_0);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice8 ----- [ENTRY]
	ACENN_DEBUG("Executing slice8...");
	
	// 入口节点：使用原始输入
	slice8_output = main_slice8(input_0);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice9 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice9...");
	
	// 合并节点：多输入
	slice9_output = main_slice9(slice1_output, slice2_output, slice3_output, slice4_output, slice5_output, slice6_output, slice7_output, slice8_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice10 -----
	ACENN_DEBUG("Executing slice10...");
	
	// 普通节点：单输入
	slice10_output = main_slice10(slice9_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice11 -----
	ACENN_DEBUG("Executing slice11...");
	
	// 普通节点：单输入
	slice11_output = main_slice11(slice10_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice12 -----
	ACENN_DEBUG("Executing slice12...");
	
	// 普通节点：单输入
	slice12_output = main_slice12(slice10_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice13 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice13...");
	
	// 合并节点：多输入
	slice13_output = main_slice13(slice11_output, slice12_output);
	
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
	slice15_output = main_slice15(slice13_output);
	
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
	
	// ----- slice17 -----
	ACENN_DEBUG("Executing slice17...");
	
	// 普通节点：单输入
	slice17_output = main_slice17(slice13_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice18 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice18...");
	
	// 合并节点：多输入
	slice18_output = main_slice18(slice14_output, slice15_output, slice16_output, slice17_output);
	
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
	slice20_output = main_slice20(slice19_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice21 -----
	ACENN_DEBUG("Executing slice21...");
	
	// 普通节点：单输入
	slice21_output = main_slice21(slice20_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice22 -----
	ACENN_DEBUG("Executing slice22...");
	
	// 普通节点：单输入
	slice22_output = main_slice22(slice21_output);
	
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
	slice25_output = main_slice25(slice24_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice26 -----
	ACENN_DEBUG("Executing slice26...");
	
	// 普通节点：单输入
	slice26_output = main_slice26(slice25_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice27 -----
	ACENN_DEBUG("Executing slice27...");
	
	// 普通节点：单输入
	slice27_output = main_slice27(slice26_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice28 -----
	ACENN_DEBUG("Executing slice28...");
	
	// 普通节点：单输入
	slice28_output = main_slice28(slice27_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice29 -----
	ACENN_DEBUG("Executing slice29...");
	
	// 普通节点：单输入
	slice29_output = main_slice29(slice28_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice30 -----
	ACENN_DEBUG("Executing slice30...");
	
	// 普通节点：单输入
	slice30_output = main_slice30(slice29_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice31 -----
	ACENN_DEBUG("Executing slice31...");
	
	// 普通节点：单输入
	slice31_output = main_slice31(slice30_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice32 -----
	ACENN_DEBUG("Executing slice32...");
	
	// 普通节点：单输入
	slice32_output = main_slice32(slice31_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice33 -----
	ACENN_DEBUG("Executing slice33...");
	
	// 普通节点：单输入
	slice33_output = main_slice33(slice32_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice34 -----
	ACENN_DEBUG("Executing slice34...");
	
	// 普通节点：单输入
	slice34_output = main_slice34(slice33_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice35 -----
	ACENN_DEBUG("Executing slice35...");
	
	// 普通节点：单输入
	slice35_output = main_slice35(slice34_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice36 -----
	ACENN_DEBUG("Executing slice36...");
	
	// 普通节点：单输入
	slice36_output = main_slice36(slice35_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice37 -----
	ACENN_DEBUG("Executing slice37...");
	
	// 普通节点：单输入
	slice37_output = main_slice37(slice36_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice38 -----
	ACENN_DEBUG("Executing slice38...");
	
	// 普通节点：单输入
	slice38_output = main_slice38(slice37_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice39 -----
	ACENN_DEBUG("Executing slice39...");
	
	// 普通节点：单输入
	slice39_output = main_slice39(slice38_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice40 -----
	ACENN_DEBUG("Executing slice40...");
	
	// 普通节点：单输入
	slice40_output = main_slice40(slice39_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice41 -----
	ACENN_DEBUG("Executing slice41...");
	
	// 普通节点：单输入
	slice41_output = main_slice41(slice40_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice42 -----
	ACENN_DEBUG("Executing slice42...");
	
	// 普通节点：单输入
	slice42_output = main_slice42(slice41_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice43 -----
	ACENN_DEBUG("Executing slice43...");
	
	// 普通节点：单输入
	slice43_output = main_slice43(slice42_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice44 -----
	ACENN_DEBUG("Executing slice44...");
	
	// 普通节点：单输入
	slice44_output = main_slice44(slice43_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice45 -----
	ACENN_DEBUG("Executing slice45...");
	
	// 普通节点：单输入
	slice45_output = main_slice45(slice44_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice46 -----
	ACENN_DEBUG("Executing slice46...");
	
	// 普通节点：单输入
	slice46_output = main_slice46(slice45_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice47 -----
	ACENN_DEBUG("Executing slice47...");
	
	// 普通节点：单输入
	slice47_output = main_slice47(slice46_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice48 -----
	ACENN_DEBUG("Executing slice48...");
	
	// 普通节点：单输入
	slice48_output = main_slice48(slice47_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice49 -----
	ACENN_DEBUG("Executing slice49...");
	
	// 普通节点：单输入
	slice49_output = main_slice49(slice48_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice50 -----
	ACENN_DEBUG("Executing slice50...");
	
	// 普通节点：单输入
	slice50_output = main_slice50(slice49_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice51 -----
	ACENN_DEBUG("Executing slice51...");
	
	// 普通节点：单输入
	slice51_output = main_slice51(slice50_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice52 -----
	ACENN_DEBUG("Executing slice52...");
	
	// 普通节点：单输入
	slice52_output = main_slice52(slice51_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice53 -----
	ACENN_DEBUG("Executing slice53...");
	
	// 普通节点：单输入
	slice53_output = main_slice53(slice52_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice54 -----
	ACENN_DEBUG("Executing slice54...");
	
	// 普通节点：单输入
	slice54_output = main_slice54(slice53_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice55 -----
	ACENN_DEBUG("Executing slice55...");
	
	// 普通节点：单输入
	slice55_output = main_slice55(slice54_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice56 -----
	ACENN_DEBUG("Executing slice56...");
	
	// 普通节点：单输入
	slice56_output = main_slice56(slice55_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice57 -----
	ACENN_DEBUG("Executing slice57...");
	
	// 普通节点：单输入
	slice57_output = main_slice57(slice56_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice58 -----
	ACENN_DEBUG("Executing slice58...");
	
	// 普通节点：单输入
	slice58_output = main_slice58(slice57_output);
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice59 -----
	ACENN_DEBUG("Executing slice59...");
	
	// 普通节点：单输入
	slice59_output = main_slice59(slice58_output);
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice60 ----- [EXIT]
	ACENN_DEBUG("Executing slice60...");
	
	// 普通节点：单输入
	slice60_output = main_slice60(slice59_output);

	// ===== 返回最终结果 =====
	ACENN_DEBUG("main_graph() completed!");
	
	return slice60_output;
}
