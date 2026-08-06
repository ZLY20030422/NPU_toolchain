// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: 16

#include "kuiloong.hpp"

// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/csr.hpp"
#include "dma/dma.hpp"
#include "dma/memcpy.hpp"

extern uint8_t __slice1_lma_start[];
extern uint8_t __slice1_vma_start[];
extern uint8_t __slice1_size[];
extern uint8_t __slice2_lma_start[];
extern uint8_t __slice2_vma_start[];
extern uint8_t __slice2_size[];
extern uint8_t __slice3_lma_start[];
extern uint8_t __slice3_vma_start[];
extern uint8_t __slice3_size[];
extern uint8_t __slice4_lma_start[];
extern uint8_t __slice4_vma_start[];
extern uint8_t __slice4_size[];
extern uint8_t __slice5_lma_start[];
extern uint8_t __slice5_vma_start[];
extern uint8_t __slice5_size[];
extern uint8_t __slice6_lma_start[];
extern uint8_t __slice6_vma_start[];
extern uint8_t __slice6_size[];
extern uint8_t __slice7_lma_start[];
extern uint8_t __slice7_vma_start[];
extern uint8_t __slice7_size[];
extern uint8_t __slice8_lma_start[];
extern uint8_t __slice8_vma_start[];
extern uint8_t __slice8_size[];
extern uint8_t __slice9_lma_start[];
extern uint8_t __slice9_vma_start[];
extern uint8_t __slice9_size[];
extern uint8_t __slice10_lma_start[];
extern uint8_t __slice10_vma_start[];
extern uint8_t __slice10_size[];
extern uint8_t __slice11_lma_start[];
extern uint8_t __slice11_vma_start[];
extern uint8_t __slice11_size[];
extern uint8_t __slice12_lma_start[];
extern uint8_t __slice12_vma_start[];
extern uint8_t __slice12_size[];
extern uint8_t __slice13_lma_start[];
extern uint8_t __slice13_vma_start[];
extern uint8_t __slice13_size[];
extern uint8_t __slice14_lma_start[];
extern uint8_t __slice14_vma_start[];
extern uint8_t __slice14_size[];
extern uint8_t __slice15_lma_start[];
extern uint8_t __slice15_vma_start[];
extern uint8_t __slice15_size[];
extern uint8_t __slice16_lma_start[];
extern uint8_t __slice16_vma_start[];
extern uint8_t __slice16_size[];

#ifndef KUILOONG_VEU_MEMCPY_MIN_BYTES
#define KUILOONG_VEU_MEMCPY_MIN_BYTES 4096U
#endif

static void copy_i8_buffer(const int8_t* src, int8_t* dst, uint32_t bytes)
{
	if (src == nullptr || dst == nullptr || bytes == 0) {
		return;
	}

#ifndef KUILOONG_NO_VEU_MEMCPY
	uintptr_t src_addr = (uintptr_t)src;
	uintptr_t dst_addr = (uintptr_t)dst;
	if (bytes >= KUILOONG_VEU_MEMCPY_MIN_BYTES &&
		(bytes % 16U) == 0U &&
		(src_addr % 16U) == 0U &&
		(dst_addr % 16U) == 0U) {
		memcpy_veu((int8_t*)src, dst, (int)bytes);
	} else {
		memcpy_rv(dst, src, bytes);
	}
#else
	memcpy_rv(dst, src, bytes);
#endif
}

static int8_t* clone_i8_buffer(const int8_t* src, uint32_t bytes)
{
	int8_t* dst = (int8_t*)malloc(bytes);
	if (dst == nullptr) {
		ACENN_DEBUG_LITE_CODE(14, bytes, "clone_i8_buffer malloc failed, bytes=%u", bytes);
		return nullptr;
	}

	copy_i8_buffer(src, dst, bytes);

	return dst;
}

static void concat_copy_i8(int8_t* dst, uint32_t dst_offset, const int8_t* src, uint32_t bytes)
{
	if (dst == nullptr || src == nullptr) {
		ACENN_DEBUG_LITE_CODE(15, bytes, "concat_copy_i8 skipped, dst=%p, src=%p, bytes=%u", (void*)dst, (void*)src, bytes);
		return;
	}

	copy_i8_buffer(src, dst + dst_offset, bytes);
}

#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
static bool check_i8_output(const void* ptr, int id)
{
	if (ptr == nullptr) {
		ACENN_DEBUG_LITE_CODE(3, id, "slice%d returned nullptr, aborting main_graph", id);
		return false;
	}
	return true;
}
#define KUILOONG_CHECK_I8_OUTPUT(ptr, id) check_i8_output((ptr), (id))
#else
#define KUILOONG_CHECK_I8_OUTPUT(ptr, id) true
#endif


int8_t* main_graph(int8_t* input_0)
{
	ACENN_DEBUG_LITE_CODE(1, 16, "main_graph() started - DAG execution with %d nodes", 16);
	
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

	// ===== DAG执行 =====
	
	// ----- slice1 ----- [ENTRY]
	ACENN_DEBUG_LITE_CODE(2, 1, "Executing slice%d...", 1);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice1_lma_start,
		(uint32_t)(uintptr_t)__slice1_vma_start,
		(uint32_t)(uintptr_t)__slice1_size
	);
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	slice1_output = main_slice1(input_0);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice1_output, 1)) {
		return nullptr;
	}
	free(input_0);
	input_0 = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice2 -----
	ACENN_DEBUG_LITE_CODE(2, 2, "Executing slice%d...", 2);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice2_lma_start,
		(uint32_t)(uintptr_t)__slice2_vma_start,
		(uint32_t)(uintptr_t)__slice2_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice2_output = main_slice2(slice1_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice2_output, 2)) {
		return nullptr;
	}
	free(slice1_output);
	slice1_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice3 -----
	ACENN_DEBUG_LITE_CODE(2, 3, "Executing slice%d...", 3);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice3_lma_start,
		(uint32_t)(uintptr_t)__slice3_vma_start,
		(uint32_t)(uintptr_t)__slice3_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice3_output = main_slice3(slice2_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice3_output, 3)) {
		return nullptr;
	}
	free(slice2_output);
	slice2_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice4 -----
	ACENN_DEBUG_LITE_CODE(2, 4, "Executing slice%d...", 4);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice4_lma_start,
		(uint32_t)(uintptr_t)__slice4_vma_start,
		(uint32_t)(uintptr_t)__slice4_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice4_output = main_slice4(slice3_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice4_output, 4)) {
		return nullptr;
	}
	free(slice3_output);
	slice3_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice5 -----
	ACENN_DEBUG_LITE_CODE(2, 5, "Executing slice%d...", 5);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice5_lma_start,
		(uint32_t)(uintptr_t)__slice5_vma_start,
		(uint32_t)(uintptr_t)__slice5_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice5_output = main_slice5(slice4_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice5_output, 5)) {
		return nullptr;
	}
	free(slice4_output);
	slice4_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice6 -----
	ACENN_DEBUG_LITE_CODE(2, 6, "Executing slice%d...", 6);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice6_lma_start,
		(uint32_t)(uintptr_t)__slice6_vma_start,
		(uint32_t)(uintptr_t)__slice6_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice6_output = main_slice6(slice5_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice6_output, 6)) {
		return nullptr;
	}
	free(slice5_output);
	slice5_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice7 -----
	ACENN_DEBUG_LITE_CODE(2, 7, "Executing slice%d...", 7);
	
	// Allocate streaming concat output for slice9 before its first producer.
	slice9_output = (int8_t*)malloc(256 * sizeof(int8_t));
	if (slice9_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(12, 256, "streaming concat malloc failed for slice9, bytes=256");
		return nullptr;
	}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice7_lma_start,
		(uint32_t)(uintptr_t)__slice7_vma_start,
		(uint32_t)(uintptr_t)__slice7_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice7_output = main_slice7(slice6_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice7_output, 7)) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice9_output == nullptr || slice7_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 128, "streaming concat input invalid for slice9 from slice7");
		return nullptr;
	}
#endif
	concat_copy_i8(slice9_output, 0, slice7_output, 128);
	free(slice7_output);
	slice7_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice8 -----
	ACENN_DEBUG_LITE_CODE(2, 8, "Executing slice%d...", 8);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice8_lma_start,
		(uint32_t)(uintptr_t)__slice8_vma_start,
		(uint32_t)(uintptr_t)__slice8_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice8_output = main_slice8(slice6_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice8_output, 8)) {
		return nullptr;
	}
	free(slice6_output);
	slice6_output = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice9_output == nullptr || slice8_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 128, "streaming concat input invalid for slice9 from slice8");
		return nullptr;
	}
#endif
	concat_copy_i8(slice9_output, 128, slice8_output, 128);
	free(slice8_output);
	slice8_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice9 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 9, "Executing slice%d...", 9);
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice9 already materialized, bytes=256");
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice10 -----
	ACENN_DEBUG_LITE_CODE(2, 10, "Executing slice%d...", 10);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice10_lma_start,
		(uint32_t)(uintptr_t)__slice10_vma_start,
		(uint32_t)(uintptr_t)__slice10_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice10_output = main_slice10(slice9_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice10_output, 10)) {
		return nullptr;
	}
	free(slice9_output);
	slice9_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice11 -----
	ACENN_DEBUG_LITE_CODE(2, 11, "Executing slice%d...", 11);
	
	// Allocate streaming concat output for slice15 before its first producer.
	slice15_output = (int8_t*)malloc(256 * sizeof(int8_t));
	if (slice15_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(12, 256, "streaming concat malloc failed for slice15, bytes=256");
		return nullptr;
	}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice11_lma_start,
		(uint32_t)(uintptr_t)__slice11_vma_start,
		(uint32_t)(uintptr_t)__slice11_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice11_output = main_slice11(slice10_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice11_output, 11)) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice15_output == nullptr || slice11_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice15 from slice11");
		return nullptr;
	}
#endif
	concat_copy_i8(slice15_output, 0, slice11_output, 64);
	free(slice11_output);
	slice11_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice12 -----
	ACENN_DEBUG_LITE_CODE(2, 12, "Executing slice%d...", 12);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice12_lma_start,
		(uint32_t)(uintptr_t)__slice12_vma_start,
		(uint32_t)(uintptr_t)__slice12_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice12_output = main_slice12(slice10_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice12_output, 12)) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice15_output == nullptr || slice12_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice15 from slice12");
		return nullptr;
	}
#endif
	concat_copy_i8(slice15_output, 64, slice12_output, 64);
	free(slice12_output);
	slice12_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice13 -----
	ACENN_DEBUG_LITE_CODE(2, 13, "Executing slice%d...", 13);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice13_lma_start,
		(uint32_t)(uintptr_t)__slice13_vma_start,
		(uint32_t)(uintptr_t)__slice13_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice13_output = main_slice13(slice10_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice13_output, 13)) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice15_output == nullptr || slice13_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice15 from slice13");
		return nullptr;
	}
#endif
	concat_copy_i8(slice15_output, 128, slice13_output, 64);
	free(slice13_output);
	slice13_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice14 -----
	ACENN_DEBUG_LITE_CODE(2, 14, "Executing slice%d...", 14);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice14_lma_start,
		(uint32_t)(uintptr_t)__slice14_vma_start,
		(uint32_t)(uintptr_t)__slice14_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice14_output = main_slice14(slice10_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice14_output, 14)) {
		return nullptr;
	}
	free(slice10_output);
	slice10_output = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice15_output == nullptr || slice14_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice15 from slice14");
		return nullptr;
	}
#endif
	concat_copy_i8(slice15_output, 192, slice14_output, 64);
	free(slice14_output);
	slice14_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice15 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 15, "Executing slice%d...", 15);
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice15 already materialized, bytes=256");
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice16 ----- [EXIT]
	ACENN_DEBUG_LITE_CODE(2, 16, "Executing slice%d...", 16);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice16_lma_start,
		(uint32_t)(uintptr_t)__slice16_vma_start,
		(uint32_t)(uintptr_t)__slice16_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice16_output = main_slice16(slice15_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice16_output, 16)) {
		return nullptr;
	}
	free(slice15_output);
	slice15_output = nullptr;

	// ===== 返回最终结果 =====
	ACENN_DEBUG_LITE_CODE(4, 16, "main_graph() completed!");
	
	return slice16_output;
}
