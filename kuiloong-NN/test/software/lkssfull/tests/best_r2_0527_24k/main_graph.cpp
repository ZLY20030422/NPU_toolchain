// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: 24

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
extern uint8_t __slice17_lma_start[];
extern uint8_t __slice17_vma_start[];
extern uint8_t __slice17_size[];
extern uint8_t __slice18_lma_start[];
extern uint8_t __slice18_vma_start[];
extern uint8_t __slice18_size[];
extern uint8_t __slice19_lma_start[];
extern uint8_t __slice19_vma_start[];
extern uint8_t __slice19_size[];
extern uint8_t __slice20_lma_start[];
extern uint8_t __slice20_vma_start[];
extern uint8_t __slice20_size[];
extern uint8_t __slice21_lma_start[];
extern uint8_t __slice21_vma_start[];
extern uint8_t __slice21_size[];
extern uint8_t __slice22_lma_start[];
extern uint8_t __slice22_vma_start[];
extern uint8_t __slice22_size[];
extern uint8_t __slice23_lma_start[];
extern uint8_t __slice23_vma_start[];
extern uint8_t __slice23_size[];
extern uint8_t __slice24_lma_start[];
extern uint8_t __slice24_vma_start[];
extern uint8_t __slice24_size[];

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


int8_t* main_graph(int8_t* input_0, int8_t* input_1)
{
	ACENN_DEBUG_LITE_CODE(1, 24, "main_graph() started - DAG execution with %d nodes", 24);
	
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
	slice5_output = main_slice5(clone_i8_buffer(slice4_output, 5120));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice5_output, 5)) {
		return nullptr;
	}
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice6 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 6, "Executing slice%d...", 6);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice6_lma_start,
		(uint32_t)(uintptr_t)__slice6_vma_start,
		(uint32_t)(uintptr_t)__slice6_size
	);
	// Merge node: input expressions are chosen by tensor lifetime analysis.
	slice6_output = main_slice6(slice4_output, slice5_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice6_output, 6)) {
		return nullptr;
	}
	slice4_output = nullptr;
	free(slice5_output);
	slice5_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice7 -----
	ACENN_DEBUG_LITE_CODE(2, 7, "Executing slice%d...", 7);
	
	// Allocate streaming concat output for slice9 before its first producer.
	slice9_output = (int8_t*)malloc(9600 * sizeof(int8_t));
	if (slice9_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(12, 9600, "streaming concat malloc failed for slice9, bytes=9600");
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
			ACENN_DEBUG_LITE_CODE(13, 4800, "streaming concat input invalid for slice9 from slice7");
		return nullptr;
	}
#endif
	concat_copy_i8(slice9_output, 0, slice7_output, 4800);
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
			ACENN_DEBUG_LITE_CODE(13, 4800, "streaming concat input invalid for slice9 from slice8");
		return nullptr;
	}
#endif
	concat_copy_i8(slice9_output, 4800, slice8_output, 4800);
	free(slice8_output);
	slice8_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice9 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 9, "Executing slice%d...", 9);
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice9 already materialized, bytes=9600");
	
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
	slice9_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice11 -----
	ACENN_DEBUG_LITE_CODE(2, 11, "Executing slice%d...", 11);
	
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
	free(slice10_output);
	slice10_output = nullptr;
	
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
	slice12_output = main_slice12(clone_i8_buffer(slice11_output, 6144));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice12_output, 12)) {
		return nullptr;
	}
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice13 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 13, "Executing slice%d...", 13);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice13_lma_start,
		(uint32_t)(uintptr_t)__slice13_vma_start,
		(uint32_t)(uintptr_t)__slice13_size
	);
	// Merge node: input expressions are chosen by tensor lifetime analysis.
	slice13_output = main_slice13(slice11_output, slice12_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice13_output, 13)) {
		return nullptr;
	}
	slice11_output = nullptr;
	free(slice12_output);
	slice12_output = nullptr;
	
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
	slice14_output = main_slice14(slice13_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice14_output, 14)) {
		return nullptr;
	}
	free(slice13_output);
	slice13_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice15 -----
	ACENN_DEBUG_LITE_CODE(2, 15, "Executing slice%d...", 15);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice15_lma_start,
		(uint32_t)(uintptr_t)__slice15_vma_start,
		(uint32_t)(uintptr_t)__slice15_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice15_output = main_slice15(slice14_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice15_output, 15)) {
		return nullptr;
	}
	free(slice14_output);
	slice14_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice16 -----
	ACENN_DEBUG_LITE_CODE(2, 16, "Executing slice%d...", 16);
	
	// Allocate streaming concat output for slice18 before its first producer.
	slice18_output = (int8_t*)malloc(192 * sizeof(int8_t));
	if (slice18_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(12, 192, "streaming concat malloc failed for slice18, bytes=192");
		return nullptr;
	}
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
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice18_output == nullptr || slice16_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 128, "streaming concat input invalid for slice18 from slice16");
		return nullptr;
	}
#endif
	concat_copy_i8(slice18_output, 0, slice16_output, 128);
	free(slice16_output);
	slice16_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice17 ----- [ENTRY]
	ACENN_DEBUG_LITE_CODE(2, 17, "Executing slice%d...", 17);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice17_lma_start,
		(uint32_t)(uintptr_t)__slice17_vma_start,
		(uint32_t)(uintptr_t)__slice17_size
	);
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	slice17_output = main_slice17(input_1);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice17_output, 17)) {
		return nullptr;
	}
	input_1 = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice18_output == nullptr || slice17_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice18 from slice17");
		return nullptr;
	}
#endif
	concat_copy_i8(slice18_output, 128, slice17_output, 64);
	free(slice17_output);
	slice17_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice18 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 18, "Executing slice%d...", 18);
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice18 already materialized, bytes=192");
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice19 -----
	ACENN_DEBUG_LITE_CODE(2, 19, "Executing slice%d...", 19);
	
	// Allocate streaming concat output for slice21 before its first producer.
	slice21_output = (int8_t*)malloc(128 * sizeof(int8_t));
	if (slice21_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(12, 128, "streaming concat malloc failed for slice21, bytes=128");
		return nullptr;
	}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice19_lma_start,
		(uint32_t)(uintptr_t)__slice19_vma_start,
		(uint32_t)(uintptr_t)__slice19_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice19_output = main_slice19(clone_i8_buffer(slice18_output, 192));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice19_output, 19)) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice21_output == nullptr || slice19_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice21 from slice19");
		return nullptr;
	}
#endif
	concat_copy_i8(slice21_output, 0, slice19_output, 64);
	free(slice19_output);
	slice19_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice20 -----
	ACENN_DEBUG_LITE_CODE(2, 20, "Executing slice%d...", 20);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice20_lma_start,
		(uint32_t)(uintptr_t)__slice20_vma_start,
		(uint32_t)(uintptr_t)__slice20_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice20_output = main_slice20(slice18_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice20_output, 20)) {
		return nullptr;
	}
	slice18_output = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice21_output == nullptr || slice20_output == nullptr) {
			ACENN_DEBUG_LITE_CODE(13, 64, "streaming concat input invalid for slice21 from slice20");
		return nullptr;
	}
#endif
	concat_copy_i8(slice21_output, 64, slice20_output, 64);
	free(slice20_output);
	slice20_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice21 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 21, "Executing slice%d...", 21);
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice21 already materialized, bytes=128");
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice22 -----
	ACENN_DEBUG_LITE_CODE(2, 22, "Executing slice%d...", 22);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice22_lma_start,
		(uint32_t)(uintptr_t)__slice22_vma_start,
		(uint32_t)(uintptr_t)__slice22_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice22_output = main_slice22(slice21_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice22_output, 22)) {
		return nullptr;
	}
	slice21_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice23 ----- [EXIT]
	ACENN_DEBUG_LITE_CODE(2, 23, "Executing slice%d...", 23);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice23_lma_start,
		(uint32_t)(uintptr_t)__slice23_vma_start,
		(uint32_t)(uintptr_t)__slice23_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice23_output = main_slice23(clone_i8_buffer(slice22_output, 128));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice23_output, 23)) {
		return nullptr;
	}
	
	// ----- slice24 ----- [EXIT]
	ACENN_DEBUG_LITE_CODE(2, 24, "Executing slice%d...", 24);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice24_lma_start,
		(uint32_t)(uintptr_t)__slice24_vma_start,
		(uint32_t)(uintptr_t)__slice24_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice24_output = main_slice24(slice22_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice24_output, 24)) {
		return nullptr;
	}
	slice22_output = nullptr;

	// ===== 返回最终结果 =====
	ACENN_DEBUG_LITE_CODE(4, 24, "main_graph() completed!");
	
	return slice24_output;
}
