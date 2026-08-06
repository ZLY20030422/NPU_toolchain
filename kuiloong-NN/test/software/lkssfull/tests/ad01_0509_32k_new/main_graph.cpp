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
		ACENN_DEBUG("clone_i8_buffer malloc failed, bytes=%u", bytes);
		return nullptr;
	}

	copy_i8_buffer(src, dst, bytes);

	return dst;
}

static void concat_copy_i8(int8_t* dst, uint32_t dst_offset, const int8_t* src, uint32_t bytes)
{
	if (dst == nullptr || src == nullptr) {
		ACENN_DEBUG("concat_copy_i8 skipped, dst=%p, src=%p, bytes=%u", (void*)dst, (void*)src, bytes);
		return;
	}

	copy_i8_buffer(src, dst + dst_offset, bytes);
}

#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
static bool check_i8_output(const void* ptr, const char* name)
{
	if (ptr == nullptr) {
		ACENN_DEBUG("%s returned nullptr, aborting main_graph", name);
		return false;
	}
	return true;
}
#define KUILOONG_CHECK_I8_OUTPUT(ptr, name) check_i8_output((ptr), (name))
#else
#define KUILOONG_CHECK_I8_OUTPUT(ptr, name) true
#endif


int8_t* main_graph(int8_t* input_0)
{
	ACENN_DEBUG("main_graph() started - DAG execution with 16 nodes");
	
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
	ACENN_DEBUG("Executing slice1...");
	
	// Allocate streaming concat output for slice5 before its first producer.
	slice5_output = (int8_t*)malloc(2048 * sizeof(int8_t));
	if (slice5_output == nullptr) {
		ACENN_DEBUG("streaming concat malloc failed for slice5, bytes=2048");
		return nullptr;
	}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice1_lma_start,
		(uint32_t)(uintptr_t)__slice1_vma_start,
		(uint32_t)(uintptr_t)__slice1_size
	);
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	slice1_output = main_slice1(clone_i8_buffer(input_0, 10240));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice1_output, "slice1")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice5_output == nullptr || slice1_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice5 from slice1");
		return nullptr;
	}
#endif
	concat_copy_i8(slice5_output, 0, slice1_output, 32);
	free(slice1_output);
	slice1_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice2 ----- [ENTRY]
	ACENN_DEBUG("Executing slice2...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice2_lma_start,
		(uint32_t)(uintptr_t)__slice2_vma_start,
		(uint32_t)(uintptr_t)__slice2_size
	);
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	slice2_output = main_slice2(clone_i8_buffer(input_0, 10240));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice2_output, "slice2")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice5_output == nullptr || slice2_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice5 from slice2");
		return nullptr;
	}
#endif
	concat_copy_i8(slice5_output, 32, slice2_output, 32);
	free(slice2_output);
	slice2_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice3 ----- [ENTRY]
	ACENN_DEBUG("Executing slice3...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice3_lma_start,
		(uint32_t)(uintptr_t)__slice3_vma_start,
		(uint32_t)(uintptr_t)__slice3_size
	);
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	slice3_output = main_slice3(clone_i8_buffer(input_0, 10240));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice3_output, "slice3")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice5_output == nullptr || slice3_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice5 from slice3");
		return nullptr;
	}
#endif
	concat_copy_i8(slice5_output, 64, slice3_output, 32);
	free(slice3_output);
	slice3_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice4 ----- [ENTRY]
	ACENN_DEBUG("Executing slice4...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice4_lma_start,
		(uint32_t)(uintptr_t)__slice4_vma_start,
		(uint32_t)(uintptr_t)__slice4_size
	);
	// Entry node: input expressions are chosen by tensor lifetime analysis.
	slice4_output = main_slice4(input_0);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice4_output, "slice4")) {
		return nullptr;
	}
	input_0 = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice5_output == nullptr || slice4_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice5 from slice4");
		return nullptr;
	}
#endif
	concat_copy_i8(slice5_output, 96, slice4_output, 32);
	free(slice4_output);
	slice4_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice5 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice5...");
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice5 already materialized, bytes=2048");
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice6 -----
	ACENN_DEBUG("Executing slice6...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice6_lma_start,
		(uint32_t)(uintptr_t)__slice6_vma_start,
		(uint32_t)(uintptr_t)__slice6_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice6_output = main_slice6(slice5_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice6_output, "slice6")) {
		return nullptr;
	}
	slice5_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice7 -----
	ACENN_DEBUG("Executing slice7...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice7_lma_start,
		(uint32_t)(uintptr_t)__slice7_vma_start,
		(uint32_t)(uintptr_t)__slice7_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice7_output = main_slice7(slice6_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice7_output, "slice7")) {
		return nullptr;
	}
	slice6_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice8 -----
	ACENN_DEBUG("Executing slice8...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice8_lma_start,
		(uint32_t)(uintptr_t)__slice8_vma_start,
		(uint32_t)(uintptr_t)__slice8_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice8_output = main_slice8(slice7_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice8_output, "slice8")) {
		return nullptr;
	}
	slice7_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice9 -----
	ACENN_DEBUG("Executing slice9...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice9_lma_start,
		(uint32_t)(uintptr_t)__slice9_vma_start,
		(uint32_t)(uintptr_t)__slice9_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice9_output = main_slice9(slice8_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice9_output, "slice9")) {
		return nullptr;
	}
	slice8_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice10 -----
	ACENN_DEBUG("Executing slice10...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice10_lma_start,
		(uint32_t)(uintptr_t)__slice10_vma_start,
		(uint32_t)(uintptr_t)__slice10_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice10_output = main_slice10(slice9_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice10_output, "slice10")) {
		return nullptr;
	}
	slice9_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice11 -----
	ACENN_DEBUG("Executing slice11...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice11_lma_start,
		(uint32_t)(uintptr_t)__slice11_vma_start,
		(uint32_t)(uintptr_t)__slice11_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice11_output = main_slice11(slice10_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice11_output, "slice11")) {
		return nullptr;
	}
	slice10_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice12 -----
	ACENN_DEBUG("Executing slice12...");
	
	// Allocate streaming concat output for slice16 before its first producer.
	slice16_output = (int8_t*)malloc(640 * sizeof(int8_t));
	if (slice16_output == nullptr) {
		ACENN_DEBUG("streaming concat malloc failed for slice16, bytes=640");
		return nullptr;
	}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice12_lma_start,
		(uint32_t)(uintptr_t)__slice12_vma_start,
		(uint32_t)(uintptr_t)__slice12_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice12_output = main_slice12(clone_i8_buffer(slice11_output, 2048));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice12_output, "slice12")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice16_output == nullptr || slice12_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice16 from slice12");
		return nullptr;
	}
#endif
	concat_copy_i8(slice16_output, 0, slice12_output, 160);
	free(slice12_output);
	slice12_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice13 -----
	ACENN_DEBUG("Executing slice13...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice13_lma_start,
		(uint32_t)(uintptr_t)__slice13_vma_start,
		(uint32_t)(uintptr_t)__slice13_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice13_output = main_slice13(clone_i8_buffer(slice11_output, 2048));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice13_output, "slice13")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice16_output == nullptr || slice13_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice16 from slice13");
		return nullptr;
	}
#endif
	concat_copy_i8(slice16_output, 160, slice13_output, 160);
	free(slice13_output);
	slice13_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice14 -----
	ACENN_DEBUG("Executing slice14...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice14_lma_start,
		(uint32_t)(uintptr_t)__slice14_vma_start,
		(uint32_t)(uintptr_t)__slice14_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice14_output = main_slice14(clone_i8_buffer(slice11_output, 2048));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice14_output, "slice14")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice16_output == nullptr || slice14_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice16 from slice14");
		return nullptr;
	}
#endif
	concat_copy_i8(slice16_output, 320, slice14_output, 160);
	free(slice14_output);
	slice14_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice15 -----
	ACENN_DEBUG("Executing slice15...");
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice15_lma_start,
		(uint32_t)(uintptr_t)__slice15_vma_start,
		(uint32_t)(uintptr_t)__slice15_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice15_output = main_slice15(slice11_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice15_output, "slice15")) {
		return nullptr;
	}
	slice11_output = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice16_output == nullptr || slice15_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice16 from slice15");
		return nullptr;
	}
#endif
	concat_copy_i8(slice16_output, 480, slice15_output, 160);
	free(slice15_output);
	slice15_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice16 ----- [MERGE - 多输入] [EXIT]
	ACENN_DEBUG("Executing slice16...");
	
	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice16 already materialized, bytes=640");

	// ===== 返回最终结果 =====
	ACENN_DEBUG("main_graph() completed!");
	
	return slice16_output;
}
