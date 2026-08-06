// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: 8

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
	ACENN_DEBUG("main_graph() started - DAG execution with 8 nodes");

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

	// ===== DAG执行 =====

	// ----- slice1 ----- [ENTRY]
	ACENN_DEBUG("Executing slice1...");

	// Allocate streaming concat output for slice3 before its first producer.
	slice3_output = (int8_t*)malloc(1536 * sizeof(int8_t));
	if (slice3_output == nullptr) {
		ACENN_DEBUG("streaming concat malloc failed for slice3, bytes=1536");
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
	if (slice3_output == nullptr || slice1_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice3 from slice1");
		return nullptr;
	}
#endif
	concat_copy_i8(slice3_output, 0, slice1_output, 48);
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
	slice2_output = main_slice2(input_0);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice2_output, "slice2")) {
		return nullptr;
	}
	input_0 = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice3_output == nullptr || slice2_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice3 from slice2");
		return nullptr;
	}
#endif
	concat_copy_i8(slice3_output, 48, slice2_output, 48);
	free(slice2_output);
	slice2_output = nullptr;

	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);

	// ----- slice3 ----- [MERGE - 多输入]
	ACENN_DEBUG("Executing slice3...");

	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice3 already materialized, bytes=1536");

	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);

	// ----- slice4 -----
	ACENN_DEBUG("Executing slice4...");

	slice_weights_init(
		(uint32_t)(uintptr_t)__slice4_lma_start,
		(uint32_t)(uintptr_t)__slice4_vma_start,
		(uint32_t)(uintptr_t)__slice4_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice4_output = main_slice4(slice3_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice4_output, "slice4")) {
		return nullptr;
	}
	slice3_output = nullptr;

	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);

	// ----- slice5 -----
	ACENN_DEBUG("Executing slice5...");

	slice_weights_init(
		(uint32_t)(uintptr_t)__slice5_lma_start,
		(uint32_t)(uintptr_t)__slice5_vma_start,
		(uint32_t)(uintptr_t)__slice5_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice5_output = main_slice5(slice4_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice5_output, "slice5")) {
		return nullptr;
	}
	slice4_output = nullptr;

	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);

	// ----- slice6 -----
	ACENN_DEBUG("Executing slice6...");

	// Allocate streaming concat output for slice8 before its first producer.
	slice8_output = (int8_t*)malloc(640 * sizeof(int8_t));
	if (slice8_output == nullptr) {
		ACENN_DEBUG("streaming concat malloc failed for slice8, bytes=640");
		return nullptr;
	}
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice6_lma_start,
		(uint32_t)(uintptr_t)__slice6_vma_start,
		(uint32_t)(uintptr_t)__slice6_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice6_output = main_slice6(clone_i8_buffer(slice5_output, 1536));
	if (!KUILOONG_CHECK_I8_OUTPUT(slice6_output, "slice6")) {
		return nullptr;
	}
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice8_output == nullptr || slice6_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice8 from slice6");
		return nullptr;
	}
#endif
	concat_copy_i8(slice8_output, 0, slice6_output, 320);
	free(slice6_output);
	slice6_output = nullptr;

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
	slice7_output = main_slice7(slice5_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice7_output, "slice7")) {
		return nullptr;
	}
	slice5_output = nullptr;
#ifndef KUILOONG_DISABLE_RUNTIME_CHECKS
	if (slice8_output == nullptr || slice7_output == nullptr) {
		ACENN_DEBUG("streaming concat input invalid for slice8 from slice7");
		return nullptr;
	}
#endif
	concat_copy_i8(slice8_output, 320, slice7_output, 320);
	free(slice7_output);
	slice7_output = nullptr;

	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);

	// ----- slice8 ----- [MERGE - 多输入] [EXIT]
	ACENN_DEBUG("Executing slice8...");

	// Streaming concat node: output was filled incrementally by producer slices.
	ACENN_DEBUG("Streaming concat slice8 already materialized, bytes=640");

	// ===== 返回最终结果 =====
	ACENN_DEBUG("main_graph() completed!");

	return slice8_output;
}
