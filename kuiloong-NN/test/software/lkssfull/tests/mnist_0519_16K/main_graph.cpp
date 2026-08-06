// main_graph.cpp - DAG批处理版本（支持分支结构）
// 自动生成 - 由 generate_batch.py 生成
// DAG节点数: 20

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

extern "C" {
int8_t* Kui_Conv_To(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
					int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
					int16_t* bias, int32_t bias_len,
					int32_t stride, int32_t pad_H, int32_t pad_W,
					int16_t* scale, int32_t scale_n,
					int8_t* output);
extern int8_t KuiConv_model_Conv_9_block1_conv3x3_0_weight_quant_1_conv2d_ic_k_oc[];
extern int16_t KuiConv_model_Conv_9_block1_conv3x3_0_bias_scaled_round_1[];
extern int16_t KuiConv_model_Conv_9_model_Conv_9_scale_1[];
extern int8_t KuiConv_model_Conv_18_block2_conv3x3_0_weight_quant_1_conv2d_ic_k_oc[];
extern int16_t KuiConv_model_Conv_18_block2_conv3x3_0_bias_scaled_round_1[];
extern int16_t KuiConv_model_Conv_18_model_Conv_18_scale_1[];
extern int8_t KuiConv_model_Conv_27_block3_conv3x3_0_weight_quant_1_conv2d_ic_k_oc[];
extern int16_t KuiConv_model_Conv_27_block3_conv3x3_0_bias_scaled_round_1[];
extern int16_t KuiConv_model_Conv_27_model_Conv_27_scale_1[];
}

static int8_t* main_slice5_reuse(int8_t* input_0, int8_t* output_0)
{
	return Kui_Conv_To(input_0, 1, 16, 16, 16, KuiConv_model_Conv_9_block1_conv3x3_0_weight_quant_1_conv2d_ic_k_oc, 16, 16, 3, 3, KuiConv_model_Conv_9_block1_conv3x3_0_bias_scaled_round_1, 16, 1, 1, 1, KuiConv_model_Conv_9_model_Conv_9_scale_1, 1, output_0);
}

static int8_t* main_slice11_reuse(int8_t* input_0, int8_t* output_0)
{
	return Kui_Conv_To(input_0, 1, 16, 16, 16, KuiConv_model_Conv_18_block2_conv3x3_0_weight_quant_1_conv2d_ic_k_oc, 16, 16, 3, 3, KuiConv_model_Conv_18_block2_conv3x3_0_bias_scaled_round_1, 16, 1, 1, 1, KuiConv_model_Conv_18_model_Conv_18_scale_1, 1, output_0);
}

static int8_t* main_slice17_reuse(int8_t* input_0, int8_t* output_0)
{
	return Kui_Conv_To(input_0, 1, 16, 16, 16, KuiConv_model_Conv_27_block3_conv3x3_0_weight_quant_1_conv2d_ic_k_oc, 16, 16, 3, 3, KuiConv_model_Conv_27_block3_conv3x3_0_bias_scaled_round_1, 16, 1, 1, 1, KuiConv_model_Conv_27_model_Conv_27_scale_1, 1, output_0);
}


int8_t* main_graph(int8_t* input_0)
{
	ACENN_DEBUG_LITE_CODE(1, 20, "main_graph() started - DAG execution with %d nodes", 20);
	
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
	// Single-input node: output reuses its last-use input buffer.
	slice5_output = main_slice5_reuse(slice4_output, slice4_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice5_output, 5)) {
		return nullptr;
	}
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
	slice5_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice7 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 7, "Executing slice%d...", 7);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice7_lma_start,
		(uint32_t)(uintptr_t)__slice7_vma_start,
		(uint32_t)(uintptr_t)__slice7_size
	);
	// Merge node: input expressions are chosen by tensor lifetime analysis.
	slice7_output = main_slice7(slice6_output, slice1_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice7_output, 7)) {
		return nullptr;
	}
	slice6_output = nullptr;
	free(slice1_output);
	slice1_output = nullptr;
	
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
	slice8_output = main_slice8(slice7_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice8_output, 8)) {
		return nullptr;
	}
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice9 -----
	ACENN_DEBUG_LITE_CODE(2, 9, "Executing slice%d...", 9);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice9_lma_start,
		(uint32_t)(uintptr_t)__slice9_vma_start,
		(uint32_t)(uintptr_t)__slice9_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice9_output = main_slice9(slice8_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice9_output, 9)) {
		return nullptr;
	}
	free(slice8_output);
	slice8_output = nullptr;
	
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
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice11_lma_start,
		(uint32_t)(uintptr_t)__slice11_vma_start,
		(uint32_t)(uintptr_t)__slice11_size
	);
	// Single-input node: output reuses its last-use input buffer.
	slice11_output = main_slice11_reuse(slice10_output, slice10_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice11_output, 11)) {
		return nullptr;
	}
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
	slice12_output = main_slice12(slice11_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice12_output, 12)) {
		return nullptr;
	}
	slice11_output = nullptr;
	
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
	slice13_output = main_slice13(slice12_output, slice7_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice13_output, 13)) {
		return nullptr;
	}
	slice12_output = nullptr;
	free(slice7_output);
	slice7_output = nullptr;
	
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
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice17 -----
	ACENN_DEBUG_LITE_CODE(2, 17, "Executing slice%d...", 17);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice17_lma_start,
		(uint32_t)(uintptr_t)__slice17_vma_start,
		(uint32_t)(uintptr_t)__slice17_size
	);
	// Single-input node: output reuses its last-use input buffer.
	slice17_output = main_slice17_reuse(slice16_output, slice16_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice17_output, 17)) {
		return nullptr;
	}
	slice16_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice18 -----
	ACENN_DEBUG_LITE_CODE(2, 18, "Executing slice%d...", 18);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice18_lma_start,
		(uint32_t)(uintptr_t)__slice18_vma_start,
		(uint32_t)(uintptr_t)__slice18_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice18_output = main_slice18(slice17_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice18_output, 18)) {
		return nullptr;
	}
	slice17_output = nullptr;
	
	// 预加载下一个节点的全局区到 pong 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(pong_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice19 ----- [MERGE - 多输入]
	ACENN_DEBUG_LITE_CODE(2, 19, "Executing slice%d...", 19);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice19_lma_start,
		(uint32_t)(uintptr_t)__slice19_vma_start,
		(uint32_t)(uintptr_t)__slice19_size
	);
	// Merge node: input expressions are chosen by tensor lifetime analysis.
	slice19_output = main_slice19(slice18_output, slice13_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice19_output, 19)) {
		return nullptr;
	}
	slice18_output = nullptr;
	free(slice13_output);
	slice13_output = nullptr;
	
	// 预加载下一个节点的全局区到 ping 缓冲区
	// TODO: 使用DMA异步加载下一个slice的全局数据
	// dma_load_global_data(ping_buffer, next_global_addr, GLOBAL_SIZE);
	
	// ----- slice20 ----- [EXIT]
	ACENN_DEBUG_LITE_CODE(2, 20, "Executing slice%d...", 20);
	
	slice_weights_init(
		(uint32_t)(uintptr_t)__slice20_lma_start,
		(uint32_t)(uintptr_t)__slice20_vma_start,
		(uint32_t)(uintptr_t)__slice20_size
	);
	// Single-input node: input expression is chosen by tensor lifetime analysis.
	slice20_output = main_slice20(slice19_output);
	if (!KUILOONG_CHECK_I8_OUTPUT(slice20_output, 20)) {
		return nullptr;
	}
	free(slice19_output);
	slice19_output = nullptr;

	// ===== 返回最终结果 =====
	ACENN_DEBUG_LITE_CODE(4, 20, "main_graph() completed!");
	
	return slice20_output;
}
