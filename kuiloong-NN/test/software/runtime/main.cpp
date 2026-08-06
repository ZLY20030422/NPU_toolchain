// ----- kuiloong
#include "kuiloong.hpp"

// ----- component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"

#define Printf printf_

int main()
{ 
	// ACENN_DEBUG("kuiloongNN main() started!");
	malloc_initial();

	// ACENN_DEBUG("kuiloongNN input/output malloc!");
	// // 输入0: model_tensor_63
	// // 原始维度: 1 x 256 x 3 x 3, 原始大小: 2304
	// // 对齐维度: 1 x 256 x 3 x 16, 对齐大小: 12288 (16字节对齐)
	// int8_t *input_0 = (int8_t *)malloc(12288 * sizeof(int8_t));
	// for(int i = 0; i < 12288; i++){
	// 	input_0[i] = (int8_t)(i % 256); // 测试数据填充
	// }
	
	// // 输出矩阵分配
	// // 输出矩阵 - model_tensor_56
	// // 原始维度: 1 x 512 x 1 x 1, 原始大小: 512
	// // 对齐维度: 1 x 512 x 1 x 16, 对齐大小: 8192 (16字节对齐)
	// int8_t *output_matrix = (int8_t *)malloc(8192 * sizeof(int8_t));

	// ACENN_DEBUG("kuiloongNN main_graph() started!");
	// // 执行主计算图
	// output_matrix = main_slice4(input_0);

	// ACENN_DEBUG("kuiloongNN main_graph() completed!");
	
	// // 释放内存
	// free(output_matrix);
	
	// ACENN_DEBUG("kuiloongNN main_graph() over!");

	asm("ebreak;"); // 中断，停止运行
	return 0;
}