// kuiloong.hpp
#ifndef KUILOONG_HPP
#define KUILOONG_HPP

#include "stdint.h"

#ifdef __cplusplus
extern "C" {
#endif

// 声明main_graph函数
// 输入0: model_tensor_63
//   原始维度: 1 x 256 x 3 x 3 (大小: 2304)
//   对齐维度: 1 x 256 x 3 x 16 (大小: 12288)
// 输出数量: 1
// 输出1: model_tensor_56
//   原始维度: 1 x 512 x 1 x 1 (大小: 512)
//   对齐维度: 1 x 512 x 1 x 16 (大小: 8192)
int8_t* main_slice4(
	int8_t* input_0
);

#ifdef __cplusplus
}
#endif

#endif // KUILOONG_HPP