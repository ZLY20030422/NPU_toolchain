#ifndef __DMA_MEMCPY_HPP__
#define __DMA_MEMCPY_HPP__

#include <cstdint>
#include <cstddef>
#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

#ifdef __cplusplus
extern "C" {
#endif
void *memcpy(void *dst, const void *src, size_t n);
#ifdef __cplusplus
}
#endif

/**
 * @brief 内存拷贝函数 (RISC-V 实现)
 * @param dst 目标地址
 * @param src 源地址
 * @param n 拷贝字节数
 * @return 目标地址指针
 */
void *memcpy_rv(void *dst, const void *src, size_t n);

/**
 * @brief 使用 VEU 硬件加速的内存拷贝
 * @param src 源地址
 * @param dst 目标地址
 * @param N 拷贝元素数量
 * @return 成功返回 true，失败返回 false
 */
bool memcpy_veu(int8_t *src, int8_t *dst, int N);

#endif // __DMA_MEMCPY_HPP__