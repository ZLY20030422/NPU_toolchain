#ifndef __DMA_MEMCPY_HPP__
#define __DMA_MEMCPY_HPP__

#include <cstdint>
#include <cstddef>
#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


extern "C" void* memcpy(void* dest, const void* src, size_t len)
{
  if ((((uintptr_t)dest | (uintptr_t)src | len) & (sizeof(uintptr_t)-1)) == 0) {
        const uintptr_t* s = reinterpret_cast<const uintptr_t*>(src);
        uintptr_t* d = reinterpret_cast<uintptr_t*>(dest);
        uintptr_t* end = reinterpret_cast<uintptr_t*>(reinterpret_cast<char*>(dest) + len);
    while (d + 8 < end) {
      uintptr_t reg[8] = {s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]};
      d[0] = reg[0];
      d[1] = reg[1];
      d[2] = reg[2];
      d[3] = reg[3];
      d[4] = reg[4];
      d[5] = reg[5];
      d[6] = reg[6];
      d[7] = reg[7];
      d += 8;
      s += 8;
    }
    while (d < end)
      *d++ = *s++;
  } else {
        const char* s = reinterpret_cast<const char*>(src);
        char* d = reinterpret_cast<char*>(dest);
        while (d < (reinterpret_cast<char*>(dest) + len))
      *d++ = *s++;
  }
  return dest;
}


void *memcpy_rv(void *dst, const void *src, size_t n) {
    auto d = reinterpret_cast<uint8_t *>(dst);
    auto s = reinterpret_cast<const uint8_t *>(src);

    // 64-bit aligned
    if ((reinterpret_cast<uintptr_t>(d) & 7) == 0 &&
        (reinterpret_cast<uintptr_t>(s) & 7) == 0) {
        auto d64 = reinterpret_cast<uint64_t *>(d);
        auto s64 = reinterpret_cast<const uint64_t *>(s);
        while (n >= 8) {
            *d64++ = *s64++;
            n -= 8;
        }
        d = reinterpret_cast<uint8_t *>(d64);
        s = reinterpret_cast<const uint8_t *>(s64);
    }
    // 32-bit aligned
    else if ((reinterpret_cast<uintptr_t>(d) & 3) == 0 &&
             (reinterpret_cast<uintptr_t>(s) & 3) == 0) {
        auto d32 = reinterpret_cast<uint32_t *>(d);
        auto s32 = reinterpret_cast<const uint32_t *>(s);
        while (n >= 4) {
            *d32++ = *s32++;
            n -= 4;
        }
        d = reinterpret_cast<uint8_t *>(d32);
        s = reinterpret_cast<const uint8_t *>(s32);
    }

    // byte tail
    while (n--) {
        *d++ = *s++;
    }

    return dst;
}


bool memcpy_veu(int8_t *src, int8_t *dst, int N)
{
    ACENN_DEBUG("VEU memcpy: src=0x%08x, dst=0x%08x, N=%d",
                (uint32_t)(uintptr_t)src,
                (uint32_t)(uintptr_t)dst,
                N);

    uint32_t raddr = (uint32_t)(uintptr_t)src;
    uint32_t waddr = (uint32_t)(uintptr_t)dst;

    // 等待 VEU 就绪
    kuiloong_ace_veu_wait_idle();

    __kuiloong_ace_vsetcsr(
        SCALAR_EN(0) |
        WRITE_BACK(1) |
        CLEAR_OB(1) |
        MODE(CFG_I8) |
        SHIFT(0) |
        RESET(0), VEUCFG);
    __kuiloong_ace_vsetcsr(8 * N, VEUVLEN);
    __kuiloong_ace_vsetcsr(0xFFFFFFFF, VEUMASK);
    __kuiloong_ace_vsetcsr(waddr, VEUWADDR);

    // 纯数据搬移
    __kuiloong_ace_vmv(raddr);

    // 等待完成
    kuiloong_ace_veu_wait_idle();

    return true;
}

#endif // __DMA_MEMCPY_HPP__
