
#include "stdlib/first_fit.hpp"

// Keep a small gap between heap top and stack bottom to avoid stack-frame clobbering.
#ifndef HEAP_STACK_GUARD_BYTES
#define HEAP_STACK_GUARD_BYTES 512u
#endif

static unsigned long g_heap_start_addr = 0;
static unsigned long g_heap_end_exclusive = 0;

// 辅助函数：检查指针是否在堆范围内
static inline int is_valid_heap_ptr(void* ptr) {
    unsigned long addr = (unsigned long)ptr;
  return (addr >= g_heap_start_addr && addr < g_heap_end_exclusive);
}

// 辅助函数：验证header完整性
static int validate_header(union header *h, const char* context) {
#ifdef ENABLE_MEMORY_GUARD
    // 哨兵节点 list_a 可以在堆外，跳过对它的检查
    if (h == &list_a) {
        return 1;
    }

    if (!is_valid_heap_ptr(h)) {
        ACENN_DEBUG("❌ [%s] Invalid header pointer: %p (not in heap range)", context, h);
        return 0;
    }

    if (h->meta.canary != CANARY_MAGIC) {
        ACENN_DEBUG("❌ [%s] Header corrupted! Canary: 0x%x (expected: 0x%x) at %p",
                    context, h->meta.canary, CANARY_MAGIC, h);
        return 0;
    }

    // next 指针允许指向哨兵节点或堆内的节点
    if (h->meta.next != &list_a && !is_valid_heap_ptr(h->meta.next)) {
        ACENN_DEBUG("❌ [%s] Header corrupted! next pointer: %p (not in heap range)",
                    context, h->meta.next);
      ACENN_DEBUG("❌ Heap range: %x - %x", g_heap_start_addr, g_heap_end_exclusive - 1ul);
        return 0;
    }
#endif
    return 1;
}

static void* ff_memset(void* ptr, int c, unsigned int size) {
  char* p = (char*)ptr;
  for (unsigned int i = 0; i < size; i++) {
    p[i] = (char)c;
  }
  return ptr;
}

static void* ff_memmove(void* dest, const void* src, unsigned int size) {
  char* d = (char*)dest;
  const char* s = (const char*)src;

  if (d < s) {
    for (unsigned int i = 0; i < size; i++) {
      d[i] = s[i];
    }
  } else if (d > s) {
    for (unsigned int i = size; i > 0; i--) {
      d[i-1] = s[i-1];
    }
  }
  return dest;
}

void init_heap() {
//   printf_("First fit Initializing heap...\n");
  ACENN_DEBUG("First fit Initializing heap...\n");
    if (heap_initialized_a) return;

    g_heap_start_addr = (unsigned long)heap_a;
    g_heap_end_exclusive = (unsigned long)MEM_END + 1ul;
    {
      unsigned long stack_guard_top = (unsigned long)STACK_START;
      if (stack_guard_top > HEAP_STACK_GUARD_BYTES) {
        unsigned long safe_heap_end = stack_guard_top - HEAP_STACK_GUARD_BYTES;
        if (safe_heap_end > g_heap_start_addr && safe_heap_end < g_heap_end_exclusive) {
          g_heap_end_exclusive = safe_heap_end;
        }
      }
    }

    // 验证堆起始地址是否16字节对齐
    if ((unsigned long)heap_a % ALIGNMENT != 0) {
      return;  // 起始地址未对齐，初始化失败
    }

    if (g_heap_end_exclusive <= g_heap_start_addr + sizeof(union header)) {
      ACENN_DEBUG("❌ Heap init failed: usable heap too small [%x, %x)",
                  g_heap_start_addr, g_heap_end_exclusive);
      return;
    }

    union header *initial_block = (union header*)g_heap_start_addr;
    // 计算堆区域能容纳的header数量（减去自身头部）
    unsigned long usable_bytes = g_heap_end_exclusive - g_heap_start_addr;
    initial_block->meta.len = (unsigned)(usable_bytes / sizeof(union header)) - 1u;
    initial_block->meta.next = &list_a;  // 形成环形链表
#ifdef ENABLE_MEMORY_GUARD
    initial_block->meta.canary = CANARY_MAGIC;
#endif

    // 初始化哨兵节点
    list_a.meta.next = initial_block;
    list_a.meta.len = 0;
#ifdef ENABLE_MEMORY_GUARD
    list_a.meta.canary = CANARY_MAGIC;
#endif

    first_a = &list_a;
    heap_initialized_a = 1;
}

void ff_free(void* ptr) {
    if (!heap_initialized_a || ptr == NULL) return;

    // 检查地址是否在有效范围内 (MEM_START 到 MEM_END)
    unsigned long addr = (unsigned long)ptr;
    if (addr < g_heap_start_addr || addr >= g_heap_end_exclusive) {
        ACENN_DEBUG("❌ ff_free error: addr %x out of range! Valid range: %x - %x",
            addr, g_heap_start_addr, g_heap_end_exclusive - 1ul);
        return;
    }

    ACENN_DEBUG("ff_free addr: %x", ptr);

    // 从用户指针反向计算实际块头部（考虑对齐偏移）
    union header *user_ptr = (union header*)ptr;
    union header *block = (union header*)user_ptr - 1;

    // 验证要释放的块的header完整性（只检查canary，不检查next因为它可能未初始化）
#ifdef ENABLE_MEMORY_GUARD
    if (block != &list_a && is_valid_heap_ptr(block)) {
        if (block->meta.canary != CANARY_MAGIC) {
            ACENN_DEBUG("❌ Block header at %p is corrupted! Canary: 0x%x (expected: 0x%x)",
                        block, block->meta.canary, CANARY_MAGIC);
            ACENN_DEBUG("❌ User pointer: %p, Block len: %u", ptr, block->meta.len);
            return;
        }
    }
#endif

    union header *iter = first_a;

    /* 找到按地址排序的插入位置 */
    while (block <= iter || block >= iter->meta.next) {
      if ((block > iter || block < iter->meta.next) && iter >= iter->meta.next) {
        break;
      }

      // 在遍历过程中验证当前节点
      if (!validate_header(iter, "ff_free:iter")) {
          ACENN_DEBUG("❌ Free list corrupted at iter=%p during free of %p", iter, ptr);
          return;
      }

      iter = iter->meta.next;
    }

    // 合并后向块
    if (block + block->meta.len == iter->meta.next) {
      block->meta.len += iter->meta.next->meta.len;
      block->meta.next = iter->meta.next->meta.next;
    } else {
      block->meta.next = iter->meta.next;
    }
    // 合并前向块
    if (iter + iter->meta.len == block) {
      iter->meta.len += block->meta.len;
      iter->meta.next = block->meta.next;
    } else {
      iter->meta.next = block;
    }

    first_a = iter;
}

void* ff_malloc(size_t size) {
    if (!heap_initialized_a || size == 0) return NULL;

    size_t align_size = (size + ALIGNMENT - 1) & ~(ALIGNMENT - 1);

    union header *p, *prev;
    prev = first_a;

    // 计算实际需要的总空间
    unsigned int header_size = sizeof(union header);
    unsigned int total_size = align_size;

    // 转换为header单位
    unsigned true_size = (total_size + header_size - 1) / header_size + 1;

    p = prev->meta.next;
    int loop_count = 0;
    while (1) {
      // 防止无限循环
      if (++loop_count > 1000) {
          ACENN_DEBUG("❌ malloc: potential infinite loop detected!");
          return NULL;
      }

      // 验证当前块的完整性
      if (!validate_header(p, "ff_malloc:search")) {
          ACENN_DEBUG("❌ Free list corrupted during malloc of size %u", size);
          return NULL;
      }

      if (p->meta.len >= true_size) {  // 找到足够大的块
        if (p->meta.len == true_size) {
          prev->meta.next = p->meta.next;
#ifdef ENABLE_MEMORY_GUARD
          p->meta.canary = CANARY_MAGIC;
#endif
        } else {
          p->meta.len -= true_size;
          p += p->meta.len;
          p->meta.len = true_size;
          p->meta.next = NULL;  // 初始化next指针，避免垃圾值
#ifdef ENABLE_MEMORY_GUARD
          p->meta.canary = CANARY_MAGIC;  // 设置新块的金丝雀
#endif
        }

        unsigned char *user_ptr = (unsigned char*)(p + 1);  // 跳过header

        first_a = prev;
        ACENN_DEBUG("ff_malloc addr: %x, size: %u, header: %p, true_size: %u headers",
                    user_ptr, size, p, true_size);
        ACENN_DEBUG("→ Block range: %p - %p (next block header starts at: %p)",
                    user_ptr, (unsigned char*)user_ptr + align_size - 1, (unsigned char*)p + true_size * sizeof(union header));
        return user_ptr;
      }

      if (p == first_a) {  // 内存耗尽
        unsigned int max_free_payload = 0;
        unsigned int total_free_payload = 0;
        union header *q = first_a->meta.next;
        int oom_scan_guard = 0;
        while (q != NULL && oom_scan_guard++ < 1000) {
          if (q != &list_a) {
            unsigned int payload = (q->meta.len > 1u) ? (q->meta.len - 1u) * sizeof(union header) : 0u;
            total_free_payload += payload;
            if (payload > max_free_payload) {
              max_free_payload = payload;
            }
          }
          if (q == first_a) {
            break;
          }
          q = q->meta.next;
        }
        ACENN_DEBUG_LITE_CODE(11, max_free_payload, "malloc max free payload: %u", max_free_payload);
        ACENN_DEBUG_LITE_CODE(16, total_free_payload, "malloc total free payload: %u", total_free_payload);
        ACENN_DEBUG_LITE_CODE(10, size, "❌ malloc: Out of memory! Requested: %u bytes", size);
        return NULL;
      }

      prev = p;
      p = p->meta.next;
    }
}

void* calloc(size_t num, size_t len) {
  size_t total = num * len;
  void* ptr = ff_malloc(total);
  if (ptr != NULL) {
    ff_memset(ptr, 0, total);
  }
  return ptr;
}

void* realloc(void* ptr, size_t new_size) {
  if (ptr == NULL) return ff_malloc(new_size);
  if (new_size == 0) {
    ff_free(ptr);
    return NULL;
  }

  unsigned char *user_ptr = (unsigned char*)ptr;
  unsigned int offset = *(unsigned int*)(user_ptr - sizeof(unsigned int));
  union header *old_block = (union header*)(user_ptr - offset - sizeof(union header));
  size_t old_size = (old_block->meta.len * sizeof(union header)) -
                   sizeof(union header) - sizeof(unsigned int) - offset;

  void* new_ptr = ff_malloc(new_size);
  if (new_ptr == NULL) return NULL;

  size_t copy_size = (new_size < old_size) ? new_size : old_size;
  ff_memmove(new_ptr, ptr, copy_size);

  ff_free(ptr);
  return new_ptr;
}
