
#include "stdlib/config.hpp"
#include "stdlib/printf.hpp"
#include <cstddef>
#define HEAP_START  MEM_START   // 堆起始地址
#define HEAP_SIZE   (MEM_END - MEM_START)  // 堆空间计算
#define NALLOC      128            // 最小分配单位
#define ALIGNMENT   16             // 128 bit 对齐
#define NULL        0

// 读取mscratch寄存器（RISC-V内联汇编）
static inline uint32_t get_mscratch() {
    uint32_t val;
    __asm__ __volatile__(
        "csrr %0, mscratch"  // 读取mscratch到val（若寄存器是地址，用csrr %0, 0xXXX）
        : "=r" (val)
        :
        : "memory"
    );
    return val & 0x1;  // 只关注最低位（0或1）
}

union header {
  struct {
    union header *next;  // 下一个空闲块
    unsigned len;        // 块长度
  } meta;
  unsigned char align[ALIGNMENT];
};

// static char * const heap = (char * const)HEAP_START;
// static union header list;        // 哨兵节点
// static union header *first = NULL;
// static int heap_initialized = 0;  // 堆初始化标志

// 定义两个区域的起始地址
#define HEAP_START_A (0x20018000)
#define HEAP_START_B (0x20028000)

// 第一组：绑定到 ram_a（0x20010000），mscratch=0 时使用
static char * const heap_a __attribute__((section(".heap_vars_a"))) = (char * const)HEAP_START_A;
static union header list_a __attribute__((section(".heap_vars_a")));
static union header *first_a __attribute__((section(".heap_vars_a"))) = NULL;
static int heap_initialized_a __attribute__((section(".heap_vars_a"))) = 0;

// 第二组：绑定到 ram_b（0x20020000），mscratch=1 时使用
static char * const heap_b __attribute__((section(".heap_vars_b"))) = (char * const)HEAP_START_B;
static union header list_b __attribute__((section(".heap_vars_b")));
static union header *first_b __attribute__((section(".heap_vars_b"))) = NULL;
static int heap_initialized_b __attribute__((section(".heap_vars_b"))) = 0;

static inline unsigned int align_offset(void *ptr) {
  unsigned long addr = (unsigned long)ptr;
  unsigned int offset = (ALIGNMENT - (addr % ALIGNMENT)) % ALIGNMENT;
  return offset;
}

static void* ff_memset(void* ptr, int c, unsigned int size);
static void* ff_memmove(void* dest, const void* src, unsigned int size);
void init_heap();
void ff_free(void* ptr);
void* ff_malloc(size_t size);
void* calloc(size_t num, size_t len);
void* realloc(void* ptr, size_t new_size);
void set_zero_heap_initialized();

