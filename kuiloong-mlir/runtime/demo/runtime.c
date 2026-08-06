#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

// 声明外部数组（不分配内存）
extern char weight1[16];
extern char kernel1[16];
extern char weight2[16];
extern char kernel2[16];
extern char weight3[16];
extern char kernel3[16];
extern char fm[16];

extern uint64_t main_graph(uint64_t, uint64_t, uint64_t, 
                          uint64_t, uint64_t, uint64_t, uint64_t);

int8_t d[16];
uint64_t muladd(uint64_t a, uint64_t b, uint64_t c) {
    // 将i64转换为指针
    int8_t *ptr_a = (int8_t*)a;
    int8_t *ptr_b = (int8_t*)b;
    int8_t *ptr_c = (int8_t*)c;
    // 执行计算
    for (int i = 0; i < 16; i++) {
        d[i] = ptr_a[i] * ptr_b[i] + ptr_c[i];
    }
    
    // 返回结果数组的指针（转换为i64）
    return (uint64_t)(uintptr_t)d;
}

//  用于 demo.py
int runtime_main() {
    printf("weight1: 0x%x\n", weight1);
    for (int i = 0; i < 16; ++i) {
        printf("weight1[%d]: %hhd\n", i, weight1[i]);
    }
    
    // 调用main_graph，传递指针的uint64_t表示
    uint64_t result_ptr = main_graph(
        (uint64_t)(uintptr_t)fm,
        (uint64_t)(uintptr_t)weight1,
        (uint64_t)(uintptr_t)kernel1,
        (uint64_t)(uintptr_t)weight2,
        (uint64_t)(uintptr_t)kernel2,
        (uint64_t)(uintptr_t)weight3,
        (uint64_t)(uintptr_t)kernel3
    );
    
    // 转换结果指针并复制到数组
    int8_t *result = (int8_t*)(uintptr_t)result_ptr;
    int8_t result_array[16];
    for (int i = 0; i < 16; i++) {
        result_array[i] = result[i];
    }
    
    // 打印结果
    printf("计算结果：\n");
    for (int i = 0; i < 16; i++) {
        printf("result[%d] = %hhd\n", i, result_array[i]);
    }
    return 0;
}
