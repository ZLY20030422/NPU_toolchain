// component
#include "stdint.h"
#include "string.h"
#include "stdlib/time.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"


// First-fit 算法测试用例集合
void test_basic_alloc_free() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 1: 基本分配和释放");
	ACENN_DEBUG("========================================");
	
	char *p1 = (char *)malloc(64);
	ACENN_DEBUG("分配 64 bytes: %p", p1);
	
	char *p2 = (char *)malloc(128);
	ACENN_DEBUG("分配 128 bytes: %p", p2);
	
	char *p3 = (char *)malloc(256);
	ACENN_DEBUG("分配 256 bytes: %p", p3);
	
	// 按顺序释放
	free(p1);
	ACENN_DEBUG("释放 p1");
	free(p2);
	ACENN_DEBUG("释放 p2");
	free(p3);
	ACENN_DEBUG("释放 p3");
	
	ACENN_DEBUG("✓ Test 1 完成\n");
}

void test_fragmentation() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 2: 内存碎片化测试");
	ACENN_DEBUG("========================================");
	
	char *blocks[5];
	
	// 分配5个块
	for (int i = 0; i < 5; i++) {
		blocks[i] = (char *)malloc(128);
		ACENN_DEBUG("分配 block[%d]: %p", i, blocks[i]);
	}
	
	// 释放中间的块，制造碎片
	free(blocks[1]);
	ACENN_DEBUG("释放 block[1] (制造碎片)");
	free(blocks[3]);
	ACENN_DEBUG("释放 block[3] (制造碎片)");
	
	// 尝试分配小块，应该能复用碎片空间
	char *small = (char *)malloc(64);
	ACENN_DEBUG("分配 64 bytes (复用碎片): %p", small);
	
	// 清理
	free(blocks[0]);
	free(blocks[2]);
	free(blocks[4]);
	free(small);
	
	ACENN_DEBUG("✓ Test 2 完成\n");
}

void test_coalescing() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 3: 内存合并测试");
	ACENN_DEBUG("========================================");
	
	char *p1 = (char *)malloc(128);
	char *p2 = (char *)malloc(128);
	char *p3 = (char *)malloc(128);
	
	ACENN_DEBUG("分配 p1: %p", p1);
	ACENN_DEBUG("分配 p2: %p", p2);
	ACENN_DEBUG("分配 p3: %p", p3);
	
	// 按顺序释放相邻块，测试合并
	free(p1);
	ACENN_DEBUG("释放 p1");
	free(p2);
	ACENN_DEBUG("释放 p2 (应与p1合并)");
	free(p3);
	ACENN_DEBUG("释放 p3 (应与p1+p2合并)");
	
	// 分配大块，应该能使用合并后的空间
	char *large = (char *)malloc(384);
	ACENN_DEBUG("分配 384 bytes (使用合并空间): %p", large);
	
	free(large);
	ACENN_DEBUG("✓ Test 3 完成\n");
}

void test_reverse_free() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 4: 逆序释放测试");
	ACENN_DEBUG("========================================");
	
	char *blocks[4];
	
	for (int i = 0; i < 4; i++) {
		blocks[i] = (char *)malloc(100);
		ACENN_DEBUG("分配 block[%d]: %p", i, blocks[i]);
	}
	
	// 逆序释放
	for (int i = 3; i >= 0; i--) {
		free(blocks[i]);
		ACENN_DEBUG("释放 block[%d]", i);
	}
	
	ACENN_DEBUG("✓ Test 4 完成\n");
}

void test_mixed_sizes() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 5: 混合大小分配测试");
	ACENN_DEBUG("========================================");
	
	char *p1 = (char *)malloc(16);
	char *p2 = (char *)malloc(256);
	char *p3 = (char *)malloc(32);
	char *p4 = (char *)malloc(512);
	char *p5 = (char *)malloc(8);
	
	ACENN_DEBUG("分配 16: %p", p1);
	ACENN_DEBUG("分配 256: %p", p2);
	ACENN_DEBUG("分配 32: %p", p3);
	ACENN_DEBUG("分配 512: %p", p4);
	ACENN_DEBUG("分配 8: %p", p5);
	
	free(p2);
	free(p4);
	free(p1);
	free(p5);
	free(p3);
	
	ACENN_DEBUG("✓ Test 5 完成\n");
}

void test_reallocation() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 6: 重复分配相同地址测试");
	ACENN_DEBUG("========================================");
	
	char *first_alloc = (char *)malloc(128);
	ACENN_DEBUG("首次分配 128: %p", first_alloc);
	
	free(first_alloc);
	ACENN_DEBUG("释放");
	
	// 再次分配相同大小，应该得到相同地址
	char *second_alloc = (char *)malloc(128);
	ACENN_DEBUG("再次分配 128: %p", second_alloc);
	
	if (first_alloc == second_alloc) {
		ACENN_DEBUG("✓ 成功复用地址");
	} else {
		ACENN_DEBUG("⚠ 地址不同 (也可能正常)");
	}
	
	free(second_alloc);
	ACENN_DEBUG("✓ Test 6 完成\n");
}

void test_boundary_sizes() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 7: 边界大小测试");
	ACENN_DEBUG("========================================");
	
	// 测试对齐边界
	char *p1 = (char *)malloc(1);
	ACENN_DEBUG("分配 1 byte: %p", p1);
	
	char *p2 = (char *)malloc(15);
	ACENN_DEBUG("分配 15 bytes: %p", p2);
	
	char *p3 = (char *)malloc(16);
	ACENN_DEBUG("分配 16 bytes (对齐): %p", p3);
	
	char *p4 = (char *)malloc(17);
	ACENN_DEBUG("分配 17 bytes: %p", p4);
	
	free(p1);
	free(p2);
	free(p3);
	free(p4);
	
	ACENN_DEBUG("✓ Test 7 完成\n");
}

void test_data_integrity() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 8: 数据完整性测试");
	ACENN_DEBUG("========================================");
	
	char *buffer = (char *)malloc(64);
	ACENN_DEBUG("分配 64 bytes: %p", buffer);
	
	// 写入数据
	for (int i = 0; i < 64; i++) {
		buffer[i] = (char)(i & 0xFF);
	}
	ACENN_DEBUG("写入测试数据");
	
	// 验证数据
	int errors = 0;
	for (int i = 0; i < 64; i++) {
		if (buffer[i] != (char)(i & 0xFF)) {
			errors++;
		}
	}
	
	if (errors == 0) {
		ACENN_DEBUG("✓ 数据完整性验证通过");
	} else {
		ACENN_DEBUG("❌ 数据错误: %d 个字节", errors);
	}
	
	free(buffer);
	ACENN_DEBUG("✓ Test 8 完成\n");
}

void test_stress() {
	ACENN_DEBUG("========================================");
	ACENN_DEBUG("Test 9: 压力测试 (多次分配释放)");
	ACENN_DEBUG("========================================");
	
	for (int round = 0; round < 3; round++) {
		ACENN_DEBUG("--- Round %d ---", round + 1);
		
		char *blocks[8];
		for (int i = 0; i < 8; i++) {
			blocks[i] = (char *)malloc(64 + i * 16);
		}
		
		for (int i = 0; i < 8; i++) {
			free(blocks[i]);
		}
	}
	
	ACENN_DEBUG("✓ Test 9 完成\n");
}

void main()
{
	// malloc初始化
	malloc_initial();
	ACENN_DEBUG("======================================== ");
	ACENN_DEBUG("   First-Fit 内存分配器测试套件");
	ACENN_DEBUG("========================================\n");

	// 运行所有测试
	test_basic_alloc_free();
	test_fragmentation();
	test_coalescing();
	test_reverse_free();
	test_mixed_sizes();
	test_reallocation();
	test_boundary_sizes();
	test_data_integrity();
	test_stress();

	ACENN_DEBUG("========================================");
	ACENN_DEBUG("   所有测试完成!");
	ACENN_DEBUG("========================================");

	// 完成NPU的状态转换
    finish_npu();
}

