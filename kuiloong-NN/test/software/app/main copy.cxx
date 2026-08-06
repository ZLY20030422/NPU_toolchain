// component
#include "stdint.h"
#include "string.h"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"

// ----- testcase
#include "benchmark/cpu_benchmark.hpp"
#include "benchmark/ctrl_reg_benchmark.hpp"
// #include "veu_benchmark.hpp"
// #include "benchmark/sau_benchmark_func8b.hpp"
// #include "sau_benchmark_8x8.hpp"
// #include "sau_benchmark_8x8_16b.hpp"
// #include "benchmark/veu_benchmark_8x8test.cpp"


#define Printf printf_


long insn()
{
	int insns;
	asm volatile ("rdinstret %0" : "=r"(insns));
	return insns;
}

long time()
{
	int cycles;
	asm volatile ("rdcycle %0" : "=r"(cycles));
	return cycles;
}

// extern bool sau_test();
// extern bool veu_test();
// extern bool vector_reduce_single_test();
// extern bool vector_add_single_test();
// extern bool vector_mul_single_test();
// extern bool vector_max_single_test();
// extern bool vector_min_single_test();
// extern bool vector_single_test();
// extern bool sau_single_test();
// extern bool vector_add_vmask_test();

void test_operator(){
	ACENN_DEBUG("-------- test operator! --------");
	int8_t  *matrix1 = (int8_t  *)malloc(256 * sizeof(int8_t));
	int8_t  *matrix2 = (int8_t  *)malloc(256 * sizeof(int8_t));
	int8_t  *matrix3 = (int8_t  *)malloc(256 * sizeof(int8_t));


	// int8_t  *matrix1 = (int8_t  *)malloc(16384 * sizeof(int8_t));
	// int8_t  *matrix2 = (int8_t  *)malloc(16384 * sizeof(int8_t));
	// int8_t  *matrix3 = (int8_t  *)malloc(16384 * sizeof(int8_t));
	// int8_t  *matrix4 = (int8_t  *)malloc(16384 * sizeof(int8_t));
	// int16_t *matrix1 = (int16_t *)malloc(1024 * sizeof(int16_t));
	// int16_t *matrix3 = (int16_t *)malloc(1024 * sizeof(int16_t));
	// int16_t *matrix4 = (int16_t  *)malloc(1024 * sizeof(int16_t));

	// veu_benchmark();
	// matmul_multi8(matrix1, matrix2, matrix3,16,16,16);
	// bool pass = matmul_multi8_test();
	// matmul_multi8_single_test();
	// matmul_multi8_single_test();
	// fc_multi8_single_test_128_128_128();
	// vector_softmax_single_test();
	// minimum_matmul_multi_8x8_16b(matrix1, matrix2, matrix3);
	// matmul_multi16_single_test();
	// matmul_multi16_single_test();
	// fc_multi8_single_test();
	// ACENN_DEBUG("ENTERN FC MULTI TEST");
	// fc_multi8_single_test_128_128_128();
	// vector_gather_single_test();
	// vector_softmax_single_test();
	// matmul_multi8_test();
	// bool pass = matmul_multi8_single_test();
	// bool pass = matmul_multi8_test();
	// minimum_matmul_multi_8x8(matrix1, matrix2, matrix3);
	// minimum_matmul_multi_8x8(matrix1, matrix2, matrix3);

	free(matrix1);
	free(matrix2);
	free(matrix3);
	ACENN_DEBUG("-------- test operator over! --------");
}

extern bool sau_test();
extern bool veu_test();
void main()
{
	long BeginCycles, EndCycles;
	BeginCycles = time();
	malloc_initial();
	ACENN_DEBUG("-------- test benchmark start! --------");
	set_npu_error();

	// printf测试
	// test_printf_();

	// malloc测试
	// test_malloc();

	// built-in测试
	// test_builtin_norun();

	// 算子测试
	// test_operator();
	// sau_test();
	// vector_add_vmask_test();

	// #if   defined(UINT8_VEU_VADD_TEST_ID)       || defined(UINT16_VEU_VADD_TEST_ID)        || defined(INT8_VEU_VADD_TEST_ID)       || defined(INT16_VEU_VADD_TEST_ID)         || defined(UINT8_VEU_VSUB_TEST_ID)       || defined(UINT16_VEU_VSUB_TEST_ID)        || defined(INT8_VEU_VSUB_TEST_ID)       || defined(INT16_VEU_VSUB_TEST_ID)         || defined(UINT8_VEU_VMIN_TEST_ID)       || defined(UINT16_VEU_VMIN_TEST_ID)        || defined(INT8_VEU_VMIN_TEST_ID)       || defined(INT16_VEU_VMIN_TEST_ID)         || defined(UINT8_VEU_VMAX_TEST_ID)       || defined(UINT16_VEU_VMAX_TEST_ID)        || defined(INT8_VEU_VMAX_TEST_ID)       || defined(INT16_VEU_VMAX_TEST_ID)         || defined(UINT8_VEU_VREDMIN_TEST_ID)    || defined(UINT16_VEU_VREDMIN_TEST_ID)     || defined(INT8_VEU_VREDMIN_TEST_ID)    || defined(INT16_VEU_VREDMIN_TEST_ID)      || defined(UINT8_VEU_VREDMAX_TEST_ID)    || defined(UINT16_VEU_VREDMAX_TEST_ID)     || defined(INT8_VEU_VREDMAX_TEST_ID)    || defined(INT16_VEU_VREDMAX_TEST_ID)      || defined(UINT8_VEU_VAND_TEST_ID)       || defined(UINT16_VEU_VAND_TEST_ID)        || defined(INT8_VEU_VAND_TEST_ID)       || defined(INT16_VEU_VAND_TEST_ID)         || defined(UINT8_VEU_VOR_TEST_ID)        || defined(UINT16_VEU_VOR_TEST_ID)         || defined(INT8_VEU_VOR_TEST_ID)        || defined(INT16_VEU_VOR_TEST_ID)          || defined(UINT8_VEU_VXOR_TEST_ID)       || defined(UINT16_VEU_VXOR_TEST_ID)        || defined(INT8_VEU_VXOR_TEST_ID)       || defined(INT16_VEU_VXOR_TEST_ID)         || defined(UINT8_VEU_VSLIDEUP_TEST_ID)   || defined(UINT16_VEU_VSLIDEUP_TEST_ID)    || defined(INT8_VEU_VSLIDEUP_TEST_ID)   || defined(INT16_VEU_VSLIDEUP_TEST_ID)     || defined(UINT8_VEU_VSLIDEDOWN_TEST_ID) || defined(UINT16_VEU_VSLIDEDOWN_TEST_ID)  || defined(INT8_VEU_VSLIDEDOWN_TEST_ID) || defined(INT16_VEU_VSLIDEDOWN_TEST_ID)   || defined(UINT8_VEU_VMV_TEST_ID)        || defined(UINT16_VEU_VMV_TEST_ID)         || defined(INT8_VEU_VMV_TEST_ID)        || defined(INT16_VEU_VMV_TEST_ID)          || defined(UINT8_VEU_VSSRL_TEST_ID)      || defined(UINT16_VEU_VSSRL_TEST_ID)       || defined(INT8_VEU_VSSRL_TEST_ID)      || defined(INT16_VEU_VSSRL_TEST_ID)        || defined(UINT8_VEU_VSSRA_TEST_ID)      || defined(UINT16_VEU_VSSRA_TEST_ID)       || defined(INT8_VEU_VSSRA_TEST_ID)      || defined(INT16_VEU_VSSRA_TEST_ID)        || defined(UINT8_VEU_VNCLIP_TEST_ID)     || defined(UINT16_VEU_VNCLIP_TEST_ID)      || defined(INT8_VEU_VNCLIP_TEST_ID)     || defined(INT16_VEU_VNCLIP_TEST_ID)       || defined(UINT8_VEU_VREDSUM_TEST_ID)    || defined(UINT16_VEU_VREDSUM_TEST_ID)     || defined(INT8_VEU_VREDSUM_TEST_ID)    || defined(INT16_VEU_VREDSUM_TEST_ID)      || defined(UINT8_VEU_VMUL_TEST_ID)       || defined(UINT16_VEU_VMUL_TEST_ID)        || defined(INT8_VEU_VMUL_TEST_ID)       || defined(INT16_VEU_VMUL_TEST_ID)
	// vector_single_test();
	// #endif
	// #if defined(INT8_SAU_MATMUL_TEST_ID) || defined(INT16_SAU_MATMUL_TEST_ID) || defined(INT8_SAU_NORMCONV_TEST_ID) || defined(INT16_SAU_NORMCONV_TEST_ID) || defined(INT8_SAU_FC_TEST_ID) || defined(INT16_SAU_FC_TEST_ID) || defined(INT8_SAU_DCONV_TEST_ID) || defined(INT16_SAU_DCONV_TEST_ID) || defined(INT8_SAU_PCONV_TEST_ID) || defined(INT16_SAU_PCONV_TEST_ID)
	// sau_single_test();
	// #endif

	// benchmark测试
	// ctrl_reg_benchmark();

	ACENN_DEBUG("-------- test benchmark over! --------");
	EndCycles = time();
	printf_("my running cycles: %ld", EndCycles - BeginCycles);

	asm("ebreak");
	// 完成NPU的状态转换
	set_npu_done();
	while(1){
		set_npu_error();
	};
}

