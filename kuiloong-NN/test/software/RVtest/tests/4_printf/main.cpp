// component
#include "stdint.h"
#include "string.h"
#include "stdlib/time.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

void main()
{
	// malloc初始化
	malloc_initial();
	ACENN_DEBUG("-------- test benchmark start! --------");

	// 软件printf测试
	test_printf_();

	ACENN_DEBUG("-------- test benchmark over! --------");

	// 完成NPU的状态转换
    finish_npu();
}

