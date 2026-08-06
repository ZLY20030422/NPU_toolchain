// component
#include "stdint.h"
#include "string.h"
#include "stdlib/time.hpp"
#include "stdlib/printf.hpp"
#include "stdlib/malloc.hpp"
#include "common/xcvnn.hpp"
#include "common/csr.hpp"

/*
这是一个RV程序模版，请在此基础上做程序开发，构建测试案例命令：
bash my_testcase.sh mikui_dma malloc
		|				|		|
		脚本		硬件平台	测试案例
*/

void main()
{
	// malloc初始化
	malloc_initial();

	ACENN_DEBUG("Hello VEU!");

	// 完成NPU的状态转换
    finish_npu();
}

