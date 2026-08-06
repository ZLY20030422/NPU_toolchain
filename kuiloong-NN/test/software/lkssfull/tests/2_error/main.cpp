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
	ACENN_DEBUG("-------- test benchmark start! --------");

	// 软件error反馈测试
	set_npu_error();

	ACENN_DEBUG("-------- test benchmark over! --------");
}

