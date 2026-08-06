#ifndef __CSR_HPP__
#define __CSR_HPP__

#include "stdlib/ctrl_reg.hpp"

static inline void set_npu_done(){
    ACENN_DEBUG("Set NPU done!\n");
    CTRL_REG_WRITE(CTRL_REG_STATUS, 0x2);
}

static inline void set_npu_error(){
    ACENN_DEBUG("Set NPU error!\n");
    CTRL_REG_WRITE(CTRL_REG_STATUS, 0x4);
}

static inline void finish_npu(){
	set_npu_done();
	while(1){
		set_npu_error();
	};
}

#endif