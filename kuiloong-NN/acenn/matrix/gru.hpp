//////////////////////////////////////////////////////////////////////////////////
// Author:          yintao liu - berialest@shu.edu.cn                           //
//                                                                              //
// Additional contributions by:                                                 //
//                                                                              //
// File Name:       standard_conv2d_scalar.hpp                                  //
// Project Name:    ACENN                                                       //
// Language:        cpp                                                         //
//                                                                              //
// Description:     Standard convolution                                        //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#ifndef __MATRIX_GRU_HPP__
#define __MATRIX_GRU_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"


int8_t* Gru(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N_i, int16_t cutbit) {
    const int us=8;
    // 配置寄存器
	uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
	uint32_t a_addr,b_addr,d_addr;
	uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
	int32_t id=0,bias_address=0;
	int32_t stride_mode=0,transpose_mode=1;
	int32_t shift_mode=0, last_ins_flag=1;
	int32_t register_mode=0, conv_kernel=0, work_mode=0;
	int32_t flow_mode=0, flow_loop_times=K/us;
	int8_t *output_blockD_true = (int8_t*)malloc(M*N_i * sizeof(int8_t));

	int N;
	if(N_i < 8){
		N = 8;
		int8_t *input_blockB_cache = (int8_t*)malloc(K*N * sizeof(int8_t));
	
		for(int k=0; k<K; k++){
			for(int n=0; n<N; n++){
				if(n < N_i){
					input_blockB_cache[k*N + n] = input_blockB[k*N_i + n];
				}else{
					input_blockB_cache[k*N + n] = 0;
				}
			}
		}
		b_addr=(int32_t)(uintptr_t)(input_blockB_cache);
	}else{
		N = N_i;
		b_addr=(int32_t)(uintptr_t)(input_blockB);
	}

	// malloc output
	int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
	// 软件循环
	a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
	a_ch=1;
	b_ch=1;
	a_addr=(int32_t)(uintptr_t)(input_blockA);
	d_addr=(int32_t)(uintptr_t)(output_blockD);

	ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
	ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
	ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
	ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
	ins6 = a_addr&0xFFFFF;
	ins5 = b_addr&0xFFFFF;
	ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((flow_loop_times&0x3F)<<24);
	ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
	kuiloong_ace_sau_wait_idle();
	__kuiloong_ace_msetins1(ins1, ins2);
	__kuiloong_ace_msetins2(ins3, ins4);
	__kuiloong_ace_msetins3(ins5, ins6);
	__kuiloong_ace_msetins4(ins7, ins8);


	kuiloong_ace_sau_wait_idle();
	// 结果拷贝恢复
	if(N_i < 8){
		for(int m=0; m<M; m++){
			for(int n=0; n<N_i; n++){
				output_blockD_true[m*N_i + n] = output_blockD[m*N + n];
			}
		}
		free(output_blockD);
	}
	// 中间free
	if(((uint32_t)input_blockA & 0xffff) > 0x8000){
		free(input_blockA);
	}

	// 返回
    return output_blockD_true;
}

#endif
