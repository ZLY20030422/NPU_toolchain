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

#ifndef __MATRIX_FC_HPP__
#define __MATRIX_FC_HPP__

#include "stdint.h"
#include "common/common.hpp"
#include "common/xcvnn.hpp"

////////////////////////////////////////////////////////////////////////////////
// Function : standard_gemm
// Description:
//      This function performs a standard General Matrix Multiplication (GEMM)
//      operation on two matrices (matrixA and matrixB) and returns the result
//      in a new matrix (output). The GEMM operation is a fundamental operation
//      in many machine learning and neural network applications, where it is
//      used to compute the product of two matrices, often as part of a layer in
//      a neural network.
//
// Parameters:
//      acenn_matrix<T> *matrixA: Pointer to the first input matrix.
//      acenn_matrix<T> *matrixB: Pointer to the second input matrix.
//      acenn_matrix<T> *output: Pointer to the output matrix where the result
//                               will be stored.
//
// Return:
//      acenn_matrix<T> *:     Pointer to the output matrix containing the result of the GEMM operation.
//                           If the operation fails, it returns nullptr.
////////////////////////////////////////////////////////////////////////////////

int8_t* Fc(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N, int16_t cutbit) {
    const int us=16;
	M = (M + us - 1) / us * us;
	K = (K + us - 1) / us * us;
    int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
    // 配置寄存器
    uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
    uint32_t a_addr,b_addr,d_addr;
    uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
    a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
    int32_t id=0,bias_address=0;
    int32_t stride_mode=0,transpose_mode=1;
    int32_t shift_mode=0;
    int32_t register_mode=0, conv_kernel=0, work_mode=0;

	// 软件循环
    for (int i = 0; i < M/us; i++) {
        for (int j = 0; j < N/us; j++) {

            int32_t flow_loop_times=K/us;
            ACENN_DEBUG("flow_times : %d", flow_loop_times);
            int32_t new_flow_loop_times;
            int32_t flow_mode=0;
            if (flow_loop_times >= 64) {

                // flow_times分段 256byte / 32次
                int chunk = K/us/32;
                int rest = flow_loop_times - 32*chunk;
                if (rest == 0) {
                    for (int k = 0; k < chunk; k++) {
                        new_flow_loop_times = 32;
                        if (k == chunk - 1)
                            flow_mode = 0;
                        else{
                            flow_mode = 2;
                            a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
                            b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
                            d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                            ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2);
                            ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
                            ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
                            ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
                            ins6 = a_addr&0xFFFFF;
                            ins5 = b_addr&0xFFFFF;
                            ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
                            ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
                            kuiloong_ace_sau_wait_idle();
                            __kuiloong_ace_msetins1(ins1, ins2);
                            __kuiloong_ace_msetins2(ins3, ins4);
                            __kuiloong_ace_msetins3(ins5, ins6);
                            __kuiloong_ace_msetins4(ins7, ins8);
                        }
                    }
                } else {
                    for (int k = 0; k < chunk; k++) {
                        new_flow_loop_times = 32;
                        flow_mode = 2;
                        a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
                        b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
                        d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                        ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2);
                        ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
                        ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
                        ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
                        ins6 = a_addr&0xFFFFF;
                        ins5 = b_addr&0xFFFFF;
                        ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
                        ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
                        kuiloong_ace_sau_wait_idle();
						__kuiloong_ace_msetins1(ins1, ins2);
                        __kuiloong_ace_msetins2(ins3, ins4);
                        __kuiloong_ace_msetins3(ins5, ins6);
                        __kuiloong_ace_msetins4(ins7, ins8);
                    }
                    new_flow_loop_times = rest;
                    flow_mode = 0;
                    a_addr=(int32_t)(uintptr_t)(input_blockA + 256*(chunk-1) + rest*us + us*K*i);
                    b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*(chunk-1) + N*rest*us + us*j);
                    d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                    ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2);
                    ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
                    ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
                    ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
                    ins6 = a_addr&0xFFFFF;
                    ins5 = b_addr&0xFFFFF;
                    ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
                    ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
                    kuiloong_ace_sau_wait_idle();
					__kuiloong_ace_msetins1(ins1, ins2);
                    __kuiloong_ace_msetins2(ins3, ins4);
                    __kuiloong_ace_msetins3(ins5, ins6);
                    __kuiloong_ace_msetins4(ins7, ins8);
                }
            } else {
                a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
                b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
                d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2);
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
            }
        }
    }

	// 中间free
	if(((uint32_t)input_blockA & 0xffff) > 0x8000){
		free(input_blockA);
	}

	// 返回
    return output_blockD;
}



int8_t* Fc_i8_tiny(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N_i, int16_t cutbit) {
    const int us=16;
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

	int N = ((N_i + us - 1) / us) * us;
	int8_t *input_blockB_cache = nullptr;
	if(N != N_i){
		input_blockB_cache = (int8_t*)malloc(K*N * sizeof(int8_t));
	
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
		b_addr=(int32_t)(uintptr_t)(input_blockB);
	}

	// malloc output
	int M_pad = ((M + us - 1) / us) * us;
	int8_t *output_blockD = (int8_t*)malloc(M_pad*N * sizeof(int8_t));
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
	for(int m=0; m<M; m++){
		for(int n=0; n<N_i; n++){
			output_blockD_true[m*N_i + n] = output_blockD[m*N + n];
		}
	}
	free(output_blockD);
	free(input_blockB_cache);
	// 中间free
	if(((uint32_t)input_blockA & 0xffff) > 0x8000){
		free(input_blockA);
	}

	// 返回
    return output_blockD_true;
}


int8_t* Fc_i8_tiny_packedB(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N_i, int16_t cutbit) {
    const int us=16;
    if (M > 0 && M < us) {
        const int N = ((N_i + us - 1) / us) * us;
        int8_t *output = (int8_t*)malloc((uintptr_t)M * N_i * sizeof(int8_t));
        if (output != NULL) {
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N_i; ++n) {
                    int32_t acc = 0;
                    for (int k = 0; k < K; ++k) {
                        acc += (int32_t)input_blockA[m * K + k] *
                               (int32_t)input_blockB[k * N + n];
                    }
                    int32_t shifted = cutbit > 0 ? (acc >> cutbit) : acc;
                    shifted = shifted > 127 ? 127 : shifted;
                    shifted = shifted < -128 ? -128 : shifted;
                    output[m * N_i + n] = (int8_t)shifted;
                }
            }
        }
        if (((uint32_t)input_blockA & 0xffff) > 0x8000) {
            free(input_blockA);
        }
        return output;
    }
    uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
    uint32_t a_addr,b_addr,d_addr;
    uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
    int32_t id=0,bias_address=0;
    int32_t stride_mode=0,transpose_mode=1;
    int32_t shift_mode=0, last_ins_flag=1;
    int32_t register_mode=0, conv_kernel=0, work_mode=0;
    int32_t flow_mode=0, flow_loop_times=K/us;
    int8_t *output_blockD_true = (int8_t*)malloc(M*N_i * sizeof(int8_t));

    int N = ((N_i + us - 1) / us) * us;
    b_addr=(int32_t)(uintptr_t)(input_blockB);

    int M_pad = ((M + us - 1) / us) * us;
    int8_t *output_blockD = (int8_t*)malloc(M_pad*N * sizeof(int8_t));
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
    for(int m=0; m<M; m++){
        for(int n=0; n<N_i; n++){
            output_blockD_true[m*N_i + n] = output_blockD[m*N + n];
        }
    }
    free(output_blockD);
    if(((uint32_t)input_blockA & 0xffff) > 0x8000){
        free(input_blockA);
    }

    return output_blockD_true;
}



int8_t* Fc_i8(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N, int16_t cutbit) {
    const int us=16;
    if (M > 0 && (M < us || (M % us) != 0 || (K % us) != 0 || (N % us) != 0)) {
        int8_t *output = (int8_t*)malloc((uintptr_t)M * N * sizeof(int8_t));
        if (output != NULL) {
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    int32_t acc = 0;
                    for (int k = 0; k < K; ++k) {
                        acc += (int32_t)input_blockA[m * K + k] *
                               (int32_t)input_blockB[k * N + n];
                    }
                    int32_t shifted = cutbit > 0 ? (acc >> cutbit) : acc;
                    shifted = shifted > 127 ? 127 : shifted;
                    shifted = shifted < -128 ? -128 : shifted;
                    output[m * N + n] = (int8_t)shifted;
                }
            }
        }
        if (((uint32_t)input_blockA & 0xffff) > 0x8000) {
            free(input_blockA);
        }
        return output;
    }
	M = (M + us - 1) / us * us;
	K = (K + us - 1) / us * us;
    int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
	ACENN_DEBUG("✓ malloc success: addr=0x%08x, size=%d bytes", (uint32_t)(uintptr_t)output_blockD, M*N);

    // 配置寄存器
	uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
	uint32_t a_addr,b_addr,d_addr;
	uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
	a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
	int32_t id=0,bias_address=0;
	int32_t stride_mode=0,transpose_mode=1;
	int32_t shift_mode=0, last_ins_flag=1;
	int32_t register_mode=0, conv_kernel=0, work_mode=0;

	// 软件循环
    for (int i = 0; i < M/us; i++) {
		for (int j = 0; j < N/us; j++) {
			int32_t flow_loop_times=K/us;
			int32_t new_flow_loop_times;
			int32_t flow_mode=0;
			if (flow_loop_times >= 64) {
				// flow_times分段 256byte / 32次
				int chunk = K/us/32;
				int rest = flow_loop_times - 32*chunk;
				if (rest == 0) {
					for (int k = 0; k < chunk; k++) {
						new_flow_loop_times = 32;
						if (k == chunk - 1)
						flow_mode = 0;
						else
						flow_mode = 2;
						a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
						b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
						d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
						ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
						ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
						ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
						ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
						ins6 = a_addr&0xFFFFF;
						ins5 = b_addr&0xFFFFF;
						ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
						ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
						kuiloong_ace_sau_wait_idle();
						__kuiloong_ace_msetins1(ins1, ins2);
						__kuiloong_ace_msetins2(ins3, ins4);
						__kuiloong_ace_msetins3(ins5, ins6);
						__kuiloong_ace_msetins4(ins7, ins8);
					}
				} else {
					for (int k = 0; k < chunk; k++) {
						new_flow_loop_times = 32;
						flow_mode = 2;
						a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
						b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
						d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
						ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
						ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
						ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
						ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
						ins6 = a_addr&0xFFFFF;
						ins5 = b_addr&0xFFFFF;
						ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
						ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
						kuiloong_ace_sau_wait_idle();
						__kuiloong_ace_msetins1(ins1, ins2);
						__kuiloong_ace_msetins2(ins3, ins4);
						__kuiloong_ace_msetins3(ins5, ins6);
						__kuiloong_ace_msetins4(ins7, ins8);
					}
					new_flow_loop_times = rest;
					flow_mode = 0;
					a_addr=(int32_t)(uintptr_t)(input_blockA + 256*(chunk-1) + rest*us + us*K*i);
					b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*(chunk-1) + N*rest*us + us*j);
					d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
					ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
					ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
					ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
					ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
					ins6 = a_addr&0xFFFFF;
					ins5 = b_addr&0xFFFFF;
					ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
					ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
					kuiloong_ace_sau_wait_idle();
					__kuiloong_ace_msetins1(ins1, ins2);
					__kuiloong_ace_msetins2(ins3, ins4);
					__kuiloong_ace_msetins3(ins5, ins6);
					__kuiloong_ace_msetins4(ins7, ins8);
					}
			} else if (flow_loop_times == 1) {
				a_ch=1;
				b_ch=1;
				a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
				b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
				d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
				ACENN_DEBUG("d_addr=0x%x", d_addr);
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
			} else {
				a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
				b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
				d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
				ACENN_DEBUG("a_addr=0x%x, b_addr=0x%x, d_addr=0x%x", a_addr, b_addr, d_addr);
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
			}
		}
  	}

	// 中间free
	kuiloong_ace_sau_wait_idle();

	if(((uint32_t)input_blockA & 0xffff) > 0x8000){
		free(input_blockA);
	}

	// 返回
    return output_blockD;
}

int8_t* Fc_i16_degug(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N, int16_t cutbit) {
    const int us=16;
    int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
	if (output_blockD == NULL) {
		ACENN_DEBUG_LITE("❌ MALLOC FAILED! Requested: %d bytes (M=%d, N=%d)", M*N, M, N);
		// 尝试获取堆状态信息进行调试
		return NULL;
	}
	ACENN_DEBUG("✓ malloc success: addr=0x%08x, size=%d bytes", (uint32_t)(uintptr_t)output_blockD, M*N);

    // 配置寄存器
	uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
	uint32_t a_addr,b_addr,d_addr;
	uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
	a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
	int32_t id=0,bias_address=0;
	int32_t stride_mode=0,transpose_mode=1;
	int32_t shift_mode=0, last_ins_flag=1;
	int32_t register_mode=0, conv_kernel=0, work_mode=0;

	// 软件循环
    for (int i = 0; i < M/us; i++) {
		for (int j = 0; j < N/us; j++) {
			int32_t flow_loop_times=K/us;
			int32_t new_flow_loop_times;
			int32_t flow_mode=0;
			if (flow_loop_times >= 64) {
				// flow_times分段 256byte / 32次
				int chunk = K/us/32;
				int rest = flow_loop_times - 32*chunk;
				if (rest == 0) {
					for (int k = 0; k < chunk; k++) {
						new_flow_loop_times = 32;
						if (k == chunk - 1)
						flow_mode = 0;
						else
						flow_mode = 2;
						a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
						b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
						d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
						ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
						ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
						ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
						ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
						ins6 = a_addr&0xFFFFF;
						ins5 = b_addr&0xFFFFF;
						ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
						ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
						kuiloong_ace_sau_wait_idle();
						__kuiloong_ace_msetins1(ins1, ins2);
						__kuiloong_ace_msetins2(ins3, ins4);
						__kuiloong_ace_msetins3(ins5, ins6);
						__kuiloong_ace_msetins4(ins7, ins8);
					}
				} else {
					for (int k = 0; k < chunk; k++) {
						new_flow_loop_times = 32;
						flow_mode = 2;
						a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
						b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
						d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
						ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
						ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
						ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
						ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
						ins6 = a_addr&0xFFFFF;
						ins5 = b_addr&0xFFFFF;
						ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
						ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
						kuiloong_ace_sau_wait_idle();
						__kuiloong_ace_msetins1(ins1, ins2);
						__kuiloong_ace_msetins2(ins3, ins4);
						__kuiloong_ace_msetins3(ins5, ins6);
						__kuiloong_ace_msetins4(ins7, ins8);
					}
					new_flow_loop_times = rest;
					flow_mode = 0;
					a_addr=(int32_t)(uintptr_t)(input_blockA + 256*(chunk-1) + rest*us + us*K*i);
					b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*(chunk-1) + N*rest*us + us*j);
					d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
					ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
					ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
					ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
					ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
					ins6 = a_addr&0xFFFFF;
					ins5 = b_addr&0xFFFFF;
					ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
					ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
					kuiloong_ace_sau_wait_idle();
					__kuiloong_ace_msetins1(ins1, ins2);
					__kuiloong_ace_msetins2(ins3, ins4);
					__kuiloong_ace_msetins3(ins5, ins6);
					__kuiloong_ace_msetins4(ins7, ins8);
					}
			} else if (flow_loop_times == 1) {
				a_ch=1;
				b_ch=1;
				a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
				b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
				d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
				ACENN_DEBUG("d_addr=0x%x", d_addr);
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
			} else {
				a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
				b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
				d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
				ACENN_DEBUG("d_addr=0x%x", d_addr);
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
			}
		}
  	}

	// 中间free
	if(((uint32_t)input_blockA & 0xffff) > 0x8000){
		free(input_blockA);
	}

	// 返回
    return output_blockD;
}

int8_t* Fc_i16(int8_t *input_blockA, int8_t *input_blockB, int M, int K, int N, int16_t cutbit) {
    const int us=16;
    int8_t *output_blockD = (int8_t*)malloc(M*N * sizeof(int8_t));
    if (output_blockD == NULL) {
        ACENN_DEBUG_LITE("❌ MALLOC FAILED! Requested: %d bytes (M=%d, N=%d)", M*N, M, N);
        // 尝试获取堆状态信息进行调试
        return NULL;
    }
    ACENN_DEBUG("✓ malloc success: addr=0x%08x, size=%d bytes", (uint32_t)(uintptr_t)output_blockD, M*N);

    // 配置寄存器
    uint32_t ins1,ins2,ins3,ins4,ins5,ins6,ins7,ins8;
    uint32_t a_addr,b_addr,d_addr;
    uint32_t a_ch,b_ch,d_ch,a_x,b_x,d_x;
    a_ch=0,a_x=K/us,b_ch=us,b_x=N/us,d_ch=1,d_x=N/us;
    int32_t id=0,bias_address=0;
    int32_t stride_mode=0,transpose_mode=1;
    int32_t shift_mode=0, last_ins_flag=0;
    int32_t register_mode=0, conv_kernel=0, work_mode=0;

    int m_loops = M/us;
    int n_loops = N/us;

    // 软件循环
    for (int i = 0; i < m_loops; i++) {
        for (int j = 0; j < n_loops; j++) {
            
            // 判断是否为所有循环的最后一次
            bool is_last_block = (i == (m_loops - 1)) && (j == (n_loops - 1));

            int32_t flow_loop_times=K/us;
            int32_t new_flow_loop_times;
            int32_t flow_mode=0;
            if (flow_loop_times >= 64) {
                // flow_times分段 256byte / 32次
                int chunk = K/us/32;
                int rest = flow_loop_times - 32*chunk;
                if (rest == 0) {
                    for (int k = 0; k < chunk; k++) {
                        new_flow_loop_times = 32;
                        if (k == chunk - 1)
                        flow_mode = 0;
                        else
                        flow_mode = 2;
                        
                        // 计算last_ins_flag: 只有最后一个chunk才是真正的最后
                        if (is_last_block && (k == chunk - 1)) {
                            last_ins_flag = 1;
                        } else {
                            last_ins_flag = 0;
                        }

                        a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
                        b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
                        d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                        ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
                        ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
                        ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
                        ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
                        ins6 = a_addr&0xFFFFF;
                        ins5 = b_addr&0xFFFFF;
                        ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
                        ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
                        kuiloong_ace_sau_wait_idle();
                        __kuiloong_ace_msetins1(ins1, ins2);
                        __kuiloong_ace_msetins2(ins3, ins4);
                        __kuiloong_ace_msetins3(ins5, ins6);
                        __kuiloong_ace_msetins4(ins7, ins8);
                    }
                } else {
                    for (int k = 0; k < chunk; k++) {
                        new_flow_loop_times = 32;
                        flow_mode = 2;
                        a_addr=(int32_t)(uintptr_t)(input_blockA + 256*k + us*K*i);
                        b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*k + us*j);
                        d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));

                        // 如果有rest，所有chunk都不是最后
                        last_ins_flag = 0;

                        ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
                        ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
                        ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
                        ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
                        ins6 = a_addr&0xFFFFF;
                        ins5 = b_addr&0xFFFFF;
                        ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
                        ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
                        kuiloong_ace_sau_wait_idle();
                        __kuiloong_ace_msetins1(ins1, ins2);
                        __kuiloong_ace_msetins2(ins3, ins4);
                        __kuiloong_ace_msetins3(ins5, ins6);
                        __kuiloong_ace_msetins4(ins7, ins8);
                    }
                    new_flow_loop_times = rest;
                    flow_mode = 0;
                    a_addr=(int32_t)(uintptr_t)(input_blockA + 256*(chunk-1) + rest*us + us*K*i);
                    b_addr=(int32_t)(uintptr_t)(input_blockB + N*256*(chunk-1) + N*rest*us + us*j);
                    d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                    
                     // rest块是当前block的最后，如果当前block也是全局最后，则置1
                    if (is_last_block) {
                        last_ins_flag = 1;
                    } else {
                        last_ins_flag = 0;
                    }

                    ins2 = (transpose_mode&0x03)|((cutbit&0x1f) << 2)|((last_ins_flag&0x1) << 7);
                    ins1 = (register_mode&0x3)|((conv_kernel&0x3)<<2)|((stride_mode&0x1)<<4)|((shift_mode&0x1)<< 5);
                    ins4 = (b_ch&0xFF)|((a_ch&0xFF)<<8)|((d_ch&0xFF)<<16);
                    ins3 = (b_x&0x7F)|((a_x&0x7F)<<8)|((d_x&0x7F)<<16);
                    ins6 = a_addr&0xFFFFF;
                    ins5 = b_addr&0xFFFFF;
                    ins8 = (0&0xFFFFF)|((work_mode&0x3)<<20)|((flow_mode&0x3)<<22)|((new_flow_loop_times&0x3F)<<24);
                    ins7 = (1&0x1)|((id&0xFF)<<1)|((d_addr&0xFFFFF)<<9);
                    kuiloong_ace_sau_wait_idle();
                    __kuiloong_ace_msetins1(ins1, ins2);
                    __kuiloong_ace_msetins2(ins3, ins4);
                    __kuiloong_ace_msetins3(ins5, ins6);
                    __kuiloong_ace_msetins4(ins7, ins8);
                    }
            } else if (flow_loop_times == 1) {
                a_ch=1;
                b_ch=1;
                a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
                b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
                d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                ACENN_DEBUG("d_addr=0x%x", d_addr);
                
                if (is_last_block) {
                    last_ins_flag = 1;
                } else {
                    last_ins_flag = 0;
                }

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
            } else {
                a_addr=(int32_t)(uintptr_t)(input_blockA + us*K*i);
                b_addr=(int32_t)(uintptr_t)(input_blockB + us*j);
                d_addr=(int32_t)(uintptr_t)(output_blockD + us*(N*i + j));
                ACENN_DEBUG("d_addr=0x%x", d_addr);

                if (is_last_block) {
                    last_ins_flag = 1;
                } else {
                    last_ins_flag = 0;
                }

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
            }
        }
    }

    // 中间free
    if(((uint32_t)input_blockA & 0xffff) > 0x8000){
        free(input_blockA);
    }

    // 返回
    return output_blockD;
}

#endif
