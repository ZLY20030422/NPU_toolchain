#ifndef NPU_WRAPPER_HPP
#define NPU_WRAPPER_HPP

#include "common/common.hpp"

#include "matrix/gemm.hpp"
#include "matrix/fc.hpp"
#include "matrix/matmul.hpp"
#include "matrix/conv2d.hpp"
#include "matrix/maxpool.hpp"
#include "vector/concat.hpp"
#include "vector/relu.hpp"
#include "vector/vecadd.hpp"
#include "vector/vecmul.hpp"
#include "vector/vecreducesum.hpp"
#include "vector/softmax.hpp"
#include "vector/vecclip.hpp"


extern "C" {
    // 为LLVM IR提供的C接口
    int8_t* Kui_Gemm(int8_t* MA, int8_t* MB, int16_t* MC, int16_t* Div, int M, int K, int N, int clip) {
        int8_t *ptr_a = (int8_t*)MA;
        int8_t *ptr_b = (int8_t*)MB;
        int16_t *ptr_c = (int16_t*)MC;
        int16_t cutbit = (int16_t)(*Div);
        int K_ceil;

        ACENN_DEBUG("Get in Gemm");
        ACENN_DEBUG("Compute size-- M:%d, K:%d, N:%d", M, K, N);
        ACENN_DEBUG("Output size-- M:%d, N:%d", M, N);
        // 调用模板函数 - 这里使用int8_t作为示例
        if(K==396) {
            K_ceil = 400;
        }else{
            K_ceil = K;
        }
		int8_t *result = nullptr;
        if((N % 8) != 0){
            result = Fc_i8_tiny(ptr_a, ptr_b, ptr_c, M, K_ceil, N, cutbit);
        }else{
            result = Fc_i8(ptr_a, ptr_b, ptr_c, M, K_ceil, N, cutbit);
        }
        return result;
    }

    int8_t* Kui_Conv(int8_t* input, int batch, int in_C, int in_H, int in_W, 
                      int8_t* kernel, int out_C, int kernel_C, int kernel_H, int kernel_W,
                      int16_t* bias, int bias_n, int bias_C, int bias_H, int bias_W,
                      int16_t* scale, int scale_n) {
        ACENN_DEBUG("Get in Conv");
        ACENN_DEBUG("Input: batch=%d, C=%d, H=%d, W=%d", batch, in_C, in_H, in_W);
        ACENN_DEBUG("Kernel: out_C=%d, kernel_size=%d", out_C, kernel_H);
        ACENN_DEBUG("Conv Info: in_C=%d, in_H=%d, in_W=%d, out_C=%d, kernel_H=%d, kernel_W=%d",
                     in_C, in_H, in_W, out_C, kernel_H, kernel_W);
        
        int16_t cutbit = (int16_t)(*scale);
        int stride = 2;  // 默认步长
        int padding = 0; // 默认padding
        
        // 根据kernel大小设置stride和padding
        if(kernel_H == 1 && kernel_W == 1) {
            padding = 0;
        } else if(kernel_H == 3 && kernel_W == 3) {
            padding = 1;
        } else if(kernel_H == 5 && kernel_W == 5) {
            padding = 2;
        }
        int8_t *result = Conv(input, in_C, in_H, in_W, kernel, out_C, stride, padding, cutbit);
        return result;
    }


    int8_t* Kui_MaxPool(int8_t* input, int batch, int C, int H, int W) {
        ACENN_DEBUG("Get in MaxPool");
        ACENN_DEBUG("Input: batch=%d, C=%d, H=%d, W=%d", batch, C, H, W);
        
        // MaxPooling_2x2 参数: (input, C, M, K) 其中M=H, K=W
        int8_t *result = MaxPooling_2x2(input, C, H, W);
        return result;
    }

    int8_t* Kui_AveragePool(int8_t* input, int batch, int C, int H, int W) {
        ACENN_DEBUG("Get in MaxPool");
        ACENN_DEBUG("Input: batch=%d, C=%d, H=%d, W=%d", batch, C, H, W);
        
        // MaxPooling_2x2 参数: (input, C, M, K) 其中M=H, K=W
        int8_t *result = MaxPooling_2x2(input, C, H, W);
        return result;
    }

    int8_t* Kui_Reshape(int8_t* input, int batch, int C, int H, int W, 
                        int16_t* new_shape, int shape_n) {
        ACENN_DEBUG("Get in Reshape");
        ACENN_DEBUG("Input: batch=%d, C=%d, H=%d, W=%d", batch, C, H, W);
        ACENN_DEBUG("New shape elements: %d", shape_n);
        
        // Reshape操作不改变数据内容，只是改变数据的逻辑组织形式
        // 在一维连续内存中，直接返回输入指针即可
        // 数据的重新解释由后续操作根据新的shape参数处理
        return input;
    }

    int8_t* Kui_FC(int8_t* MA, int M1, int K1, int8_t* MB, int K2, int N2, int16_t* Div, int DivN) {
		int16_t cutbit = (int16_t)(*Div);

        // 调用模板函数 - 这里使用int8_t作为示例
        ACENN_DEBUG("Get in FC");
        ACENN_DEBUG("malloc size-- M:%d, K:%d, N:%d", M1, K1, N2);
		int8_t *result = nullptr;
		if(N2 < 8){
			result = Gemm_i8_tiny(MA, MB, M1, K1, N2, cutbit);
		}else{
			result = Gemm_i8(MA, MB, M1, K1, N2, cutbit);
		}

        return result;
    }

    int8_t* Kui_Mul(int8_t* MA, int M1, int K1, int N1, int8_t* MB, int M2, int K2, int N2) {

        // 调用模板函数 - 这里使用int8_t作为示例
        ACENN_DEBUG("Get in Kui_VecMul");
        ACENN_DEBUG("malloc size-- M:%d, K:%d, N:%d", M1, K1, N1);
        int8_t *result = VecMul_mmoe(MA, MB, M1, K1, N1);

        return result;
    }

    int8_t* Kui_ReduceSum(int8_t* i_matrix, int M, int K, int N, int axes, int axesn) {
        ACENN_DEBUG("Get in Kui_ReduceSum");
        ACENN_DEBUG("malloc size-- M:%d, N:%d", M, N);
        int8_t *result = VecReduceSumM(i_matrix, K, M, N);

        return result;
    }

    int8_t* Kui_Relu(int8_t* i_matrix, int M, int N, int K, int T) {
        ACENN_DEBUG("Get in Kui_Relu");
        ACENN_DEBUG("malloc size-- M:%d, N:%d, K:%d, T:%d", M, N, K, T);
        int8_t *result = Relu(i_matrix, M, N*K*T);

        return result;
    }

    int8_t* Kui_Softmax(int8_t* input, int M, int N) {

        int8_t *output = Softmax8(input, M, N);
        return output;
    }

    int8_t* Kui_Concat(int8_t* input, int m, int n) {

        return input;
    }

    int8_t* Kui_Concat2(int8_t* input1, int n1, int c1, int h1, int w1, int8_t* input2, int n2, int c2, int h2, int w2){

        int8_t *result = concat2(input1, input2);
        return result;
    }

    int8_t* Concat3(int8_t* input1, int8_t* input2, int8_t* input3) {

        int8_t *result = concat3_mmoe(input1, input2, input3);
        return result;
    }

    int8_t* Kui_Add(int8_t* input, int m, int n, int8_t* bias,int n2) {

        int8_t *result = VecAdd(input, bias, m, n);
        return result;
    }

	int8_t* Kui_Clip(int8_t* MA, int M, int N, int8_t* clip_min, int clip_min_n, int8_t* clip_max, int clip_max_n) {
		// kui_clip_1_out0 = Kui_Clip(kui_add_1_out0, 8, 64, Add__61_clip_clip_min_1, 1, Add__61_clip_clip_max_1, 1)

		int clip_len = M * N;
        int8_t *result = VecClip_1d(MA, clip_min, clip_max, clip_len);

        return result;
    }
}

#endif
