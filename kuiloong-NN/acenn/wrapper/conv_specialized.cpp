#ifndef __NPU_CONV_SPECIALIZED_CPP__
#define __NPU_CONV_SPECIALIZED_CPP__

#include <cstdint>
int8_t *Conv1d(int8_t *input, int8_t *kernel, int16_t *bias,
               int32_t out_C, int32_t in_C, int32_t in_L,
               int32_t kernel_L, int32_t stride, int32_t padding,
               int16_t cutbit);
int8_t *Conv1d_gemm_tiled(int8_t *input, int8_t *kernel, int16_t *bias,
                          int32_t out_C, int32_t in_C, int32_t in_L,
                          int32_t kernel_L, int32_t stride, int32_t padding,
                          int16_t cutbit);
int8_t *Conv1d_vmac(int8_t *input, int8_t *kernel, int16_t *bias,
                    int32_t out_C, int32_t in_C, int32_t in_L,
                    int32_t kernel_L, int32_t stride, int32_t padding,
                    int16_t cutbit);
int8_t *DepthwiseConv1d_vmac(int8_t *input, int8_t *kernel,
                             int32_t channels, int32_t in_L,
                             int32_t kernel_L, int32_t stride,
                             int32_t padding, int16_t cutbit);
int8_t *DepthwiseConv1d(int8_t *input, int8_t *kernel,
                        int32_t channels, int32_t in_L,
                        int32_t kernel_L, int32_t stride,
                        int32_t padding, int16_t cutbit);
int8_t *PointwiseConv1d_vmac(int8_t *input, int8_t *kernel, int16_t *bias,
                             int32_t out_C, int32_t in_C, int32_t in_L,
                             int16_t cutbit);
int8_t *PointwiseConv1d_gemm(int8_t *input, int8_t *kernel, int16_t *bias,
                             int32_t out_C, int32_t in_C, int32_t in_L,
                             int16_t cutbit);
int8_t *PointwiseConv1d_gemm_packedB(int8_t *input, int8_t *kernel, int16_t *bias,
                                     int32_t out_C, int32_t in_C, int32_t in_L,
                                     int16_t cutbit);
int8_t *Pwconv(int8_t *input_blockA, int8_t *kernel_block, int out_C, int in_C,
               int in_H, int in_W, int16_t *bias, int Stride, int cutbit);
int8_t *Conv2d(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
               int32_t out_C, int32_t in_C, int32_t in_H, int32_t in_W,
               int32_t kernel_H, int32_t Stride, int32_t padding, int32_t Cutbit);
int8_t *Conv2dPackedB(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
                      int32_t out_C, int32_t in_C, int32_t in_H, int32_t in_W,
                      int32_t kernel_H, int32_t Stride, int32_t padding, int32_t Cutbit);
int8_t *Conv2d_im2col(int8_t *input_block, int8_t *kernel_block, int16_t *bias,
                      int32_t out_C, int32_t kernel_C,
                      int32_t in_H, int32_t in_W,
                      int32_t kernel_H, int32_t kernel_W,
                      int32_t stride, int32_t pad_H, int32_t pad_W,
                      int32_t cutbit);
int8_t *Dwconv(int8_t *input_blockA, int in_C, int in_H, int in_W,
               int8_t *kernel_block, int16_t *bias,
               int Stride, int padding, int Cutbit,
               bool free_input, bool free_kernel);
int8_t *DwconvPackedKernel(int8_t *input_blockA, int in_C, int in_H, int in_W,
                           int8_t *kernel_block, int16_t *bias,
                           int Stride, int padding, int Cutbit,
                           bool free_input);


extern "C" {

int8_t* Kui_Conv_PW1D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                      int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                      int16_t* bias, int32_t bias_len,
                      int32_t stride, int32_t pad_H, int32_t pad_W,
                      int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_H; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)bias_len; (void)stride; (void)pad_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    int8_t* result = nullptr;
    if (in_C >= 16 && out_C >= 16) {
        result = PointwiseConv1d_gemm(input, kernel, bias, out_C, in_C, in_W, cutbit);
        if (result != nullptr) {
            return result;
        }
    }
    return Conv1d(input, kernel, bias, out_C, in_C, in_W, 1, 1, 0, cutbit);
}

int8_t* Kui_Conv_PW1D_PackedB(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                              int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                              int16_t* bias, int32_t bias_len,
                              int32_t stride, int32_t pad_H, int32_t pad_W,
                              int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_H; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)bias_len; (void)stride; (void)pad_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    if (in_C <= 0 || out_C <= 0) {
        return nullptr;
    }
    return PointwiseConv1d_gemm_packedB(input, kernel, bias, out_C, in_C, in_W, cutbit);
}

int8_t* Kui_Conv_PW2D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                      int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                      int16_t* bias, int32_t bias_len,
                      int32_t stride, int32_t pad_H, int32_t pad_W,
                      int16_t* scale, int32_t scale_n) {
    (void)batch; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)bias_len; (void)pad_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    return Pwconv(input, kernel, out_C, in_C, in_H, in_W, bias, stride, cutbit);
}

int8_t* Kui_Conv_PW2D_PackedB(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                              int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                              int16_t* bias, int32_t bias_len,
                              int32_t stride, int32_t pad_H, int32_t pad_W,
                              int16_t* scale, int32_t scale_n) {
    (void)batch; (void)bias_len; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    if (stride != 1 || pad_H != 0 || pad_W != 0 || kernel_H != 1 || kernel_W != 1 ||
        kernel_C != in_C || in_C <= 0 || out_C <= 0 || in_H <= 0 || in_W <= 0) {
        return nullptr;
    }
    return PointwiseConv1d_gemm_packedB(input, kernel, bias, out_C, in_C, in_H * in_W, cutbit);
}

int8_t* Kui_Conv_1D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                    int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                    int16_t* bias, int32_t bias_len,
                    int32_t stride, int32_t pad_H, int32_t pad_W,
                    int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_H; (void)bias_len; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    int32_t in_L = in_H * in_W;
    int8_t *result = Conv1d_gemm_tiled(input, kernel, bias, out_C, kernel_C,
                                       in_L, kernel_W, stride, pad_H, cutbit);
    if (result != nullptr) {
        return result;
    }
    return Conv1d(input, kernel, bias, out_C, kernel_C, in_L, kernel_W, stride, pad_H, cutbit);
}

int8_t* Kui_Conv_2D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                    int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                    int16_t* bias, int32_t bias_len,
                    int32_t stride, int32_t pad_H, int32_t pad_W,
                    int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_W; (void)bias_len; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    return Conv2d(input, kernel, bias, out_C, kernel_C, in_H, in_W, kernel_H, stride, pad_H, cutbit);
}

int8_t* Kui_Conv_2D_PackedB(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                            int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                            int16_t* bias, int32_t bias_len,
                            int32_t stride, int32_t pad_H, int32_t pad_W,
                            int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_W; (void)bias_len; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    return Conv2dPackedB(input, kernel, bias, out_C, kernel_C, in_H, in_W, kernel_H, stride, pad_H, cutbit);
}

int8_t* Kui_Conv_DW2D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                      int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                      int16_t* bias, int32_t bias_len,
                      int32_t stride, int32_t pad_H, int32_t pad_W,
                      int16_t* scale, int32_t scale_n) {
    (void)batch; (void)out_C; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)bias_len; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    return Dwconv(input, in_C, in_H, in_W, kernel, bias, stride, pad_H, cutbit, true, false);
}

int8_t* Kui_Conv_DW2D_PackedW(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                              int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                              int16_t* bias, int32_t bias_len,
                              int32_t stride, int32_t pad_H, int32_t pad_W,
                              int16_t* scale, int32_t scale_n) {
    (void)batch; (void)out_C; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)bias_len; (void)pad_W; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    return DwconvPackedKernel(input, in_C, in_H, in_W, kernel, bias, stride, pad_H, cutbit, true);
}

int8_t* Kui_Conv_IM2COL(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                        int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                        int16_t* bias, int32_t bias_len,
                        int32_t stride, int32_t pad_H, int32_t pad_W,
                        int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)bias_len; (void)scale_n;
    int16_t cutbit = (int16_t)(*scale);
    return Conv2d_im2col(input, kernel, bias, out_C, kernel_C, in_H, in_W, kernel_H, kernel_W,
                         stride, pad_H, pad_W, cutbit);
}

int8_t* Kui_Conv_NoBias_PW1D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                             int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                             int32_t stride, int32_t pad_H, int32_t pad_W,
                             int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_H; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)stride; (void)pad_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    int8_t* result = nullptr;
    if (in_C >= 16 && out_C >= 16) {
        result = PointwiseConv1d_gemm(input, kernel, nullptr, out_C, in_C, in_W, cutbit);
        if (result != nullptr) {
            return result;
        }
    }
    return Conv1d(input, kernel, nullptr, out_C, in_C, in_W, 1, 1, 0, cutbit);
}

int8_t* Kui_Conv_NoBias_PW1D_PackedB(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                                     int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                                     int32_t stride, int32_t pad_H, int32_t pad_W,
                                     int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_H; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)stride; (void)pad_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    if (in_C <= 0 || out_C <= 0) {
        return nullptr;
    }
    return PointwiseConv1d_gemm_packedB(input, kernel, nullptr, out_C, in_C, in_W, cutbit);
}

int8_t* Kui_Conv_NoBias_PW2D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                             int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                             int32_t stride, int32_t pad_H, int32_t pad_W,
                             int16_t* scale, int32_t scale_n) {
    (void)batch; (void)kernel_C; (void)kernel_H; (void)kernel_W; (void)pad_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    return Pwconv(input, kernel, out_C, in_C, in_H, in_W, nullptr, stride, cutbit);
}

int8_t* Kui_Conv_NoBias_PW2D_PackedB(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                                     int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                                     int32_t stride, int32_t pad_H, int32_t pad_W,
                                     int16_t* scale, int32_t scale_n) {
    (void)batch; (void)scale_n;
    int16_t cutbit = scale[0];
    if (stride != 1 || pad_H != 0 || pad_W != 0 || kernel_H != 1 || kernel_W != 1 ||
        kernel_C != in_C || in_C <= 0 || out_C <= 0 || in_H <= 0 || in_W <= 0) {
        return nullptr;
    }
    return PointwiseConv1d_gemm_packedB(input, kernel, nullptr, out_C, in_C, in_H * in_W, cutbit);
}

int8_t* Kui_Conv_NoBias_1D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                           int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                           int32_t stride, int32_t pad_H, int32_t pad_W,
                           int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    int32_t in_L = in_H * in_W;
    return Conv1d(input, kernel, nullptr, out_C, kernel_C, in_L, kernel_W, stride, pad_H, cutbit);
}

int8_t* Kui_Conv_NoBias_DW1D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                             int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                             int32_t stride, int32_t pad_H, int32_t pad_W,
                             int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_C; (void)kernel_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    int32_t in_L = in_H * in_W;
    return DepthwiseConv1d(input, kernel, out_C, in_L, kernel_W, stride, pad_H, cutbit);
}

int8_t* Kui_Conv_NoBias_2D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                           int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                           int32_t stride, int32_t pad_H, int32_t pad_W,
                           int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    return Conv2d(input, kernel, nullptr, out_C, kernel_C, in_H, in_W, kernel_W, stride, pad_H, cutbit);
}

int8_t* Kui_Conv_NoBias_2D_PackedB(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                                   int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                                   int32_t stride, int32_t pad_H, int32_t pad_W,
                                   int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)kernel_H; (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    return Conv2dPackedB(input, kernel, nullptr, out_C, kernel_C, in_H, in_W, kernel_W, stride, pad_H, cutbit);
}


int8_t* Kui_Conv_NoBias_DW2D(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                             int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                             int32_t stride, int32_t pad_H, int32_t pad_W,
                             int16_t* scale, int32_t scale_n) {
    (void)batch; (void)out_C; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    return Dwconv(input, in_C, in_H, in_W, kernel, nullptr, stride, pad_H, cutbit, true, false);
}

int8_t* Kui_Conv_NoBias_DW2D_PackedW(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                                    int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                                    int32_t stride, int32_t pad_H, int32_t pad_W,
                                    int16_t* scale, int32_t scale_n) {
    (void)batch; (void)out_C; (void)kernel_C; (void)kernel_H; (void)kernel_W;
    (void)pad_W; (void)scale_n;
    int16_t cutbit = scale[0];
    return DwconvPackedKernel(input, in_C, in_H, in_W, kernel, nullptr, stride, pad_H, cutbit, true);
}

int8_t* Kui_Conv_NoBias_IM2COL(int8_t* input, int32_t batch, int32_t in_C, int32_t in_H, int32_t in_W,
                               int8_t* kernel, int32_t out_C, int32_t kernel_C, int32_t kernel_H, int32_t kernel_W,
                               int32_t stride, int32_t pad_H, int32_t pad_W,
                               int16_t* scale, int32_t scale_n) {
    (void)batch; (void)in_C; (void)scale_n;
    int16_t cutbit = scale[0];
    return Conv2d_im2col(input, kernel, nullptr, out_C, kernel_C, in_H, in_W, kernel_H, kernel_W,
                         stride, pad_H, pad_W, cutbit);
}

} // extern "C"

#endif // __NPU_CONV_SPECIALIZED_CPP__
