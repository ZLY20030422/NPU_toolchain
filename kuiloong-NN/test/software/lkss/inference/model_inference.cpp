#include "model_inference.h"

int8_t* model_inference(int8_t* input_data, int slice_n){

	if (slice_n == 1){
		int8_t *input_0 = input_data;
		int8_t *input_1 = (int8_t *)malloc(512 * sizeof(int8_t));

		input_1 = main_slice1(input_0);
		return input_1;
	}
	else if (slice_n == 2)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_2 = (int8_t *)malloc(512 * sizeof(int8_t));

		output_matrix_2 = main_slice2(input_1);
		return output_matrix_2;
	}
	else if (slice_n == 3)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_3 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_3 = main_slice3(input_1);
		return output_matrix_3;
	}
	else if (slice_n == 4)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_4 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_4 = main_slice4(input_1);
		return output_matrix_4;
	}
	else if (slice_n == 5)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_5 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_5 = main_slice5(input_1);
		return output_matrix_5;
	}
	else if (slice_n == 6)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_6 = (int8_t *)malloc(256 * sizeof(int8_t));

		output_matrix_6 = main_slice6(input_1);
		return output_matrix_6;
	}
	else if (slice_n == 7)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_7  = (int8_t *)malloc(128 * sizeof(int8_t));

		output_matrix_7 = main_slice7(input_1, input_1+64);
		return output_matrix_7;
	}
	else if (slice_n == 8)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_8  = (int8_t *)malloc(128 * sizeof(int8_t));

		output_matrix_8 = main_slice8(input_1, input_1+64);
		return output_matrix_8;
	}
	else if (slice_n == 9)
	{
		int8_t *input_1 = input_data;
		int8_t *output_matrix_9  = (int8_t *)malloc(128 * sizeof(int8_t));

		output_matrix_9 = main_slice9(input_1, input_1+64);
		return output_matrix_9;
	}
}