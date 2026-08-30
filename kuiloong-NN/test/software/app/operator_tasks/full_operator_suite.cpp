#include "operator_test_common.hpp"

void main()
{
    malloc_initial();
    bool pass = true;

    printf_("OPERATOR_TASK_SUITE_BEGIN cases=11\n");

    // MatMul: A[M,K] x B[K,N] -> D[M,N].
    pass = operator_test::run_matmul_case(16, 16, 16) && pass;
    pass = operator_test::run_matmul_case(32, 64, 32) && pass;
    pass = operator_test::run_matmul_case(64, 256, 256) && pass;

    // Aligned input: C=16, H=16, W=16.
    pass = operator_test::run_conv_case(16, 16, 0, 1) && pass;
    pass = operator_test::run_conv_case(16, 16, 0, 2) && pass;
    pass = operator_test::run_conv_case(16, 16, 1, 1) && pass;
    pass = operator_test::run_conv_case(16, 16, 1, 2) && pass;

    // Unaligned input: C=16, H=16, W=10; physical row pitch is 16 bytes.
    pass = operator_test::run_conv_case(16, 10, 0, 1) && pass;
    pass = operator_test::run_conv_case(16, 10, 0, 2) && pass;
    pass = operator_test::run_conv_case(16, 10, 1, 1) && pass;
    pass = operator_test::run_conv_case(16, 10, 1, 2) && pass;

    operator_test::stop_simulator(pass);
}
