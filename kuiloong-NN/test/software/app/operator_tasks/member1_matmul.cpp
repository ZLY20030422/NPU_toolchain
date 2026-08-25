#include "operator_test_common.hpp"

void main()
{
    malloc_initial();
    bool pass = true;
    pass = operator_test::run_matmul_case(16, 16, 16) && pass;
    pass = operator_test::run_matmul_case(32, 64, 32) && pass;
    pass = operator_test::run_matmul_case(64, 256, 256) && pass;
    operator_test::stop_simulator(pass);
}
