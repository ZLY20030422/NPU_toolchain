#include "operator_test_common.hpp"

void main()
{
    malloc_initial();
    bool pass = true;
    pass = operator_test::run_conv_case(16, 16, 1, 1) && pass;
    pass = operator_test::run_conv_case(16, 16, 1, 2) && pass;
    operator_test::stop_simulator(pass);
}
