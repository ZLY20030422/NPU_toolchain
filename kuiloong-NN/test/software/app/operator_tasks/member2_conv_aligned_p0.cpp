#include "operator_test_common.hpp"

void main()
{
    malloc_initial();
    bool pass = true;
    pass = operator_test::run_conv_case(16, 16, 0, 1) && pass;
    pass = operator_test::run_conv_case(16, 16, 0, 2) && pass;
    operator_test::stop_simulator(pass);
}
