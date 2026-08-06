// See LICENSE for license details.

//**************************************************************************
// Double-precision sparse matrix-vector multiplication benchmark
//--------------------------------------------------------------------------

#include "util.h"

//--------------------------------------------------------------------------
// Input/Reference Data

#include "dataset1.h"
#include "printf.hpp"
#include "common/csr.hpp"
#include "stdlib/time.hpp"

void spmv(int r, const double* val, const int* idx, const double* x,
          const int* ptr, double* y)
{
  for (int i = 0; i < r; i++)
  {
    int k;
    double yi0 = 0, yi1 = 0, yi2 = 0, yi3 = 0;
    for (k = ptr[i]; k < ptr[i+1]-3; k+=4)
    {
      yi0 += val[k+0]*x[idx[k+0]];
      yi1 += val[k+1]*x[idx[k+1]];
      yi2 += val[k+2]*x[idx[k+2]];
      yi3 += val[k+3]*x[idx[k+3]];
    }
    for ( ; k < ptr[i+1]; k++)
    {
      yi0 += val[k]*x[idx[k]];
    }
    y[i] = (yi0+yi1)+(yi2+yi3);
  }
}

//--------------------------------------------------------------------------
// Main

int main( int argc, char* argv[] )
{
  double y[R];
  printf_("test begin\n");
  

#if PREALLOCATE
  spmv(R, val, idx, x, ptr, y);
#endif

  // setStats(1);
  int begin_time = time();
  int begin_insn = insn();
  spmv(R, val, idx, x, ptr, y);
  int end_time = time();
  int end_insn = insn();
  // setStats(0);

  printf_("begin_time: %d\nbegin_insn: %d\nend_time: %d\nend_insn: %d\n", begin_time, begin_insn, end_time, end_insn);
  printf_("time: %d\ninsn: %d\n", end_time - begin_time, end_insn - begin_insn);

  int result = verifyDouble(R, y, verify_data);
  printf_("verify result: %d\n", result);

	if (result == 0)
		set_npu_done();
	else
		set_npu_error();
  // Check the results
  return result;
}
