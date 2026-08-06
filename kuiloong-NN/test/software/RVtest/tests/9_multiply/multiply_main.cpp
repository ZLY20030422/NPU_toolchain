// See LICENSE for license details.

// *************************************************************************
// multiply filter bencmark
// -------------------------------------------------------------------------
//
// This benchmark tests the software multiply implemenation. The
// input data (and reference data) should be generated using the
// multiply_gendata.pl perl script and dumped to a file named
// dataset1.h

#include "util.h"

//--------------------------------------------------------------------------
// Input/Reference Data

#include "dataset1.h"
#include "printf.hpp"
#include "common/csr.hpp"
#include "stdlib/time.hpp"


int multiply( int x, int y )
{

 int i;
 int result = 0;

 for (i = 0; i < 32; i++) {
   if ((x & 0x1) == 1)
     result = result + y;
       
   x = x >> 1;
   y = y << 1;
 } 
 
 return result;

}

//--------------------------------------------------------------------------
// Main

int main( int argc, char* argv[] )
{
  int i;
  int results_data[DATA_SIZE];

#if PREALLOCATE
  for (i = 0; i < DATA_SIZE; i++)
  {
    results_data[i] = multiply( input_data1[i], input_data2[i] );
  }
#endif

  // setStats(1);
  int begin_time = time();
  int begin_insn = insn();
  for (i = 0; i < DATA_SIZE; i++)
  {
    results_data[i] = multiply( input_data1[i], input_data2[i] );
  }
  int end_time = time();
  int end_insn = insn();
  // setStats(0);

  printf_("begin_time: %d\nbegin_insn: %d\nend_time: %d\nend_insn: %d\n", begin_time, begin_insn, end_time, end_insn);
  printf_("time: %d\ninsn: %d\n", end_time - begin_time, end_insn - begin_insn);

  int result = verify( DATA_SIZE, results_data, verify_data );
  printf_("verify result: %d\n", result);

	if (result == 0)
		set_npu_done();
	else
		set_npu_error();
  // Check the results
  return result;
}
