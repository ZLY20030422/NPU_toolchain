// See LICENSE for license details.

//**************************************************************************
// Median filter bencmark
//--------------------------------------------------------------------------
//
// This benchmark performs a 1D three element median filter. The
// input data (and reference data) should be generated using the
// median_gendata.pl perl script and dumped to a file named
// dataset1.h.

#include "util.h"
#include "printf.hpp"
#include "common/csr.hpp"
#include "stdlib/time.hpp"

//--------------------------------------------------------------------------
// Input/Reference Data

#include "dataset1.h"

static void median(int n, int input[], int results[])
{
  int A, B, C, i;

  results[0] = 0;
  results[n - 1] = 0;

  for (i = 1; i < (n - 1); i++) {
    A = input[i - 1];
    B = input[i];
    C = input[i + 1];

    if (A < B) {
      if (B < C)
        results[i] = B;
      else if (C < A)
        results[i] = A;
      else
        results[i] = C;
    } else {
      if (A < C)
        results[i] = A;
      else if (C < B)
        results[i] = B;
      else
        results[i] = C;
    }
  }
}
//--------------------------------------------------------------------------
// Main

int main( int argc, char* argv[] )
{
	int results_data[DATA_SIZE];
	printf_("test begin\n");

	// Do the filter
	// setStats(1);
	int begin_time = time();
	int begin_insn = insn();
	median( DATA_SIZE, input_data, results_data );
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
