// See LICENSE for license details.

//**************************************************************************
// Memcpy benchmark
//--------------------------------------------------------------------------
//
// This benchmark tests the memcpy implementation in syscalls.c.
// The input data (and reference data) should be generated using
// the memcpy_gendata.pl perl script and dumped to a file named
// dataset1.h.

#include <string.h>
#include "util.h"

void *memcpy_rv(void *dst, const void *src, size_t n);

//--------------------------------------------------------------------------
// Input/Reference Data

#include "dataset1.h"
#include "printf.hpp"
#include "common/csr.hpp"
#include "stdlib/time.hpp"

//--------------------------------------------------------------------------
// Main

int main( int argc, char* argv[] )
{
  int results_data[DATA_SIZE];

#if PREALLOCATE
  // If needed we preallocate everything in the caches
  memcpy_rv(results_data, input_data, sizeof(int) * DATA_SIZE);
#endif
  printf_("test_begin\n");
  // Do the riscv-linux memcpy
  // setStats(1);
  int begin_time = time();
  int begin_insn = insn();
  memcpy_rv(results_data, input_data, sizeof(int) * DATA_SIZE); //, DATA_SIZE * sizeof(int));
  int end_time = time();
  int end_insn = insn();
  // setStats(0);

  printf_("begin_time: %d\nbegin_insn: %d\nend_time: %d\nend_insn: %d\n", begin_time, begin_insn, end_time, end_insn);
  printf_("time: %d\ninsn: %d\n", end_time - begin_time, end_insn - begin_insn);

  int result = verify( DATA_SIZE, results_data, input_data );
  printf_("verify result: %d\n", result);

	if (result == 0)
		set_npu_done();
	else
		set_npu_error();
  // Check the results
  return result;
}
