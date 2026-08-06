
#include "util.h"
#include <string.h>
#include <assert.h>
#include "xcvnn.hpp"
#include "printf.hpp"
#include "common/csr.hpp"
#include "stdlib/time.hpp"

//--------------------------------------------------------------------------
// Main

int main( int argc, char* argv[] )
{
  // setStats(1);
  int begin_time = time();
  int begin_insn = insn();
  
  int O, F, r;
  O = 0x0;
  F = 0xFFFFFFFF;
  __kuiloong_ace_vandcsr    (O, 0x101);
  __kuiloong_ace_vorcsr     (F, 0x101);
  __kuiloong_ace_vandcsr    (O, 0x101);
  __kuiloong_ace_vsetcsr    (O, 0x101);
  __kuiloong_ace_vsetcsr    (F, 0x101);
  r = __kuiloong_ace_vgetcsr(0x101);
  __kuiloong_ace_vsetcsr    (O, 0x101);
  r = __kuiloong_ace_vgetcsr(0x101);

  __kuiloong_ace_vandcsr    (O, 0x102);
  __kuiloong_ace_vorcsr     (F, 0x102);
  __kuiloong_ace_vandcsr    (O, 0x102);
  __kuiloong_ace_vsetcsr    (O, 0x102);
  __kuiloong_ace_vsetcsr    (F, 0x102);
  r = __kuiloong_ace_vgetcsr(0x102);
  __kuiloong_ace_vsetcsr    (O, 0x102);
  r = __kuiloong_ace_vgetcsr(0x102);

  __kuiloong_ace_vandcsr    (O, 0x103);
  __kuiloong_ace_vorcsr     (F, 0x103);
  __kuiloong_ace_vandcsr    (O, 0x103);
  __kuiloong_ace_vsetcsr    (O, 0x103);
  __kuiloong_ace_vsetcsr    (F, 0x103);
  r = __kuiloong_ace_vgetcsr(0x103);
  __kuiloong_ace_vsetcsr    (O, 0x103);
  r = __kuiloong_ace_vgetcsr(0x103);

  __kuiloong_ace_vandcsr    (O, 0x104);
  __kuiloong_ace_vorcsr     (F, 0x104);
  __kuiloong_ace_vandcsr    (O, 0x104);
  __kuiloong_ace_vsetcsr    (O, 0x104);
  __kuiloong_ace_vsetcsr    (F, 0x104);
  r = __kuiloong_ace_vgetcsr(0x104);
  __kuiloong_ace_vsetcsr    (O, 0x104);
  r = __kuiloong_ace_vgetcsr(0x104);

  __kuiloong_ace_vandcsr    (O, 0x105);
  __kuiloong_ace_vorcsr     (F, 0x105);
  __kuiloong_ace_vandcsr    (O, 0x105);
  __kuiloong_ace_vsetcsr    (O, 0x105);
  __kuiloong_ace_vsetcsr    (F, 0x105);
  r = __kuiloong_ace_vgetcsr(0x105);
  __kuiloong_ace_vsetcsr    (O, 0x105);
  r = __kuiloong_ace_vgetcsr(0x105);

  __kuiloong_ace_vandcsr    (O, 0x106);
  __kuiloong_ace_vorcsr     (F, 0x106);
  __kuiloong_ace_vandcsr    (O, 0x106);
  __kuiloong_ace_vsetcsr    (O, 0x106);
  __kuiloong_ace_vsetcsr    (F, 0x106);
  r = __kuiloong_ace_vgetcsr(0x106);
  __kuiloong_ace_vsetcsr    (O, 0x106);
  r = __kuiloong_ace_vgetcsr(0x106);

  int end_time = time();
  int end_insn = insn();
  // setStats(0);

  printf_("begin_time: %d\nbegin_insn: %d\nend_time: %d\nend_insn: %d\n", begin_time, begin_insn, end_time, end_insn);
  printf_("time: %d\ninsn: %d\n", end_time - begin_time, end_insn - begin_insn);

  set_npu_done();
  // Check the results
  return 0;
}
