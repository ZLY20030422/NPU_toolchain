%module Spirit_Emulator
%{
#include "Spirit.hpp"
%}
%include <std_string.i> // 必须加在 %include "Spirit.hpp" 前面
%include "Spirit.hpp"