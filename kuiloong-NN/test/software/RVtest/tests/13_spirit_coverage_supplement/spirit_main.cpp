#include "util.h"
#include <string.h>
#include <assert.h>
#include "xcvnn.hpp"
#include "printf.hpp"
#include "common/csr.hpp"
#include "stdlib/time.hpp"

// 1. TEST_CASE宏：每一行末尾仅保留\，无多余字符；引号/括号成对
#define TEST_CASE(testnum, testreg, correctval, asm_code) \
void test_##testnum() { \
    __asm__ volatile ( \
        "li  x10, %1\n" \
        asm_code \
        "li  x29, %0\n" \
        "bne " #testreg ", x29, fail\n" \
        : \
        : "i"(correctval), "i"(testnum) \
        : "x10", "x11", "x12", "x29", #testreg \
    ); \
}

// 2. TEST_RR_OP宏：同样严格检查换行符和引号
#define TEST_RR_OP(testnum, inst, result, val1, val2) \
TEST_CASE(testnum, x3, result, \
    "li  x11, " #val1 "\n" \
    "li  x12, " #val2 "\n" \
    #inst " x3, x11, x12\n" \
)

// 3. 测试用例：
TEST_RR_OP( 1, div,  3,  20,   6 );   // 20 / 6 = 3
TEST_RR_OP( 2, div, -3, -20,   6 );  // -20 / 6 = -3
TEST_RR_OP( 3, div, -3,  20,  -6 );  // 20 / (-6) = -3
TEST_RR_OP( 4, div,  3, -20,  -6 );  // -20 / (-6) = 3
TEST_RR_OP( 5, div, 0x80000000, 0x80000000,  1 );  // 0x80000000 / 1 = 0x80000000
TEST_RR_OP( 6, div, 0x80000000, 0x80000000, -1 ); // 0x80000000 / (-1) = 0x80000000
TEST_RR_OP( 7, div, -1, 0x80000000, 0 );      // 0x80000000 / 0 = -1
TEST_RR_OP( 8, div, -1,      1, 0 );       // 1 / 0 = -1
TEST_RR_OP( 9, div, -1,      0, 0 );       // 0 / 0 = -1

TEST_RR_OP(11, divu,                   3,  20,   6 );
TEST_RR_OP(12, divu,           715827879, -20,   6 );
TEST_RR_OP(13, divu,                   0,  20,  -6 );
TEST_RR_OP(14, divu,                   0, -20,  -6 );
TEST_RR_OP(15, divu, -1<<31, -1<<31,  1 );
TEST_RR_OP(16, divu,     0,  -1<<31, -1 );
TEST_RR_OP(17, divu, -1, -1<<31, 0 );
TEST_RR_OP(18, divu, -1,      1, 0 );
TEST_RR_OP(19, divu, -1,      0, 0 );

TEST_RR_OP(21, rem,  2,  20,   6 );   // 20 % 6 = 2
TEST_RR_OP(22, rem, -2, -20,   6 );  // -20 % 6 = -2
TEST_RR_OP(23, rem,  2,  20,  -6 );  // 20 % (-6) = 2
TEST_RR_OP(24, rem, -2, -20,  -6 );  // -20 % (-6) = -2
TEST_RR_OP(25, rem,  0, 0x80000000,  1 );  // 0x80000000 %1=0
TEST_RR_OP(26, rem,  0, 0x80000000, -1 ); // 0x80000000 %(-1)=0
TEST_RR_OP(27, rem, 0x80000000, 0x80000000, 0 ); // 0x80000000%0=0x80000000
TEST_RR_OP(28, rem, 1, 1, 0 );       // 1%0=1
TEST_RR_OP(29, rem, 0, 0, 0 );       // 0%0=0

TEST_RR_OP(31, remu,   2,  20,   6 );
TEST_RR_OP(32, remu,   2, -20,   6 );
TEST_RR_OP(33, remu,  20,  20,  -6 );
TEST_RR_OP(34, remu, -20, -20,  -6 );
TEST_RR_OP(35, remu,      0, -1<<31,  1 );
TEST_RR_OP(36, remu, -1<<31, -1<<31, -1 );
TEST_RR_OP(37, remu, -1<<31, -1<<31, 0 );
TEST_RR_OP(38, remu,      1,      1, 0 );
TEST_RR_OP(39, remu,      0,      0, 0 );

TEST_RR_OP(41,  mul, 0x00001200, 0x00007e00, 0xb6db6db7 );
TEST_RR_OP(42,  mul, 0x00001240, 0x00007fc0, 0xb6db6db7 );
TEST_RR_OP(43,  mul, 0x00000000, 0x00000000, 0x00000000 );
TEST_RR_OP(44,  mul, 0x00000001, 0x00000001, 0x00000001 );
TEST_RR_OP(45,  mul, 0x00000015, 0x00000003, 0x00000007 );
TEST_RR_OP(46,  mul, 0x00000000, 0x00000000, 0xffff8000 );
TEST_RR_OP(47,  mul, 0x00000000, 0x80000000, 0x00000000 );
TEST_RR_OP(48,  mul, 0x00000000, 0x80000000, 0xffff8000 );
TEST_RR_OP(49,  mul, 0x0000ff7f, 0xaaaaaaab, 0x0002fe7d );
TEST_RR_OP(50,  mul, 0x0000ff7f, 0x0002fe7d, 0xaaaaaaab );
TEST_RR_OP(51,  mul, 0x00000000, 0xff000000, 0xff000000 );
TEST_RR_OP(52,  mul, 0x00000001, 0xffffffff, 0xffffffff );
TEST_RR_OP(53,  mul, 0xffffffff, 0xffffffff, 0x00000001 );
TEST_RR_OP(54,  mul, 0xffffffff, 0x00000001, 0xffffffff );

TEST_RR_OP(61,  mulh, 0x00000000, 0x00000000, 0x00000000 );
TEST_RR_OP(62,  mulh, 0x00000000, 0x00000001, 0x00000001 );
TEST_RR_OP(63,  mulh, 0x00000000, 0x00000003, 0x00000007 );
TEST_RR_OP(64,  mulh, 0x00000000, 0x00000000, 0xffff8000 );
TEST_RR_OP(65,  mulh, 0x00000000, 0x80000000, 0x00000000 );
TEST_RR_OP(66,  mulh, 0x00000000, 0x80000000, 0x00000000 );
TEST_RR_OP(67,  mulh, 0xffff0081, 0xaaaaaaab, 0x0002fe7d );
TEST_RR_OP(68,  mulh, 0xffff0081, 0x0002fe7d, 0xaaaaaaab );
TEST_RR_OP(69,  mulh, 0x00010000, 0xff000000, 0xff000000 );
TEST_RR_OP(70,  mulh, 0x00000000, 0xffffffff, 0xffffffff );
TEST_RR_OP(71,  mulh, 0xffffffff, 0xffffffff, 0x00000001 );
TEST_RR_OP(72,  mulh, 0xffffffff, 0x00000001, 0xffffffff );

TEST_RR_OP(81,  mulhsu, 0x00000000, 0x00000000, 0x00000000 );
TEST_RR_OP(82,  mulhsu, 0x00000000, 0x00000001, 0x00000001 );
TEST_RR_OP(83,  mulhsu, 0x00000000, 0x00000003, 0x00000007 );
TEST_RR_OP(84,  mulhsu, 0x00000000, 0x00000000, 0xffff8000 );
TEST_RR_OP(85,  mulhsu, 0x00000000, 0x80000000, 0x00000000 );
TEST_RR_OP(86,  mulhsu, 0x80004000, 0x80000000, 0xffff8000 );
TEST_RR_OP(87,  mulhsu, 0xffff0081, 0xaaaaaaab, 0x0002fe7d );
TEST_RR_OP(88,  mulhsu, 0x0001fefe, 0x0002fe7d, 0xaaaaaaab );
TEST_RR_OP(89,  mulhsu, 0xff010000, 0xff000000, 0xff000000 );
TEST_RR_OP(90,  mulhsu, 0xffffffff, 0xffffffff, 0xffffffff );
TEST_RR_OP(91,  mulhsu, 0xffffffff, 0xffffffff, 0x00000001 );
TEST_RR_OP(92,  mulhsu, 0x00000000, 0x00000001, 0xffffffff );

TEST_RR_OP(101,  mulhu, 0x00000000, 0x00000000, 0x00000000 );
TEST_RR_OP(102,  mulhu, 0x00000000, 0x00000001, 0x00000001 );
TEST_RR_OP(103,  mulhu, 0x00000000, 0x00000003, 0x00000007 );
TEST_RR_OP(104,  mulhu, 0x00000000, 0x00000000, 0xffff8000 );
TEST_RR_OP(105,  mulhu, 0x00000000, 0x80000000, 0x00000000 );
TEST_RR_OP(106,  mulhu, 0x7fffc000, 0x80000000, 0xffff8000 );
TEST_RR_OP(107,  mulhu, 0x0001fefe, 0xaaaaaaab, 0x0002fe7d );
TEST_RR_OP(108,  mulhu, 0x0001fefe, 0x0002fe7d, 0xaaaaaaab );
TEST_RR_OP(109,  mulhu, 0xfe010000, 0xff000000, 0xff000000 );
TEST_RR_OP(110,  mulhu, 0xfffffffe, 0xffffffff, 0xffffffff );
TEST_RR_OP(111,  mulhu, 0x00000000, 0xffffffff, 0x00000001 );
TEST_RR_OP(112,  mulhu, 0x00000000, 0x00000001, 0xffffffff );

// 4. fail函数：无符号依赖，从x10读取测试编号
extern "C" void fail() {
    int test_num;
    __asm__ volatile (
        "mv  %0, x10\n"
        : "=r"(test_num)
        :
        :
    );
    printf_("Test %d failed! (stopped)\n", test_num);
    __asm__ volatile ("ebreak;");
}

//--------------------------------------------------------------------------
// Main函数：无宏调用，格式简单
int main( int argc, char* argv[] )
{
    int begin_time = time();
    int begin_insn = insn();

    printf_("Start testing div...\n");
    test_1(); test_2(); test_3(); test_4(); test_5(); test_6(); test_7(); test_8(); test_9();
    printf_("div tests passed!\n\n");

    printf_("Start testing divu...\n");
    test_11(); test_12(); test_13(); test_14(); test_15(); test_16(); test_17(); test_18(); test_19();
    printf_("divu tests passed!\n\n");

    printf_("Start testing rem...\n");
    test_21(); test_22(); test_23(); test_24(); test_25(); test_26(); test_27(); test_28(); test_29();
    printf_("rem tests passed!\n\n");

    printf_("Start testing remu...\n");
    test_31(); test_32(); test_33(); test_34(); test_35(); test_36(); test_37(); test_38(); test_39();
    printf_("remu tests passed!\n\n");

    printf_("Start testing mul...\n");
    test_41(); test_42(); test_43(); test_44(); test_45(); test_46(); test_47(); test_48(); test_49();test_50(); test_51(); test_52(); test_53(); test_54(); 
    printf_("mul tests passed!\n\n");

    printf_("Start testing mulh...\n");
    test_61(); test_62(); test_63(); test_64(); test_65(); test_66(); test_67(); test_68(); test_69();test_70(); test_71(); test_72(); 
    printf_("mulh tests passed!\n\n");

    printf_("Start testing mulhsu...\n");
    test_81(); test_82(); test_83(); test_84(); test_85(); test_86(); test_87(); test_88(); test_89();test_90(); test_91(); test_92(); 
    printf_("mulhsu tests passed!\n\n");

    printf_("Start testing mulhu...\n");
    test_101(); test_102(); test_103(); test_104(); test_105(); test_106(); test_107(); test_108(); test_109();test_110(); test_111(); test_112(); 
    printf_("mulhu tests passed!\n\n");

    uint32_t original_x4;
    // 读取x4的原始值并保存到变量中
    asm volatile (
        "mv %0, x4"  // 将x4的值移动到输出操作数%0
        : "=r"(original_x4)  // 输出操作数：保存到original_x4变量
        :                    // 输入操作数：无
        :                    // 被修改的寄存器：无（我们只读取x4）
    );
    printf_("x4: 0x%08x\n", original_x4);
    // 将0xffffffff写入x4寄存器
    asm volatile (
        "li x4, 0xffffffff"  // 加载立即数0xffffffff到x4
        :                    // 输出操作数：无
        :                    // 输入操作数：无
        : "x4"               // 被修改的寄存器：x4
    );
    // 验证x4的值
    uint32_t modified_x4;
    asm volatile (
        "mv %0, x4"
        : "=r"(modified_x4)
        :
        :
    );
    printf_("x4: 0x%08x\n", modified_x4);
    // 恢复x4的原始值
    asm volatile (
        "mv x4, %0"  // 将original_x4的值移动回x4
        :
        : "r"(original_x4)  // 输入操作数：使用original_x4变量
        : "x4"              // 被修改的寄存器：x4
    );
    // 再次验证x4的值
    uint32_t restored_x4;
    asm volatile (
        "mv %0, x4"
        : "=r"(restored_x4)
        :
        :
    );
    printf_("x4: 0x%08x\n", restored_x4);

    int end_time = time();
    int end_insn = insn();
    printf_("=== Test Summary ===\n");
    printf_("begin_time: %d\nend_time: %d\nTotal time: %d\n", 
            begin_time, end_time, end_time - begin_time);
    printf_("begin_insn: %d\nend_insn: %d\nTotal insn: %d\n", 
            begin_insn, end_insn, end_insn - begin_insn);

    set_npu_done();
    return 0;
}
