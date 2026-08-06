#!/bin/bash
source scripts/elf_analyzer.sh

# command:
# bash my_testcase_single.sh <硬件名称> <用例名> [宏1] [宏2]
# 示例1: bash my_testcase_single.sh mikui_dma hello
# 示例2: bash my_testcase_single.sh lkssfull 7_sau KUILOONG_DEBUG TEST_PWCONV_16B

hard_name="$1"
case_name="$2"
compile_macro1="$3"
compile_macro2="$4"

if [ -z "$hard_name" ] || [ -z "$case_name" ]; then
    echo "错误: 缺少必要参数"
    echo "用法: $0 <硬件名称> <用例名> [宏1] [宏2]"
    echo "示例1: $0 mikui_dma hello"
    echo "示例2: $0 lkssfull 7_sau KUILOONG_DEBUG TEST_PWCONV_16B"
    exit 1
fi

echo "==================== 单用例模式 ===================="
echo "你输入的硬件名称是: $hard_name"
echo "你输入的测试用例名称是: $case_name"
if [ -n "$compile_macro1" ]; then
    echo "宏参数1: $compile_macro1"
fi
if [ -n "$compile_macro2" ]; then
    echo "宏参数2: $compile_macro2"
fi

suffix=""
if [ -n "$compile_macro1" ]; then
    suffix="_${compile_macro1}"
    if [ -n "$compile_macro2" ]; then
        suffix="${suffix}_${compile_macro2}"
    fi
fi

target_dir="../../testcase/$hard_name/${case_name}${suffix}"
mkdir -p "$target_dir"
echo "==================== 目标目录已创建 ===================="

if [ -n "$compile_macro1" ]; then
    make all -B SRC_DIR=tests/$case_name COMPILE_MACRO1="$compile_macro1" COMPILE_MACRO2="$compile_macro2" > $target_dir/compile.log
else
    make all -B SRC_DIR=tests/$case_name > $target_dir/compile.log
fi
if [ $? -ne 0 ]; then
    echo "❌ 编译失败: $case_name"
    exit 1
fi
echo "==================== 编译链接已完成 ===================="

make mod4
if [ $? -ne 0 ]; then
    echo "❌ 生成测试文件失败: $case_name"
    exit 1
fi
echo "==================== 测试文件已完成 ===================="

run_model_compiler
echo "==================== ELF 分析已完成 ===================="

cp build/*.hex "$target_dir/"
cp build/*.txt "$target_dir/"
echo "==================== 文件复制已完成 ===================="
