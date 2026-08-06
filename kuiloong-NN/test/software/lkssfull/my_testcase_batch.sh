#!/bin/bash
source scripts/elf_analyzer.sh

# command:
# bash my_testcase_batch.sh <硬件名称> <配置文件路径>
# 示例: bash my_testcase_batch.sh mikui_dma testcases.txt
#
# 配置文件格式（每行一个用例，支持宏参数，#开头为注释）:
#   case_name
#   case_name MACRO1
#   case_name MACRO1 MACRO2

hard_name="$1"
config_file="$2"

if [ -z "$hard_name" ] || [ -z "$config_file" ]; then
    echo "错误: 缺少必要参数"
    echo "用法: $0 <硬件名称> <配置文件路径>"
    echo "示例: $0 mikui_dma testcases.txt"
    exit 1
fi

if [ ! -f "$config_file" ]; then
    echo "错误: 配置文件不存在: $config_file"
    exit 1
fi

echo "==================== 批量模式: 从配置文件读取 ===================="
echo "硬件名称: $hard_name"
echo "配置文件: $config_file"
echo ""

# 读取配置文件中的用例名称列表（忽略空行和#开头的注释）
case_list=()
macro_list=()

while IFS= read -r line || [ -n "$line" ]; do
    # 去除前后空格
    line=$(echo "$line" | xargs)

    # 跳过空行和注释行
    if [ -z "$line" ] || [ "${line:0:1}" = "#" ]; then
        continue
    fi

    # 拆分：第一个字段是 case_name，其余是宏
    case_name=$(echo "$line" | awk '{print $1}')
    macros=$(echo "$line" | cut -d' ' -s -f2-)

    case_list+=("$case_name")
    macro_list+=("$macros")
done < "$config_file"

total_cases=${#case_list[@]}
echo "共找到 $total_cases 个测试用例"
echo "------------------------------------------------------------"

# 创建 regress_cases.txt 文件和初始化 fail_log.txt
regress_file="../../testcase/$hard_name/regress_cases.txt"
mkdir -p "../../testcase/$hard_name"
mkdir -p build
> "$regress_file"
> build/fail_log.txt
echo "回归测试用例列表文件: $regress_file"
echo "失败日志文件已初始化: build/fail_log.txt"

# 循环处理每个测试用例
for i in "${!case_list[@]}"; do
    case_name="${case_list[$i]}"
    macros="${macro_list[$i]}"
    case_num=$((i + 1))

    echo ""
    echo "==================== [$case_num/$total_cases] 处理用例: $case_name ===================="
    echo "硬件名称: $hard_name"
    echo "用例名称: $case_name"
    if [ -n "$macros" ]; then
        echo "宏参数: $macros"
    else
        echo "宏参数: <无>"
    fi

    suffix=""
    if [ -n "$macros" ]; then
        suffix="_${macros// /_}"
    fi

    target_dir="../../testcase/$hard_name/${case_name}${suffix}"
    mkdir -p "$target_dir"
    echo "目标目录: $target_dir"

    echo "-------- 编译链接 --------"
    if [ -n "$macros" ]; then
        # 将 macros 分割成两个部分
        read -ra macro_array <<< "$macros"
        compile_macro1="${macro_array[0]}"
        compile_macro2="${macro_array[1]:-}"
        make all -B SRC_DIR=tests/$case_name/ COMPILE_MACRO1="$compile_macro1" COMPILE_MACRO2="$compile_macro2" > $target_dir/compile.log
        if [ $? -ne 0 ]; then
            echo "❌ 编译失败: $case_name"
            echo "$case_name $macros" >> build/fail_log.txt
        fi
    else
        make all -B SRC_DIR=tests/$case_name/ > $target_dir/compile.log
        if [ $? -ne 0 ]; then
            echo "❌ 编译失败: $case_name"
            echo "$case_name" >> build/fail_log.txt
        fi
    fi

    echo "-------- 生成测试文件 --------"
    make mod4
    if [ $? -ne 0 ]; then
        echo "❌ 生成测试文件失败: $case_name"
        continue
    fi

    echo "-------- ELF 分析 --------"
    run_model_compiler 2>/dev/null

    echo "-------- 复制文件 --------"
    cp build/firmware.bin "$target_dir/" 2>/dev/null
    cp build/compile.log "$target_dir/" 2>/dev/null
    cp build/*.hex "$target_dir/" 2>/dev/null
    cp build/*.txt "$target_dir/" 2>/dev/null

    # 记录到 regress_cases.txt
    echo "${case_name}${suffix}" >> "$regress_file"
    echo "✅ 用例 ${case_name}${suffix} 已记录到回归测试列表$regress_file"

    echo "✅ 用例 $case_name 处理完成"
    echo "------------------------------------------------------------"
done

echo ""
echo "==================== 批量处理完成 ===================="
echo "总计处理: $total_cases 个用例"
