#!/bin/bash

# 设置工作目录
WORKDIR=$(pwd)

run_gen_testdata() {
    echo "--- 开始生成测试数据testdata.h ---"
    cd ${WORKDIR}/ACE_AI || { echo "错误：无法进入 ACE_AI 目录"; exit 1; }
    python3 data_generator.py ${INPUT}
    cd ${WORKDIR} || { echo "错误：无法返回工作目录"; exit 1; }
    cp ACE_AI/tmp/veu_benchmark_testdata.h kuiloong-NN/test/software/app/benchmark/veu_benchmark_testdata.h
    echo "--- 处理完成 ---"
}


# 主执行流程
echo "=== ACE_AI 数据构建脚本 ==="

INPUT=$1
if [ -z "$INPUT" ]; then
    echo "使用方法: $0 <参数>"
    echo "参数示例: vector num"
    exit 1
fi
# 执行构建
run_gen_testdata

# 流程结束
echo "=== 所有操作完成 ==="
