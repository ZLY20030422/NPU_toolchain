#!/bin/bash

# 设置工作目录
WORKDIR=$(pwd)

clean_model_cache() {
    echo "--- 开始清理内容 ---"
    rm -f $CASE_DIR/*
    echo "--- 处理完成 ---"
}

run_model_extra() {
    echo "--- 开始处理搜索树和算子融合 ---"
    python3 src/Onnxgraph/extra.py -i "$MODEL_FILE" -o $CASE_DIR/compile.py -f main_$MODEL_FIX > $CASE_DIR/graph.log
    echo "--- 处理完成 ---"
}

run_model_mlir() {
    echo "--- 开始前端编译器llvm处理 : mlir转换 ---"
	./build/kuiloong $CASE_DIR/compile.py -emit=mlir 2>&1 | tee $CASE_DIR/compile.mlir > /dev/null
    echo "--- 处理完成 ---"
}

run_model_compiler_rv32() {
    echo "--- 开始前端编译器llvm处理 : llvm转换 ---"
    ./build/kuiloong $CASE_DIR/compile.py -emit=llvm 2>&1 | tee $CASE_DIR/compile.ll > /dev/null
    echo "--- 处理完成 ---"
}

run_object_compiler_rv32() {
    echo "--- 开始前端编译器llvm处理 : 目标文件编译 ---"
    clang -c $CASE_DIR/compile.ll -opaque-pointers -target riscv32 -march=rv32imc -opaque-pointers -o $CASE_DIR/kuiloong.o > /dev/null
    echo "--- 处理完成 ---"
}

run_main_graph_gen() {
    echo "--- 开始主图生成 ---"
    python src/CodeGen/generate_main.py $CASE_DIR/graph_io.json $CASE_DIR/kuiloong.hpp $CASE_DIR/main.cpp > $CASE_DIR/codegen.log
    echo "--- 处理完成 ---"
}

# 主执行流程
echo "=== Kuiloong-Mlir 单文件 构建脚本 ==="

# 输入设置model
echo "工作目录: $WORKDIR"

MODEL_FILE=${1:-lenet_quant.onnx}
MODEL_FIX=$(basename "${MODEL_FILE%.onnx}")

CASE_NAME=${2:-demo}
CASE_DIR=${WORKDIR}/test/$CASE_NAME

mkdir -p $CASE_DIR
clean_model_cache

# 执行构建
run_model_extra
run_model_mlir
run_model_compiler_rv32
run_object_compiler_rv32
run_main_graph_gen

echo "=== All Done ! ==="
