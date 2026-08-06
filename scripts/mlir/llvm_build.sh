#!/bin/bash

# 设置工作目录
WORKDIR=$(pwd)
MLIR_PROJ_PATH=${WORKDIR}/kuiloong-mlir


# 主执行流程
echo "=== Kuiloong-Mlir 编译器构建 ==="

# 进入工作目录 & 执行kuiloong编译
cd $MLIR_PROJ_PATH
bash scripts/build-llvm-mlir.sh

echo "=== 所有操作完成 ==="
