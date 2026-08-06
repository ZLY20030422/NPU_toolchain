#!/bin/bash

# 清理旧的构建目录
LLVM_DIR=/tools/ic/llvm-project/llvm/
MLIR_BUILD_DIR=${LLVM_DIR}/../build-mlir/

echo "Removing old build directory..."
rm -rf "${MLIR_BUILD_DIR}"

# 定义CMake参数
ARGS=(
  -DLLVM_ENABLE_PROJECTS="clang;lld;mlir"
  -DLLVM_BUILD_EXAMPLES=ON
  -DLLVM_TARGETS_TO_BUILD="host;RISCV"
  -DCMAKE_BUILD_TYPE=Release
  -DLLVM_ENABLE_ASSERTIONS=ON
  
  -DLLVM_PARALLEL_COMPILE_JOBS=8
  -DLLVM_PARALLEL_LINK_JOBS=1
  -DLLVM_ENABLE_LLD=OFF
  
  -DLLVM_CCACHE_BUILD=OFF
  -DCMAKE_C_COMPILER=gcc
  -DCMAKE_CXX_COMPILER=g++
)

# 配置并构建
echo "Configuring LLVM/MLIR build..."
cmake -G Ninja -S ${LLVM_DIR} -B ${MLIR_BUILD_DIR} "${ARGS[@]}" || exit 1

echo "Building LLVM/MLIR..."
# 构建所有项目
cmake --build ${MLIR_BUILD_DIR} || exit 1

# 可选：运行MLIR测试（在构建完成后）
echo "Running MLIR tests..."
cmake --build ${MLIR_BUILD_DIR} --target check-mlir

echo "Build completed. Clang should be located at: ${MLIR_BUILD_DIR}/bin/clang"
