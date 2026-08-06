#!/bin/bash

# 获取项目根目录，假设脚本在 scripts 目录下
PROJECT_ROOT=$(dirname "$(realpath "$0")")/..

# 创建构建目录
BUILD_DIR="$PROJECT_ROOT/build"
mkdir -p "$BUILD_DIR"

# 进入构建目录
cd "$BUILD_DIR" || exit

# 运行 CMake 进行配置
echo "Running CMake configuration..."
cmake "$PROJECT_ROOT"
if [ $? -ne 0 ]; then
    echo "CMake configuration failed. Please check your CMakeLists.txt."
    exit 1
fi

# 编译项目
echo "Compiling the project..."
cmake --build .
if [ $? -ne 0 ]; then
    echo "Compilation failed. Please check your source code and dependencies."
    exit 1
fi

echo "Compilation completed successfully. The executable can be found in the build directory."
