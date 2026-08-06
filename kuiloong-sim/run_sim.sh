#!/bin/bash

# 定义路径
APP_DIR="/home/Operator/kuiloongNN/test/software/app"
BUILD_DIR="$APP_DIR/build"
DST_DIR="/home/Operator/lpnpu_sim/firmware/gcc_backend"

# 定义文件列表
FILES=(
    "$BUILD_DIR/instruction.hex"
    "$BUILD_DIR/memory.hex"
    "$BUILD_DIR/firmware.txt"
)

# 保存当前路径
ORIGINAL_DIR=$(pwd)

# 函数：build（执行 make sim）
build() {
    echo "==> Building firmware..."
    cd "$APP_DIR" || { echo "❌ Error: Cannot cd to $APP_DIR"; exit 1; }
    make sim || { echo "❌ Error: make sim failed"; exit 1; }
    cd "$ORIGINAL_DIR"
}

# 函数：move（复制文件）
move() {
    echo "==> Copying firmware files..."
    mkdir -p "$DST_DIR"
    for file in "${FILES[@]}"; do
        if [ -f "$file" ]; then
            echo "Copying $(basename "$file") to $DST_DIR"
            cp -f "$file" "$DST_DIR/"
        else
            echo "⚠️ Warning: $file not found!"
        fi
    done
}

# 函数：run（先 build 再 move）
run() {
    build
    move
}

# 主逻辑：参数解析
case "$1" in
    build)
        build
        ;;
    move)
        move
        ;;
    run)
        run
        ;;
    *)
        echo "用法: $0 {build|move|run}"
        exit 1
        ;;
esac

echo "✅ 完成：$1"
