#!/bin/bash

platform="$1"
casename="$2"
echo "你输入的平台是: $platform"
echo "你输入的测试用例名称是: $casename"

if [ "$platform" = "" ] || [ "$casename" = "" ]; then
    echo "错误: 请提供平台和测试用例名称"
    echo "用法: $0 <platform> <casename>"
    exit 1
fi

echo "开始编译测试用例: $casename"
make all -B

echo "模拟测试已完成"
make mod4


target_dir="../../testcase/$platform/$casename"
mkdir -p "$target_dir"

cp build/*.hex "$target_dir/"
cp build/*.txt "$target_dir/"
echo "文件已复制到目标文件夹"
