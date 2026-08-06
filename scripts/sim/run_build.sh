#!/bin/bash
# 测试算子库案例的执行脚本

# 设置工作目录
WORKDIR=$(pwd)

# 函数1：执行 make sim
run_build() {
    echo "--- 开始构建仿真器 ---"
    echo "进入 kuiloong-sim  目录..."

    # 检查目录是否存在
    if [ ! -d "${WORKDIR}/kuiloong-sim/" ]; then
        echo "错误: 目录 kuiloong-sim 不存在"
        exit 1
    fi
    cd ${WORKDIR}/kuiloong-sim/

    make build

    echo "--- 仿真器构建完成 ---"
}


# run build
run_build
