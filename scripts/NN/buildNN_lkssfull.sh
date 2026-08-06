#!/bin/bash
# 测试算子库案例的编译脚本

# 设置工作目录
WORKDIR=$(pwd)

# 函数1：执行 make sim
build_software() {
    echo "--- 开始构建软件 ---"
    
    # 进入到 kuiloong-NN/test/software/lkssfull 目录并执行 make
    echo "进入 kuiloong-NN/test/software/lkssfull 目录..."
    
    # 检查目录是否存在
    if [ ! -d "${WORKDIR}/kuiloong-NN/test/software/lkssfull" ]; then
        echo "错误: 目录 kuiloong-NN/test/software/lkssfull 不存在"
        exit 1
    fi
    
    cd ${WORKDIR}/kuiloong-NN/test/software/lkssfull
    
    echo "执行 make sim..."
    make all -B
    
    # 检查 make sim 是否成功执行
    if [ $? -eq 0 ]; then
        echo "--- make sim 执行成功 ---"
    else
        echo "--- make sim 执行失败 ---"
        exit 1
    fi
}

# 函数2：复制文件到 firmware 目录
copy_files() {
    echo "--- 开始复制文件 ---"
    
    # 复制文件到 kuiloong-sim/firmware/ 目录
    echo "复制文件到 kuiloong-sim/firmware/ 目录..."
    cd ${WORKDIR}
    
    # 检查目标目录是否存在，如果不存在则创建
    if [ ! -d "${WORKDIR}/kuiloong-sim/firmware/gcc_backend/" ]; then
        echo "创建目录 kuiloong-sim/firmware/gcc_backend/"
        mkdir -p ${WORKDIR}/kuiloong-sim/firmware/gcc_backend/
    fi
    
    # 复制文件 (复制编译生成的关键文件) 
    # 1. instruction.hex
    if [ -f "${WORKDIR}/kuiloong-NN/test/software/lkssfull/build/instruction.hex" ]; then
        cp ${WORKDIR}/kuiloong-NN/test/software/lkssfull/build/instruction.hex ${WORKDIR}/kuiloong-sim/firmware/gcc_backend/
        echo "--- 文件复制成功: instruction.hex ---"
    else
        echo "警告: instruction.hex 不存在"
    fi
    # 2. memory.hex
    if [ -f "${WORKDIR}/kuiloong-NN/test/software/lkssfull/build/memory.hex" ]; then
        cp ${WORKDIR}/kuiloong-NN/test/software/lkssfull/build/memory.hex ${WORKDIR}/kuiloong-sim/firmware/gcc_backend/
        echo "--- 文件复制成功: memory.hex ---"
    else
        echo "警告: memory.hex 不存在"
    fi
    # 3. firmware.txt
    if [ -f "${WORKDIR}/kuiloong-NN/test/software/lkssfull/build/firmware.txt" ]; then
        cp ${WORKDIR}/kuiloong-NN/test/software/lkssfull/build/firmware.txt ${WORKDIR}/kuiloong-sim/firmware/gcc_backend/
        echo "--- 文件复制成功: firmware.txt ---"
    else
        echo "警告: firmware.txt 不存在"
    fi
}



# 主执行流程
echo "=== KuiloongNN 软件构建脚本 ==="

# 执行构建
build_software

# 执行文件复制
copy_files

# 检查 build 目录下是否有其他生成的文件
if [ -d "${WORKDIR}/kuiloong-NN/test/software/lkssfull/build" ]; then
    echo "检查 build 目录中的文件..."
    # 可以根据需要复制 build 目录中的特定文件
fi

echo "=== 所有操作完成 ==="
