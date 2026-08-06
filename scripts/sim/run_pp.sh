#!/bin/bash
# 测试算子库案例的执行脚本
# 用法:
#   bash run_pp.sh sample           # 运行默认示例
#   bash run_pp.sh case <案例名>     # 运行指定案例
#   bash run_pp.sh batch            # 运行批量测试

# 设置工作目录
WORKDIR=$(pwd)

# 函数1：执行 make sim
run_sample() {
    echo "--- 开始执行仿真器 ---"
    echo "进入 kuiloong-sim  目录..."

    # 检查目录是否存在
    if [ ! -d "${WORKDIR}/kuiloong-sim/" ]; then
        echo "错误: 目录 kuiloong-sim 不存在"
        exit 1
    fi
    cd ${WORKDIR}/kuiloong-sim/

    python3 main_config_pp.py --case gcc_backend --log warning --logpath log/gcc_backend/

    # 执行仿真流程信息收集
    mkdir -p tmp
    python3 scripts/malloc_analysis_ff.py

}

# 函数2：执行指定案例仿真
run_sim() {
    local case_name=$1
    
    if [ -z "${WORKDIR}/kuiloong-sim/firmware/$case_name" ]; then
        echo "错误: 未指定案例名称"
        echo "用法: bash run_pp.sh case <案例名>"
        exit 1
    fi
    
    echo "--- 开始执行仿真器 ---"
    echo "案例名称: $case_name"
    echo "进入 kuiloong-sim  目录..."

    # 检查目录是否存在
    if [ ! -d "${WORKDIR}/kuiloong-sim/" ]; then
        echo "错误: 目录 kuiloong-sim 不存在"
        exit 1
    fi
    cd ${WORKDIR}/kuiloong-sim/

    python3 main_config_pp.py --case $case_name --log warning --logpath log/$case_name/ --mode fix

    # 执行仿真流程信息收集
    mkdir -p tmp
    python3 scripts/malloc_analysis_ff.py --file-path log/$case_name/gcc_backend.log --output-dir log/$case_name/

}

# 函数3：执行 make sim
run_batch() {
    echo "--- 开始执行批量仿真 ---"
    echo "进入 kuiloong-sim  目录..."

    # 检查目录是否存在
    if [ ! -d "${WORKDIR}/kuiloong-sim/" ]; then
        echo "错误: 目录 kuiloong-sim 不存在"
        exit 1
    fi
    cd ${WORKDIR}/kuiloong-sim/
    
    # 创建批量日志目录
    mkdir -p log/batch
    
    # 定义测试案例列表
    test_cases=("7_sau_KUILOONG_DEBUG_TEST_GEMM"
        "7_sau_KUILOONG_DEBUG_TEST_FC"
        "7_sau_KUILOONG_DEBUG_TEST_PWCONV"
        "7_sau_KUILOONG_DEBUG_TEST_CONV"
        "7_sau_KUILOONG_DEBUG_TEST_CONV_S2"
        "7_sau_KUILOONG_DEBUG_TEST_DWCONV"
        "7_sau_KUILOONG_DEBUG_TEST_DWCONV_S2"
        "7_sau_KUILOONG_DEBUG_TEST_GEMM_16B"
        "7_sau_KUILOONG_DEBUG_TEST_FC_16B"
        "7_sau_KUILOONG_DEBUG_TEST_PWCONV_16B"
        "7_sau_KUILOONG_DEBUG_TEST_CONV_16B"
        "7_sau_KUILOONG_DEBUG_TEST_CONV_S2_16B"
        "7_sau_KUILOONG_DEBUG_TEST_DWCONV_16B"
        "7_sau_KUILOONG_DEBUG_TEST_DWCONV_S2_16B"
    )
    
    # 执行仿真器仿真并保存日志
    for case in "${test_cases[@]}"; do
        echo "=== 运行测试案例: $case ==="
        python3 main_config_pp.py --case $case --log warning --logpath log/batch/$case/
    done

    echo "--- 批量仿真完成，日志已保存到 log/batch/ ---"

}

# 主执行流程

# 执行前更新
# cp -a kuiloong-NN/test/testcase/lkssfull/* kuiloong-sim/firmware/

mode=$1
case_name=$2

case "$mode" in
    sample)
        echo "=== 模式: 运行默认示例 ==="
        run_sample
        ;;
    case)
        echo "=== 模式: 运行指定案例 ==="
        run_sim "$case_name"
        ;;
    batch)
        echo "=== 模式: 运行批量测试 ==="
        run_batch
        ;;
    *)
        echo "错误: 未知模式 '$mode'"
        echo ""
        echo "用法:"
        echo "  bash run_pp.sh sample           # 运行默认示例"
        echo "  bash run_pp.sh case <案例名>     # 运行指定案例"
        echo "  bash run_pp.sh batch            # 运行批量测试"
        echo ""
        echo "示例:"
        echo "  bash run_pp.sh sample"
        echo "  bash run_pp.sh case gcc_backend"
        echo "  bash run_pp.sh batch"
        exit 1
        ;;
esac

echo "=== 所有操作完成 ==="
