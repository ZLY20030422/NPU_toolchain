#!/bin/bash

set -o pipefail

# 设置工作目录
WORKDIR=$(pwd)

# 函数1：DAG模式 - 先用 Onnxgraph 前端处理各 slice，再基于 toml 生成批处理代码
run_model_extra_dag() {
    echo "--- 开始DAG模式：算子搜索和算子融合 ---"

    if [ -z "$DAG_TOML" ]; then
        echo "[ERROR] DAG模式需要设置 DAG_TOML 变量"
        return 1
    fi

    if [ ! -f "$DAG_TOML" ]; then
        echo "[ERROR] 找不到 toml 文件: $DAG_TOML"
        return 1
    fi

    for file in "$MODEL_PATH"/*.onnx; do
        [ -e "$file" ] || continue
        base_name=$(basename "$file" .onnx)
        output_file="$CASE_DIR/${base_name}.py"
        model_fix=$base_name
        echo "正在处理: $file → $output_file"

        python3 "$ONNX_FRONTEND" -i "$file" -o "$output_file" -f main_$model_fix > /dev/null || return 1
    done

    echo "--- 生成DAG批处理代码 ---"
    python3 src/CodeGen/generate_batch.py --dag -a "$DAG_TOML" -o "$CASE_DIR" || return 1

    echo "--- DAG代码生成完成 ---"
}

# 函数2: 前中端编译器处理
run_model_compiler_rv32() {
    echo "--- 开始前中端编译器处理 ---"

    for py_file in $CASE_DIR/*.py; do
        [ -e "$py_file" ] || continue
        base_name=$(basename "$py_file" .py)
        raw_output="$CASE_DIR/${base_name}.ll.raw"
        output_file="$CASE_DIR/${base_name}.ll"
        echo "正在处理: $py_file → ${base_name}.ll"
        ./build/kuiloong "$py_file" -emit=llvm > "$raw_output" 2>&1 || {
            cat "$raw_output" >&2
            rm -f "$raw_output"
            return 1
        }
        sed '/^==[0-9]\+==LeakSanitizer /d; /^==[0-9]\+==HINT: /d; /^==[0-9]\+==/d' "$raw_output" > "$output_file"
        # rm -f "$raw_output"
        [ -s "$output_file" ] || {
            echo "[ERROR] Empty LLVM IR generated for $py_file" >&2
            return 1
        }
    done

    echo "--- 处理完成 ---"
}

# 函数3: 后编译器处理
run_object_compiler_rv32() {
    echo "--- 开始后编译器处理 ---"

    for ll_file in $CASE_DIR/*.ll; do
        [ -e "$ll_file" ] || continue
        base_name=$(basename "$ll_file" .ll)
        output_file="$CASE_DIR/${base_name}.o"
        echo "正在处理: $ll_file → $output_file"
        clang -c "$ll_file" -opaque-pointers -target riscv32 -march=rv32imc -Wno-override-module -o "$output_file" > /dev/null || return 1
        riscv32-unknown-linux-gnu-objcopy --rename-section .rodata=.${base_name}.rodata "$output_file" > /dev/null || return 1
    done

    echo "--- 处理完成 ---"
}

# 函数4: 检查测试路径是否存在，若不存在则创建
ensure_test_path() {
    local dir="$1"
    
	if [ -z "$dir" ]; then
        echo "[ERROR] 需要传入目录路径"
        return 1
    fi

    if [ ! -d "$dir" ]; then
        mkdir -p "$dir"
        echo "目录 $dir 已创建"
    else
        rm -f "$dir"/*
        echo "目录 $dir 已存在"
    fi
}

# ----------------------------- 主执行流程 ----------------------------------
echo "=== Kuiloong-Mlir 软件构建脚本 ==="

# 配置输入
# 用法: bash compile_batch.sh <model_path> [case_name] [NN_CASE] [fix]
# 也可在不部署 NN_CASE 时使用: bash compile_batch.sh <model_path> [case_name] fix
# 统一使用 DAG 模式；model_path 下必须存在 *.toml 文件
MODEL_PATH=${1:-model/onnx_output/}
CASE_NAME=${2:-batch}
CASE_DIR=${WORKDIR}/test/$CASE_NAME
NN_TESTS_DIR=${WORKDIR}/../kuiloong-NN/test/software/lkssfull/tests
NN_CASE=${3:-}
MEM_PROFILE=${4:-legacy}
ONNX_FRONTEND=${ONNX_FRONTEND:-src/Onnxgraph/extra_re.py}

if [ "$NN_CASE" = "fix" ]; then
    NN_CASE=""
    MEM_PROFILE="fix"
fi

case "$MEM_PROFILE" in
    legacy|"")
        export KUILOONG_MEM_PROFILE=legacy
        ;;
    fix)
        export KUILOONG_MEM_PROFILE=fix
        ;;
    *)
        echo "[ERROR] Unsupported memory profile: $MEM_PROFILE"
        echo "Usage: bash compile_batch.sh <model_path> [case_name] [NN_CASE] [fix]"
        exit 1
        ;;
esac

echo "工作目录: $WORKDIR"
echo "模型路径: $MODEL_PATH"
echo "测试目录: $CASE_DIR"
echo "内存配置: $KUILOONG_MEM_PROFILE"
echo "ONNX前端: $ONNX_FRONTEND"

if [ ! -f "$ONNX_FRONTEND" ]; then
    echo "[ERROR] 找不到 ONNX 前端脚本: $ONNX_FRONTEND"
    exit 1
fi

# 检查out路径
ensure_test_path "$CASE_DIR"

# DAG 是唯一批处理模式：线性链路也通过 slice_order.toml 表达为 DAG。
DAG_TOML=$(find "$MODEL_PATH" -maxdepth 1 -name "*.toml" | sort | head -n 1)
if [ -z "$DAG_TOML" ]; then
    echo "[ERROR] 当前 compile_batch.sh 仅支持 DAG 模式，需要在模型目录中提供 slice_order.toml 或等价 *.toml"
    echo "[ERROR] 模型目录: $MODEL_PATH"
    exit 1
fi

echo "模式: DAG (toml: $DAG_TOML)"
run_model_extra_dag || exit 1

run_model_compiler_rv32 || exit 1
run_object_compiler_rv32 || exit 1

echo "=== 所有操作完成 ==="

# 将编译产物复制到对应的 kuiloong-NN testscase/nn2 目录
deploy_to_nn() {
    if [ -z "$NN_CASE" ]; then
        return 0
    fi

    local dest_case_dir="${NN_TESTS_DIR}/${NN_CASE}"
    local nn2_dir="${dest_case_dir}/nn2"
    mkdir -p "$dest_case_dir"
    mkdir -p "$nn2_dir"
    echo "--- 部署编译产物到 ${nn2_dir} ---"
    rm -rf "${nn2_dir:?}/"*
    cp -r ${CASE_DIR}/* "$nn2_dir"/
    for f in main_graph.cpp model_inference.lds main.cpp; do
        [ -f "$nn2_dir/$f" ] && cp "$nn2_dir/$f" "$dest_case_dir/$f"
    done
    echo "--- 部署完成 ---"
}

deploy_to_nn
