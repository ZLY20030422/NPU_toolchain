#!/bin/bash
# 测试算子库案例的执行脚本

# 设置工作目录
WORKDIR=$(pwd)

# 函数1：执行 make sim
run_quant() {
    echo "--- 开始执行量化 ---"
    
    # 进入到 kuiloong-quant目录并执行
    echo "--- 进入 kuiloong-quant  目录... ---"
    
    # 检查目录是否存在
    if [ ! -d "$quant_workdir" ]; then
        echo "错误: 目录 $quant_workdir 不存在"
        exit 1
    fi
    cd $quant_workdir

	# 执行模型转换
    echo "--- 执行模型转换 ---"
    python3 main_convert.py --model $quant_model_path/${filename} --workspace $output_model_path > log/model_convert.log 2>&1 || {
        echo "模型转换命令执行失败，查看 $quant_workdir/log/model_convert.log";
        tail -n 100 log/model_convert.log;
        exit 1;
    }
    if grep -qiE "error|exception|traceback|failed" log/model_convert.log; then
        echo "模型转换日志检测到错误，终止流程";
        tail -n 100 log/model_convert.log;
        exit 1;
    fi

    # 执行量化切片
    echo "--- 执行量化切片 ---"
    python3 main_quant.py --model $output_model_path/model/${onnx_filename}.onnx \
        --workspace $output_model_path/$onnx_filename/ \
        --input_scale 16 \
        --overwrite_input_shape \
        --input_shape 8,396 \
        --starter_enable --start_node "model_Gemm_149" \
        --slicer_enable \
        --peak_mem_elf 1.0 \
        --peak_mem_heap 1.0 \
        > log/model_quant.log 2>&1 || {
        echo "量化切片执行失败，查看 log/model_quant.log";
        tail -n 100 log/model_quant.log;
        exit 1;
    }
    if grep -qiE "error|exception|traceback|failed" log/model_quant.log; then
        echo "量化切片日志检测到错误，终止流程";
        tail -n 100 log/model_quant.log;
        exit 1;
    fi
}

# 主执行流程
echo "=== 开始执行量化 ==="
echo "处理的文件路径: $1"
model_path=$1
quant_workdir=${WORKDIR}/kuiloong-quant
quant_model_path=${WORKDIR}/kuiloong-quant/model
output_model_path=${WORKDIR}/kuiloong-quant/output
mlir_model_path=${WORKDIR}/kuiloong-mlir/model

# 具体执行文件
filename=$(basename "$model_path")
onnx_filename="${filename%.*}"

echo "模型名: $filename"

# 初始模型传递
if [ ! -d "$quant_model_path" ]; then
    echo "warning: 目录 $quant_model_path 不存在, 创建该目录."
	mkdir -p $quant_model_path
fi
cp $model_path $quant_model_path
echo "模型已复制到 ${quant_model_path} 目录"

# run quant
run_quant

# 量化后模型切片传递
# copy slice model 2 kuiloong-mlir
echo "拷贝切片模型到 kuiloong-mlir 目录..."
mkdir -p $mlir_model_path/onnx_output
rm -f $mlir_model_path/onnx_output/slice*
cp $output_model_path/$onnx_filename/onnx_output/slice* $mlir_model_path/onnx_output/ || {
    echo "错误: 切片文件复制失败"
    exit 1
}
echo "=== 所有操作完成 ==="
