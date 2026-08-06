#!/bin/bash

set -e

WORKDIR=$(pwd)
MLIR_DIR=${WORKDIR}/kuiloong-mlir
QUANT_OUTPUT_DIR=${WORKDIR}/kuiloong-quant/output
LOG_DIR=${MLIR_DIR}/log
MEM_PROFILE=${1:-}

if [ -n "${MEM_PROFILE}" ] && [ "${MEM_PROFILE}" != "fix" ]; then
  echo "Usage: bash scripts/mlir/mlir_mlperf_models.sh [fix]"
  echo "  fix: pass the expanded memory profile to compile_batch.sh"
  exit 1
fi

mkdir -p "${LOG_DIR}"

cd "${MLIR_DIR}"

run_mlir() {
  local case_name=$1
  local model_path="${QUANT_OUTPUT_DIR}/${case_name}/onnx_output"
  local log_file="${LOG_DIR}/${case_name}_mlir.log"

  echo "--- MLIR ${case_name} ---"

  if [ ! -d "${model_path}" ]; then
    echo "错误: 找不到切片目录 ${model_path}"
    echo "请先运行 scripts/quant/quant_mlperf_models.sh 生成量化切片"
    exit 1
  fi

  if ! compgen -G "${model_path}/*.onnx" > /dev/null; then
    echo "错误: ${model_path} 下没有 slice onnx 文件"
    exit 1
  fi

  local compile_args=("${model_path}" "${case_name}" "${case_name}" "fix")

  bash compile_batch.sh "${compile_args[@]}" > "${log_file}" 2>&1 || {
    echo "MLIR 编译失败: ${case_name}"
    echo "查看日志: ${log_file}"
    tail -n 100 "${log_file}"
    echo "复现命令:"
    printf '  cd %q && bash compile_batch.sh' "${MLIR_DIR}"
    printf ' %q' "${compile_args[@]}"
    printf '\n'
    exit 1
  }
}

echo "=== 开始顺序 MLIR 编译 models/mlperf 全部模型 ==="
echo "内存配置: ${MEM_PROFILE:-legacy}"

run_mlir mlperf_active_model
run_mlir mlperf_ad01
run_mlir mlperf_kws
run_mlir mlperf_material
run_mlir mlperf_resnet
run_mlir mlperf_strww
# run_mlir mlperf_best_r2
# run_mlir mlperf_vww

echo "=== models/mlperf 全部模型 MLIR 编译完成 ==="
