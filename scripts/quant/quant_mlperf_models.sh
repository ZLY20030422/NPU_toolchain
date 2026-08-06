#!/bin/bash

set -e

WORKDIR=$(pwd)
QUANT_DIR=${WORKDIR}/kuiloong-quant
MODEL_DIR=${WORKDIR}/models/mlperf
OUTPUT_DIR=${QUANT_DIR}/output
LOG_DIR=${QUANT_DIR}/log

mkdir -p ${LOG_DIR}
rm -rf ${QUANT_DIR}/output/mlperf_*
rm -rf ${QUANT_DIR}/log/mlperf_*

cd ${QUANT_DIR}

echo "=== 开始顺序量化 models/mlperf 全部模型 ==="

echo "--- Quant active_model.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/active_model.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_active_model \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,52 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_active_model_quant.log 2>&1

echo "--- Quant ad01.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/ad01.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_ad01 \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,640 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_ad01_quant.log 2>&1

echo "--- Quant best_r2.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/best_r2.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_best_r2 \
  --input_scale 16 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_best_r2_quant.log 2>&1

echo "--- Quant kws.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/kws.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_kws \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,1,49,10 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_kws_quant.log 2>&1

echo "--- Quant material.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/material.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_material \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,6 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_material_quant.log 2>&1

echo "--- Quant resnet.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/resnet.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_resnet \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,32,32,3 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_resnet_quant.log 2>&1

echo "--- Quant strww.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/strww.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_strww \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,40,1,30 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_strww_quant.log 2>&1

echo "--- Quant vww.onnx ---"
python3 main_quant.py \
  --model ${MODEL_DIR}/vww.onnx \
  --workspace ${OUTPUT_DIR}/mlperf_vww \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,96,96,3 \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.03125 \
  --verbose \
  > ${LOG_DIR}/mlperf_vww_quant.log 2>&1

echo "=== models/mlperf 全部模型量化完成 ==="
