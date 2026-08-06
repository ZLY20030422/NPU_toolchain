# Kuiloong Toolchain 项目架构说明

本文档基于仓库当前代码与脚本实现，描述工具链的架构分层、模块边界、端到端数据流、关键产物路径，以及自动化脚本层与子项目内部构建层之间的关系。

## 1. 项目定位

该仓库是面向 Kuiloong NPU 的一体化部署与验证工具链，覆盖以下完整闭环：

1. 模型转换、量化、切片（面向硬件约束）
2. 前中端编译（ONNX Slice -> LLVM IR -> RISC-V 目标文件）
3. 后端链接（算子库 + 模型目标文件 -> 固件）
4. 指令级仿真（CPU + VEU + SAU + DMA + SRAM/Flash）
5. 报告与回归（ELF/内存/日志分析、批量 case 验证）

## 2. 总体架构（分层视角）

```text
应用层/自动化层（scripts）
  |- 量化入口：scripts/quant/*.sh
  |- 编译入口：scripts/mlir/*.sh
  |- 后端入口：scripts/NN/*.sh
  `- 仿真入口：scripts/sim/*.sh

核心能力层（四大子项目）
  |- kuiloong-quant  : 模型转换/量化/切片
  |- kuiloong-mlir   : 前中端编译与代码生成
  |- kuiloong-NN     : 算子库与固件链接
  `- kuiloong-sim    : 指令级系统仿真器

产物层（关键中间件）
  |- ONNX 切片 + TOML 执行配置
  |- RISC-V .o 目标文件 + 生成的主图源码
  |- firmware.elf / instruction.hex / memory.hex / firmware.txt
  `- 仿真日志、性能统计、内存分析图
```

## 3. 核心模块职责

### 3.1 kuiloong-quant（模型前处理与硬件约束收敛）

职责：

1. 模型格式转换（TFLite、PyTorch -> ONNX）
2. ONNX 级优化（重命名、形状推导、可选起始节点裁剪）
3. 量化（硬件侧/软件侧两套输出）
4. 内存约束切片（输出多个 slice + toml）
5. 生成用于结果比对的 sw_final.onnx

关键入口：

1. main_convert.py
2. main_quant.py

关键产物：

1. workspace/onnx_output/（给编译器的 slice 与配置）
2. workspace/hw_final.onnx（硬件侧最终图）
3. workspace/sw_final.onnx（软件对比图）

### 3.2 kuiloong-mlir（前中端编译器 + 图代码生成）

职责：

1. 将 ONNX slice 转为可编译的 Python 中间代码（extra.py）
2. 将中间代码输入 kuiloong 编译器，经过 Dialect/Pass 降低到 LLVM IR
3. 使用 clang 生成 RISC-V 目标文件 .o
4. 根据 graph_io.json 生成推理入口代码（kuiloong.hpp, main.cpp/main_graph.cpp）
5. 支持线性批处理和 DAG（toml）批处理

关键入口：

1. compile_batch.sh
2. src/Onnxgraph/extra.py
3. src/kuiloong.cpp
4. src/CodeGen/generate_batch.py

内部结构：

1. include/Frontend, src/Frontend：词法/语法/AST
2. include/Dialect, src/Dialect：自定义 KuiLoong Dialect 与 MLIR 生成
3. include/Pass, src/Pass：LowerToAffine / LowerToLLVM
4. src/Onnxgraph, src/CodeGen：ONNX 图解析与 C++ 桥接代码生成

关键产物：

1. test/[case]/*.ll
2. test/[case]/*.o
3. test/[case]/kuiloong.hpp
4. test/[case]/main.cpp 或 main_graph.cpp

### 3.3 kuiloong-NN（算子库与后端链接）

职责：

1. 提供 ACENN 算子库实现（acenn）
2. 编译并链接模型 .o 与算子库 .o 为 firmware.elf
3. 生成仿真加载文件 instruction.hex、memory.hex、flash.hex、firmware.txt
4. 支持多场景构建目录（app/lkss/lkssfull/RVtest）

关键入口：

1. test/software/lkssfull/Makefile + my_testcase.sh

关键产物：

1. test/software/lkssfull/build/firmware.elf
2. test/software/lkssfull/build/flash.hex
3. test/software/lkssfull/build/instruction.hex
4. test/software/lkssfull/build/memory.hex
5. test/software/lkssfull/build/firmware.txt

### 3.4 kuiloong-sim（系统级指令仿真）

职责：

1. 模拟 RISC-V CPU 与外设总线访问
2. 模拟 VEU/SAU/DMA/Flash/SRAM 等硬件行为
3. 执行 firmware 并输出时序、日志、运行时间统计
4. 对 malloc/free 日志进行可视化分析

关键入口：

1. main_config_pp.py（乒乓与多 SRAM 路径）

关键产物：

1. log/[case]/gcc_backend.log
2. trace 日志（pc 与指令轨迹）
3. tmp/memory_allocation_plot.png
4. 运行时间统计（VEU/SAU/CPU/Total）

## 4. 端到端数据流与构建流

### 4.1 主流程（推荐理解）

1. 输入模型进入 kuiloong-quant
2. 量化与切片得到 onnx_output/slice*.onnx（以及可选 toml）
3. slice 输入 kuiloong-mlir，生成 .ll 与 .o
4. .o 与 ACENN 代码在 kuiloong-NN 链接为 firmware.elf
5. 生成 hex/txt 并拷贝到 kuiloong-sim/firmware/[case]
6. kuiloong-sim 加载执行，输出日志、性能与内存分析

### 4.2 关键产物路径（跨模块）

1. 量化输出：kuiloong-quant/output/[workspace]/onnx_output/
2. 编译输入：kuiloong-mlir/model/onnx_output/
3. 编译输出：kuiloong-mlir/test/[case]/
4. 后端构建：kuiloong-NN/test/software/[scene]/build/
5. 仿真加载：kuiloong-sim/firmware/gcc_backend/ 或 firmware/[case]/
6. 分析报告：kuiloong-sim/log/, kuiloong-NN/test/software/*/build/

## 5. 模型构建流示例

以下示例参考 [test.md](test.md) 的 10_modeltest 链路，并补全 quant 阶段，形成“原始模型 -> 量化切分 -> 编译 -> 链接 -> 仿真”的完整工作流。

### 5.1 示例目标与约定

1. 示例模型：models/ad01_fp32.tflite
2. 示例 case：10_modeltest
3. 运行目录：仓库根目录
4. 目标：最终在仿真器中跑通 case 10_modeltest，并拿到性能与内存分析输出

### 5.2 第一步：Quant（模型转换 + 量化 + 切片）

进入量化工程，先把 预训练模型 转成 onnx，再执行量化与切片：

```bash
cd kuiloong-quant

python3 main_convert.py \
  --model ../models/ad01_fp32.tflite \
  --workspace ./output/ad01_demo

python3 main_quant.py \
  --model ./output/ad01_demo/model/ad01_fp32.onnx \
  --workspace ./output/ad01_demo/quant \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,32,32,3 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

说明：本示例直接调用 main_convert.py 与 main_quant.py，避免使用 scripts/quant/ 下的 wrapper 脚本（该层存在参数漂移历史）。

关键产物：

1. kuiloong-quant/output/ad01_demo/quant/onnx_output/（slice*.onnx 与可能的 toml）
2. kuiloong-quant/output/ad01_demo/quant/sw_final.onnx（软件比对模型）

将切片结果同步到 mlir 输入目录：

```bash
mkdir -p ../kuiloong-mlir/model/ad01_demo_sliced
cp -r ./output/ad01_demo/quant/onnx_output/* ../kuiloong-mlir/model/ad01_demo_sliced/
```

#### 5.2.1 获取 models/mlperf 模型输入尺寸

`models/mlperf/` 下的模型已经是 ONNX，通常不需要先跑 `main_convert.py`。获取单个模型输入/输出信息：

```bash
python3 kuiloong-sim/tools/extract_model_info.py models/mlperf/strww.onnx
```

批量查看目录下所有 ONNX 的输入信息：

```bash
for model in models/mlperf/*.onnx; do
  echo "== ${model} =="
  python3 kuiloong-sim/tools/extract_model_info.py "${model}" | sed -n '/^\[INPUTS\]/,/^\[OUTPUTS\]/p'
done
```

当前 `models/mlperf` 输入尺寸如下。写入 `main_quant.py --input_shape` 时去掉方括号和空格，例如 `[1, 40, 1, 30]` 写成 `1,40,1,30`。

| 模型 | 输入名 | 输入尺寸 | 输出尺寸 | 备注 |
| --- | --- | --- | --- | --- |
| active_model.onnx | state | [1, 52] | [1, 1] | 单输入 |
| ad01.onnx | inputs | [1, 640] | [1, 640] | 单输入 |
| best_r2.onnx | x_raw, x_feat | [1, 150, 4], [1, 22] | 6 个 [1] 输出 | 双输入，静态 shape 下优先不覆盖输入尺寸 |
| kws.onnx | input | [1, 1, 49, 10] | [1, 12] | 单输入 |
| material.onnx | input | [1, 6] | [1, 2], [1, 2] | 单输入，双输出 |
| resnet.onnx | inputs | [1, 32, 32, 3] | [1, 10] | NHWC |
| resnet32_simed.onnx | input | [1, 3, 32, 32] | [1, 10] | NCHW |
| strww.onnx | input | [1, 40, 1, 30] | [1, 3] | 单输入 |
| vww.onnx | inputs | [1, 96, 96, 3] | [1, 2] | NHWC |

说明：`--overwrite_input_shape` 只在需要强制覆盖输入 shape 时使用；如果 ONNX 本身已经是静态输入维度，可以先不传 `--overwrite_input_shape` 和 `--input_shape`，让 `onnxsim` 直接读取模型中的 shape。`best_r2.onnx` 是双输入模型，当前常规命令模板中的单个 `--input_shape` 更适合单输入模型。

#### 5.2.2 main_quant.py 参数组织

推荐以 `kuiloong-quant/main_quant.py` 为准直接执行；`scripts/quant/*.sh` 是 wrapper，部分脚本里硬编码了模型名、`--input_shape`、`--start_node` 和内存限制，换模型前需要同步检查。

| 参数 | 是否必填 | 推荐填写方式 |
| --- | --- | --- |
| `--model` | 必填 | 输入 float ONNX。`models/mlperf` 可直接写 `../models/mlperf/[model].onnx` |
| `--workspace` | 可选 | 输出目录，建议 `./output/mlperf_[model]` |
| `--input_scale` | 必填 | 当前脚本常用 `16` |
| `--bias_mode` | 可选 | 默认 `add_first`，也可选 `clip_first` |
| `--act_bits` | 可选 | 默认 `8` |
| `--overwrite_input_shape` | 可选 | 需要覆盖模型输入 shape 时打开 |
| `--input_shape` | 条件必填 | 与 `--overwrite_input_shape` 配套，来自上表输入尺寸 |
| `--slicer_enable` | 可选 | 需要给 MLIR/硬件后端生成 slice 时打开 |
| `--peak_mem_elf` | 条件必填 | 打开 slicer 时填写，单位 MB |
| `--peak_mem_heap` | 条件必填 | 打开 slicer 时填写，单位 MB |
| `--padder_enable` | 可选 | 需要硬件侧关键算子形状补齐时打开 |
| `--starter_enable` | 可选 | 需要从指定起始节点裁剪模型时打开 |
| `--start_node` | 条件必填 | 与 `--starter_enable` 配套，填写 ONNX 节点名 |
| `--verbose` | 可选 | 调试时打开 |

内存参数换算参考：32KB = `0.03125` MB，64KB = `0.0625` MB，256KB = `0.25` MB，1MB = `1.0` MB。实际值要按目标 SRAM/Flash 预算和切片结果调整。

单输入 MLPerf ONNX 的 quant 模板：

```bash
cd kuiloong-quant

python3 main_quant.py \
  --model ../models/mlperf/strww.onnx \
  --workspace ./output/mlperf_strww \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,40,1,30 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

如果模型输入已经是静态 shape，也可以先使用更短命令：

```bash
cd kuiloong-quant

python3 main_quant.py \
  --model ../models/mlperf/strww.onnx \
  --workspace ./output/mlperf_strww \
  --input_scale 16 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

#### 5.2.3 models/mlperf 对应量化命令

下面命令默认使用 `--input_scale 16`，打开自动切片，并以 32KB 作为 ELF 内存上限、256KB 作为 HEAP 内存上限。32KB 对应 `0.03125` MB。

推荐直接使用批量脚本。该脚本会按下面命令的顺序依次量化全部 MLPerf 模型：

```bash
bash scripts/quant/quant_mlperf_models.sh
```

从仓库根目录进入量化工程：

```bash
cd kuiloong-quant
```

`active_model.onnx`，输入尺寸 `[1, 52]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/active_model.onnx \
  --workspace ./output/mlperf_active_model \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,52 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`ad01.onnx`，输入尺寸 `[1, 640]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/ad01.onnx \
  --workspace ./output/mlperf_ad01 \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,640 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`best_r2.onnx`，输入尺寸 `[1, 150, 4]` 和 `[1, 22]`。这是双输入模型，优先让 ONNX 静态 shape 直接生效，不传单个 `--input_shape`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/best_r2.onnx \
  --workspace ./output/mlperf_best_r2 \
  --input_scale 16 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`kws.onnx`，输入尺寸 `[1, 1, 49, 10]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/kws.onnx \
  --workspace ./output/mlperf_kws \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,1,49,10 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`material.onnx`，输入尺寸 `[1, 6]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/material.onnx \
  --workspace ./output/mlperf_material \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,6 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`resnet.onnx`，输入尺寸 `[1, 32, 32, 3]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/resnet.onnx \
  --workspace ./output/mlperf_resnet \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,32,32,3 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`resnet32_simed.onnx`，输入尺寸 `[1, 3, 32, 32]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/resnet32_simed.onnx \
  --workspace ./output/mlperf_resnet32_simed \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,3,32,32 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`strww.onnx`，输入尺寸 `[1, 40, 1, 30]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/strww.onnx \
  --workspace ./output/mlperf_strww \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,40,1,30 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

`vww.onnx`，输入尺寸 `[1, 96, 96, 3]`：

```bash
python3 main_quant.py \
  --model ../models/mlperf/vww.onnx \
  --workspace ./output/mlperf_vww \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,96,96,3 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25 \
  --verbose
```

### 5.3 第二步：MLIR 编译（slice -> .o + 桥接代码）

在 mlir 工程中执行批量编译，并直接部署到 NN 对应用例目录：

```bash
cd ../kuiloong-mlir

bash compile_batch.sh \
  model/ad01_demo_sliced/ \
  ad01_demo \
  10_modeltest
```

关键产物：

1. kuiloong-mlir/test/ad01_demo/（.ll/.o/main_graph.cpp/main.cpp/kuiloong.hpp）
2. kuiloong-NN/test/software/lkssfull/tests/10_modeltest/nn2/（自动部署后的编译产物）

说明：第三个参数 10_modeltest 是 nn_case，指定后 compile_batch.sh 会自动把产物部署到 tests/10_modeltest/nn2/。

### 5.4 第三步：NN 后端链接（生成固件）

在lkssfull后端工程中编译并链接 firmware：

```bash
cd ../kuiloong-NN/test/software/lkssfull
bash my_testcase.sh lkssfull 10_modeltest
```

关键产物：

1. kuiloong-NN/test/software/lkssfull/build/（编译中间目录）
2. kuiloong-NN/test/testcase/lkssfull/10_modeltest/（firmware.elf、instruction.hex、globala.hex、globalb.hex、flash.hex、firmware.txt）
3. kuiloong-sim/firmware/10_modeltest/（my_testcase.sh 自动拷贝，供仿真直接加载）

### 5.5 第四步：SIM 仿真执行

回到根目录启动仿真：

```bash
cd ../../../../
bash scripts/sim/run_pp.sh case 10_modeltest
```

运行结束后可关注：

1. kuiloong-sim/log/10_modeltest/gcc_backend.log
2. kuiloong-sim/log/10_modeltest/main_running.log
3. kuiloong-sim/log/10_modeltest/gcc_trace.log
4. kuiloong-sim/log/10_modeltest/memory_allocation_plot.png

说明：run_pp.sh 的 case 模式会按 firmware/10_modeltest/ 目录自动加载 firmware.txt、instruction.hex、globala.hex、globalb.hex、flash.hex。

### 5.6 一条命令式回归入口（可选）

如果希望直接按既有回归入口执行同类 case，可参考：

```bash
python3 scripts/testmodel/testbestr2.py 13_mlperfad01
```

该脚本会串行执行：mlir 编译 -> NN 编译 -> sim 运行。

### 5.7 常见问题提示

1. 若 quant 阶段报输入维度相关错误，优先检查 --overwrite_input_shape 与 --input_shape 是否匹配模型真实输入。
2. 若 mlir 阶段提示找不到 slice，请确认 onnx_output 已完整复制到 kuiloong-mlir/model/ad01_demo_sliced/。
3. 若 NN 阶段链接失败，优先检查 tests/10_modeltest/nn2/ 下 .o 是否完整，以及 case 下 main_graph.cpp/main.cpp 是否已更新。

### 5.8 最短可执行命令块（从仓库根目录执行）

下面这段命令保留最小必要步骤，可直接复制执行：

```bash
set -e

pushd kuiloong-quant
python3 main_convert.py --model ../models/ad01_fp32.tflite --workspace ./output/ad01_demo
python3 main_quant.py \
  --model ./output/ad01_demo/model/ad01_fp32.onnx \
  --workspace ./output/ad01_demo/quant \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 1,32,32,3 \
  --slicer_enable \
  --peak_mem_elf 0.03125 \
  --peak_mem_heap 0.25
popd

mkdir -p kuiloong-mlir/model/ad01_demo_sliced
cp -r kuiloong-quant/output/ad01_demo/quant/onnx_output/* kuiloong-mlir/model/ad01_demo_sliced/

pushd kuiloong-mlir
bash compile_batch.sh model/ad01_demo_sliced/ ad01_demo 10_modeltest
popd

pushd kuiloong-NN/test/software/lkssfull
bash my_testcase.sh lkssfull 10_modeltest
popd

bash scripts/sim/run_pp.sh case 10_modeltest
```

执行完成后，优先查看以下结果：

1. kuiloong-sim/log/10_modeltest/gcc_backend.log
2. kuiloong-sim/log/10_modeltest/memory_allocation_plot.png

## 6. 推荐阅读顺序（快速上手）

1. 根文档：工具链运行手册.md
2. 量化：kuiloong-quant/readme.md + main_quant.py
3. 编译：kuiloong-mlir/readme.md + compile_batch.sh + src/kuiloong.cpp
4. 后端：kuiloong-NN/test/software/runtime/Makefile 与 lkssfull/Makefile
5. 仿真：kuiloong-sim/main_config_pp.py + scripts/sim/run_pp.sh
6. 自动化：scripts/testmodel/testbestr2.py 与 scripts/generate/benchCompile.sh
