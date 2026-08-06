(quant项目最新文档)

# main_convert.py: 模型格式转换
Ver 1.5, Updated 2026/03/12
## 输入参数:

- --model: 输入模型文件路径，支持 .tflite、.pt、.pth 的格式
- --workspace: 输出目录路径，默认为 output

## 输出信息

- 转换后的 ONNX 模型保存在 {workspace}/model/ 目录下
TFLite 和 PyTorch 模型会自动转换并优化（使用 onnxsim）

## 使用范例

- TFLite 转 ONNX: python convert_run.py --model ./model/model.tflite --workspace ./output
- PyTorch 转 ONNX: python convert_run.py --model ./model/model.pt --workspace ./output

## 注意
- 强烈建议使用者提供原生的ONNX文件，这通常在模型训练完的导出阶段可以实现。因为TFlite转换可能会引入许多不必要的节点，TF2ONNX工具无法完全解决此类问题，这会影响模型的推理效率。同时，也建议使用者在这一阶段就确定好[需要用于硬件推理加速的部分]，完整的模型通常包含许多不属于硬件推理加速的算子，例如输入的预处理、后处理等，在条件允许时可以提前裁剪[输入模型]，抑或在main_quant中指定[模型输入节点]。
- pt或者pth文件通常会出现static_tensor的格式，这种文件是不能直接被转换的，因为模型文件中并不会出现模型计算图结构信息。
- 如果遇到，请在model/统计目录下加入model.py的构造文件，以便工具能够接收模型信息。

# main_quant.py: ONNX模型优化、量化与切分工具
**版本** 1.5  
**更新日期** 2026-03-12
---

### 简要说明
该脚本用于将浮点 ONNX 模型进行量化，并按需执行自适应切片、针对硬件的 padding 适配。运行结束后，将输出：1、用于硬件编译的ONNX切片组+切片运行配置TOML文件；2、用于检验量化效果和结果生成/对比的ONNX文件。

---

### 输入参数
- **`--model` 必需**  
  输入的 ONNX 模型文件路径。

- **`--workspace` 可选 默认 `./workspace`**  
  存放所有中间文件与最终输出的工作目录。

- **`--input_scale` 必需**  
  输入缩放系数（整数）。

- **`--overwrite_input_shape` 可选 需与 `--input_shape` 配合**
  启用"覆写输入形状"功能。若模型的输入不带形状 或 带动态维度 或 不是目标形状，则务必启用该功能，否则在内存有限制时的切片将受影响。若模型已具备正确的输入形状，可不启用该功能。启用时必须同时提供 `--input_shape`。

- **`--input_shape` 可选**  
  模型输入形状，按英文逗号分隔。例如输入为 `8x396`，请写 `--input_shape 8,396`。

- **`--start_enable` 可选**
  启用针对ONNX的裁剪功能。启用时必须同时提供 `--start_node`。

- **`--start_node` 可选 需与 `--start_enable` 配合**  
  起始节点名（请输入带前后双引号的字符串），表示从该节点开始裁剪到所有输出。

- **`--slicer_enable` 可选**  
  启用 ONNX 切片步骤。启用时必须提供 `--peak_mem_elf` 和 `--peak_mem_heap`。

- **`--peak_mem_elf` 可选 需与 `--slicer_enable` 配合**  
  指定ELF段 (权重、指令等) 的目标峰值内存，单位为MB。

- **`--peak_mem_heap` 可选 需与 `--slicer_enable` 配合**  
  指定HEAP段 (输入/中间结果/输出特征图等) 的目标峰值内存，单位为MB。  

- **`--padder_enable` 可选**  
  启用针对硬件的部分算子的形状补齐操作，用于适配硬件最小计算维度。

- **`--verbose` 可选**  
  启用后将打印详细的全流程信息。

---

### 输出说明
- **输出位置**：所有输出文件均位于 `--workspace` 指定的目录下。  
- **硬件编译所需 ONNX**：位于 `workspace/onnx_output`（可能是 [完整 ONNX] 或 [切片后的 ONNX + 执行配置TOML文件]）。 
- **软件推理所需 ONNX**：位于 `workspace/sw_final.onnx` 
- 其余文件为中间产物，便于调试与复现。

---

### 使用示例
#### 务必将所有文件或路径按照您实际的命名更改，example仅为示例
1. **单头输入，不执行 起始节点裁剪、输入形状覆写、切片、形状补齐**
```bash
python ./main_quant.py \
  --model ./example_onnx.onnx \
  --workspace ./example_output/ \
  --input_scale 16
```

2. **单头输入 执行 切片、输入形状覆写，不执行 形状补齐**
```bash
python ./main_quant.py \
  --model ./example_onnx.onnx \
  --workspace ./example_output/ \
  --input_scale 16 \
  --overwrite_input_shape \
  --input_shape 8,396 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.25
```

3. **多头输入 执行 指定起始节点、输入形状覆写、切片、形状补齐**
```bash
python ./main_quant.py \
  --model ./example_onnx.onnx \
  --workspace ./example_output/ \
  --input_scale 16 \
  --starter_enable \
  --start_node "example_starting_node" \
  --overwrite_input_shape \
  --input_shape 8,396 \
  --slicer_enable \
  --peak_mem_elf 0.25 \
  --peak_mem_heap 0.25
```

注意：指定起始点、确定输入形状维度需要严格的人工意见，请参考netron可视化工具下的模型静态图，例子中的节点名为"model_MatMul_152"，其输入为二维（8x64），若要覆写，请保证维度匹配，例如覆写为"8,32"。
![alt text](config/onnx_node_info.png)

# result_gen.py: 对比结果生成
Ver 1.3, Updated 2026/03/12

### 输入参数:
- --input
，输入的onnx模型文件的路径。若想要使用Quant-Run脚本生成的onnx来进行结果生成时，务必使用对应输出文件夹下的sw_final.onnx作为输入。
- --out_dir
，最终输出txt+toml文件夹 和 hex+toml文件夹的路径。
- --input shape
，输入形状，请务必与量化时给定的形状保持一致。
- 可选参数：conv, gemm, relu, add, all
, 前四个参数可自由组合，例如--conv --relu，这意味着将对conv层和relu层生成输入/输出数据、层内参数和配置信息。当指定--all时，所有类型的层都将输出。
- 可选参数2：verbose
，当指定--verbose时，所有调试信息都将打印。
- 可选参数3：--fix_input
，可以固定输入文件，不再按照input shape随机生成首层的输入。
  

### 使用范例
-  python .\src\result_gen\result_gen.py --input .\output\quant_slice\final_for_result.onnx --out_dir .\output\txt_hex_output --input_shape 8 396 --all --verbose 
-  python .\src\result_gen\result_gen.py --input .\output\quant_slice\final_for_result.onnx --out_dir .\output\mmoe_v2_fixed --input_shape 8 396 --all --verbose --fix_input .\src\result_gen\fixed_input.txt
---