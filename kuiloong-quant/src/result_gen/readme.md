# result_gen.py: 软件侧ONNX推理结果生成与比对脚本
Ver 1.4, Updated 2026/05/08

### 分为三种情况：1、查看指定onnx中存在的算子；2、指定onnx与算子，输出推理后的txt/hex结果及配置文件(.toml)；3、向脚本输入和第2步中同名的txt或hex，脚本将自动比较两个文件的数值差别。

### 若想查看指定onnx中存在的算子，需要给定的参数包括：
- --input example_input.onnx
，输入的onnx模型文件的路径。若想要使用Quant脚本生成的onnx来进行结果生成时，务必使用对应输出文件夹下的sw_final.onnx作为输入。
- --list_types
，列出该onnx中所有的算子类型

### 若想输出指定算子在推理后的结果，需要给定的参数包括：
- --input example_input.onnx
，输入的onnx模型文件的路径。若想要使用Quant脚本生成的onnx来进行结果生成时，务必使用对应输出文件夹下的sw_final.onnx作为输入。
- --out_dir example_output_dir/
，最终输出txt+toml文件夹 和 hex+toml文件夹的路径。
- --input_shape 1,3,32,32（可选）
，输入形状，请务必与量化时给定的形状保持一致。若不给定，则按照onnx的input自动判断。
- --save_input example.txt（可选，但不能与--fix_input同时给定）
，将随机生成的输入特征图保存到本地的txt中。
- --fix_input example.txt（可选，但不能与--save_input同时给定）
，可以固定输入文件，不再按照input_shape随机生成首层的输入。
- --types
，想查看的算子类型，用逗号分隔，例如"--types Gemm,Conv,Clip"

### 若你用自定义量化过程得到输出文件，并想与完整onnx推理得到的同名文件对比（务必同名）：
- --out_dir example_output_dir/
，包含第2步中txt和hex文件夹的目录
- --compare_input_file aaa.txt
，输入的txt或hex文件
，例如第2步得到out_dir/hex/123.hex和out_dir/txt/123.txt，你可以任意给定123.hex或123.txt，脚本将自动对比数值差异

### 其他
- --verbose
，当指定--verbose时，所有调试信息都将打印
  

### 使用范例
## 仅查看当前onnx中的算子类型
- python3 src/result_gen/result_gen.py --input example_output_dir/sw_final.onnx --list_types
## 对输入onnx按指定的输入形状随机生成input.txt并送入onnx中推理，保存所有Conv节点的输入与输出文件，并将随机生成的input.txt保存到本地
- python3 src/result_gen/result_gen.py --input example_output_dir/sw_final.onnx --out_dir example_result_output_dir/ --types Conv --input_shape 1,3,32,32 --save_input example_input.txt
## 将指定的input.txt送入onnx中推理，保存所有Softmax节点的输入与输出文件
- python3 src/result_gen/result_gen.py --input example_output_dir/sw_final.onnx --out_dir example_result_output_dir/ --types Softmax --fix_input src/result_gen/example_fixed_input.txt
## 在指定的输出文件夹中对比名字同为"example_123.txt"的文件
- python3 src/result_gen/result_gen.py --out_dir example_result_output_dir/ --compare_input_file example_123.txt
---