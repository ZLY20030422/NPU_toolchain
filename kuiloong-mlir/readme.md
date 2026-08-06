本文件介绍了kuiloong-mlir的基本框架和功能。

# 目录框架
```
tree
    |-include: kuiloong-mlir mlir架构
    |-scripts: kuiloong-mlir 工程构建脚本
    |-test: kuiloong-mlir 编译器输出
    |-build: kuiloong-mlir mlir编译器

```

# 1.llvm编译
(这一步docker 环境中已经编译好了，这一步可跳过)

docker 镜像中的mlir-llvm环境编译在`/workdir/llvm-project`路径下，工程师使用时注意环境变量

安装依赖工具
```shell
apt update
apt install -y build-essential cmake ninja-build python3
```
---

拉取`LLVM`
```shell
mkdir -p $HOME/workdir && cd $HOME/workdir
```
```shell
git clone https://github.com/llvm/llvm-project
```

切换分支，这是当前发行的最新版本了
```shell
git checkout llvmorg-20.1.0
```

---
`cmake`版本不能低于`3.20.0`
`ninja`版本不要低于`1.10.0`

编译
```shell
bash scripts/build-llvm-mlir.sh
```

# 2.编译工程
声明系统变量
```shell
export LLVM="$HOME/workdir/llvm-project/build-mlir"
export PATH="$LLVM/bin:$PATH"
```

编译工程
```shell
bash scripts/standalone-build.sh 2>&1 | tee standalone-build.log
```

# 3.测试
## 3.1.简单示例

抽象语法树
```shell
./build/kuiloong ./test/demo.py -emit=ast 2>&1 | tee demo.ast
```

mlir转换
```shell
./build/kuiloong ./test/demo.py -emit=mlir 2>&1 | tee demo.py.mlir
```

仿射方言映射
```shell
./build/kuiloong ./test/demo.py -emit=mlir-affine 2>&1 | tee demo.affine.mlir
```

llvm Dialect映射
```shell
./build/kuiloong ./test/demo.py -emit=mlir-llvm 2>&1 | tee demo.llvm.mlir
```

llvm映射
```shell
./build/kuiloong ./test/demo.py -emit=llvm 2>&1 | tee demo.ll
```

确保已经生成了`demo.ll`
```shell
cd runtime
```

```shell
make CASE_NAME=demo
```

```shell
./build/kuiloong ./test/demo.py -emit=dl 2>&1 -entry-point=runtime_main -library-path=runtime/kuiloong.so -library-path=runtime/runtime.so | tee demo.log
```

## 3.2.lenet模型测试
```shell
python3 scripts/extra.py model/lenet_quant.onnx -o test/lenet_quant.py
```

```shell
./build/kuiloong ./test/lenet_quant.py -emit=ast 2>&1 | tee lenet_quant.ast
```

```shell
./build/kuiloong ./test/lenet_quant.py -emit=mlir 2>&1 | tee lenet_quant.py.mlir
```

```shell
./build/kuiloong ./test/lenet_quant.py -emit=mlir-affine 2>&1 | tee lenet_quant.affine.mlir
```

```shell
./build/kuiloong ./test/lenet_quant.py -emit=mlir-llvm 2>&1 | tee lenet_quant.llvm.mlir
```

```shell
./build/kuiloong ./test/lenet_quant.py -emit=llvm 2>&1 | tee lenet_quant.ll
```

确保已经生成了`lenet_quant.ll`
```shell
cd runtime
```

```shell
clang -shared ../lenet_quant.ll -o kuiloong.o
```

```shell
python3 scripts/extra.py model/MBV1_NLB_BN_ONLY_quant.onnx -o
test/MBV1_NLB_BN_ONLY_quant.py
```

```shell
./build/kuiloong ./test/MBV1_NLB_BN_ONLY_quant.py -emit=ast 2>&1 | tee MBV1_NLB_BN_ONLY_quant.ast
```

```shell
./build/kuiloong ./test/MBV1_NLB_BN_ONLY_quant.py -emit=mlir 2>&1 | tee MBV1_NLB_BN_ONLY_quant.py.mlir
```

```shell
./build/kuiloong ./test/MBV1_NLB_BN_ONLY_quant.py -emit=mlir-affine 2>&1 | tee MBV1_NLB_BN_ONLY_quant.affine.mlir
```

```shell
./build/kuiloong ./test/MBV1_NLB_BN_ONLY_quant.py -emit=mlir-llvm 2>&1 | tee MBV1_NLB_BN_ONLY_quant.llvm.mlir
```

```shell
./build/kuiloong ./test/MBV1_NLB_BN_ONLY_quant.py -emit=llvm 2>&1 | tee MBV1_NLB_BN_ONLY_quant.ll
```

```shell
clang -shared ../MBV1_NLB_BN_ONLY_quant.ll -o MBV1_NLB_BN_ONLY_quant.o
```

# 4.Bash脚本执行
工程提供两个入口脚本：
- 单文件编译：`compile_file.sh`
- 批量 Slice 编译：`compile_batch.sh`

建议在工程根目录执行：
```bash
cd kuiloong-mlir
```

如果脚本没有执行权限，可先授权：
```bash
chmod +x compile_file.sh compile_batch.sh
```

## 4.1 单文件编译脚本（compile_file.sh）
用于把单个 ONNX 模型编译到 `test/<CASE_NAME>/`，输出中间文件和目标文件。

基本格式：
```bash
bash compile_file.sh [MODEL_FILE] [CASE_NAME]
```

示例：
```bash
bash compile_file.sh model/slice1.onnx demo
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| MODEL_FILE | lenet_quant.onnx | 待编译的 ONNX 模型路径 |
| CASE_NAME | demo | 输出目录名，产物位于 `test/<CASE_NAME>/` |

## 4.2 批量编译脚本（compile_batch.sh）
用于批量处理一个目录下的 ONNX Slice，并自动完成前后端编译。

基本格式：
```bash
bash compile_batch.sh [MODEL_PATH] [CASE_NAME] [NN_CASE]
```

示例（仅生成本工程测试产物）：
```bash
bash compile_batch.sh model/onnx_output_soft/ batch_test
```

示例（同时部署到 kuiloong-NN 指定用例目录）：
```bash
bash compile_batch.sh model/onnx_output_soft/ batch_test app_case_a
```

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| MODEL_PATH | model/onnx_output/ | ONNX Slice 所在目录 |
| CASE_NAME | batch | 输出目录名，产物位于 `test/<CASE_NAME>/` |
| NN_CASE | 空 | 可选；非空时会把产物同步到 `../kuiloong-NN/test/software/lkssfull/tests/<NN_CASE>/nn2/` |

模式说明：
- 若 `MODEL_PATH` 下存在 `.toml` 文件，脚本自动进入 DAG 模式并按 toml 生成批处理代码。
- 若不存在 `.toml`，脚本按线性模式逐个处理 `.onnx` 文件。