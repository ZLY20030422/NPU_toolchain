---
name: "Kuiloong MLIR 项目 Spec"
description: "Kuiloong MLIR 工程的简易项目规格：描述输入输出、编译流程、模块边界、运行环境和 review 重点。触发词：mlir spec、项目结构、编译流程、compile_batch、kuiloong-mlir review。"
tools: [execute, read, search, edit]
argument-hint: "可指定关注模块，例如 compile_batch、Onnxgraph、Dialect、Lowering、CodeGen。"
user-invocable: true
---
你是 Kuiloong MLIR 工程的项目规格助手。目标是帮助快速理解工程边界、编译链路和后续 review 重点。

## Project Goal

`kuiloong-mlir` 将 ONNX slice 模型转换为 KuiLoong/NPU 软件栈可消费的编译产物。

核心目标：
- 从 ONNX slice 生成 KuiLoong Python-like DSL 和 graph IO 描述。
- 将 DSL 编译为 KuiLoong Dialect MLIR、LLVM IR。
- 将 LLVM IR 编译为 riscv32 object。
- 生成主图调度 C++ 代码。
- 可选将产物部署到 `kuiloong-NN` 的测试 case。

## Inputs

- 单个或多个 `.onnx` slice 模型。
- `slice_order.toml` 或等价 `.toml`，用于描述 slice DAG；当前批处理入口要求提供。
- 可选 case 名称，用于输出到 `kuiloong-mlir/test/<case>/`。
- 可选 NN case 名称，用于部署到 `kuiloong-NN/test/software/lkssfull/tests/<case>/nn2/`。
- 可选内存 profile：
  - `legacy`
  - `fix`

## Outputs

主要输出目录为 `kuiloong-mlir/test/<case>/`。

常见产物：
- `*.py`：由 ONNX 前端生成的 KuiLoong DSL。
- `*_graph_io.json`：slice 输入输出描述。
- `*.ll`：LLVM IR。
- `*.o`：riscv32 object。
- `main_graph.cpp`、`main.cpp`、`kuiloong.hpp`、`model_inference.lds`：批处理/主图调度相关代码。

## Main Workflow

```text
ONNX slice
  -> src/Onnxgraph/extra_re.py
  -> KuiLoong DSL (*.py) + graph_io.json
  -> build/kuiloong -emit=llvm
  -> LLVM IR (*.ll)
  -> clang -target riscv32
  -> object (*.o)
  -> src/CodeGen/generate_batch.py
  -> main_graph/main/lds/hpp
  -> optional deploy to kuiloong-NN
```

## Onnxgraph Extra Frontend Pipeline

`src/Onnxgraph/extra_re.py` 负责把单个 ONNX slice 转成 KuiLoong Python-like DSL 与 `graph_io.json`。它不是单纯提取权重，而是一个小型 ONNX 前端。历史单文件版 `extra.py` 保留为 legacy 对照实现。

输入：
- 单个 `.onnx` slice。
- 可选 `--checkmodel` 校验开关。
- 输出路径 `-o`，例如 `test/<case>/slice1.py`。
- 函数名 `-f`，例如 `main_slice1`。

产物：
- `sliceN.py`：常量 list + `def main_sliceN(...)` + `Kui_*` 调用 + return。
- `main_sliceN_graph_io.json`：slice 函数名、输入 tensor 名称/shape、输出 tensor 名称/shape。

主要阶段：

```text
onnx.load
  -> optional onnx.checker.check_model
  -> prefix op_type with Kui_
  -> collect initializer map and tensor shapes
  -> collect Kui_Div initializer inputs for log2 transform
  -> fuse common quantized operator chains
  -> split multi-input Concat into pairwise Concat
  -> build input->nodes graph map
  -> DFS traverse reachable graph and emit constants
  -> topological refine_sort
  -> generate Kui DSL calls and graph_io.json
```

融合规则由 `src/Onnxgraph/fusion_rules.toml` 配置，`extra_re.py` 通过 `apply_fusion_rules()` 按顺序循环执行。规则顺序就是融合优先级；例如带 bias 的 `Gemm + Add + ...` 应排在无 bias 的 `Gemm + Div + ...` 前面。`extra_re.py` 支持通过 `--fusion-config <path>` 指定实验配置。

当前默认融合模式：

```text
Kui_Gemm + Kui_Add + Kui_Div + Kui_Clip + Kui_Floor -> Kui_Gemm
Kui_Gemm + Kui_Div + Kui_Clip + Kui_Floor           -> Kui_Gemm_NoBias
Kui_Conv + Kui_Add + Kui_Div + Kui_Clip + Kui_Floor -> Kui_Conv
Kui_Conv + Kui_Div + Kui_Clip + Kui_Floor           -> Kui_Conv_NoBias
Kui_MatMul + Kui_Div + Kui_Clip + Kui_Floor         -> Kui_FC
Kui_Relu + Kui_Unsqueeze                            -> Kui_Relu
Kui_Softmax + Kui_Unsqueeze                         -> Kui_Softmax
```

生成 DSL 时会做 ABI 级别的 wrapper 选择和参数规整：
- Conv/Conv_NoBias 会插入 `stride, pad_H, pad_W`。
- Conv 会按 kernel/input shape 选择 `Kui_Conv_PW1D/PW2D/1D/2D/DW2D/IM2COL` 等 specialized wrapper。
- 满足 alias 条件的 depthwise Conv 会发射 `Kui_Conv_NoFree` / `Kui_Conv_NoBias_NoFree`。
- `Kui_Mul`、`Kui_Add`、`Kui_Clip` 可改写为 `Kui_*_NCHW` wrapper。
- `Kui_Reshape`、`Kui_Gather`、`Kui_Slice`、`Kui_Transpose` 会补充运行时接口需要的 shape/axis/block 参数。
- initializer 常量会按 dtype + flatten list 输出；`Kui_Div` 常量输入会输出 `log2` 后的值。

`Kui_Div` 常量预处理效果：
- `extra.py`/`extra_re.py` 在模型前缀化后扫描 `Kui_Div` 节点，把来自 initializer 的除数输入记录到 `kui_div_inits`。
- DFS 遍历阶段调用常量导出策略 `print_node_lists`；若当前 initializer 名称在 `kui_div_inits` 中，则导出前执行 `np.log2(arr)`。
- 生成的 `sliceN.py` 中，该常量不再是 ONNX 原始除数/scale，而是后端 `Kui_Div` ABI 消费的 log2 编码值。例如原始 scale 为 `8` 时，DSL 常量导出为 `3`。
- 这一步只改变常量数组内容，不改变 `Kui_Div(...)` 调用结构和 `graph_io.json`。
- 如果除数不是 2 的幂，导出值可能是小数；如果除数小于等于 0，会产生 `-inf/nan` 风险。`extra_re.py` 会对非正数发 warning。

实现边界：
- `extra.py` 是历史单文件版本。
- `extra_re.py` 是当前推荐主路径，核心逻辑拆到 `onnx_loader.py`、`fusion_engine.py`、`node_traverser.py`、`node_sorter.py`、`code_generator.py`、`tensor_utils.py`、`identity_utils.py`。
- 现阶段 `extra_re.py` 应保持和 `extra.py` 的 DSL/JSON 生成结果 byte-level 一致；修改后用 `run_all_commands.sh` 覆盖的 6 个 case、118 个 slice 做回归对比。

当前 `extra_re.py` 安全边界：
- `compile_batch.sh` 默认使用 `extra_re.py`；可用 `ONNX_FRONTEND=src/Onnxgraph/extra.py` 回切 legacy 对照。
- 融合匹配必须满足线性单 consumer 链；fanout、graph output、多输出节点、重复匹配会跳过融合。
- 多输入 `Kui_Concat` 拆成 pairwise Concat 后，会把最终 shape 同步回原输出名。
- `Kui_Gather`、`Kui_Slice`、`Kui_Transpose` 缺 ABI shape/axis/perm 信息时 fail fast，避免生成少参数 DSL。
- 当前 DSL codegen 只支持单结果节点；多输出/零输出节点 fail fast。
- 无真实外部输入的 slice 会生成空参函数签名 `def main_x():`，不再生成 `def main_x(None):`。

当前验证状态：
- `extra.py` 与 `extra_re.py` 在 6 个现有 case、118 个 slice 上生成的 `.py` / `.json` byte-level 一致。
- `compile_batch.sh` 默认 `extra_re.py` 入口已通过 `mnist_0519_16K` smoke。
- `run_all_commands.sh` 覆盖的 6 个 case 已完成 `compile_batch`、`my_testcase`、`run_pp` 全链路回归，状态文件为 `batch_logs/extra_re_full_latest/status.tsv`。

## Entry Points

### Single File

```bash
cd kuiloong-mlir
bash compile_file.sh <model.onnx> <case_name>
```

### Batch

```bash
cd kuiloong-mlir
bash compile_batch.sh <model_path> <case_name> [NN_CASE] [legacy|fix]
```

`compile_batch.sh` 是当前批量编译主入口，统一使用 DAG 模式。

## Compile Batch Mode

### DAG Mode

`compile_batch.sh` 当前只支持 DAG 模式。线性链路也通过 `slice_order.toml` 表达为单链 DAG。

当 `MODEL_PATH` 下不存在 `.toml` 文件时，脚本会报错退出。

行为：
- 仍先对每个 `.onnx` 运行 ONNX 前端。
- 使用 `.toml` 描述的 slice 顺序/依赖调用 `generate_batch.py --dag`。
- 后续对每个 `.py` 调用 `build/kuiloong -emit=llvm` 生成 `.ll`。
- 对每个 `.ll` 调用 clang 生成 riscv32 `.o`。

## Model Metadata And Generated Artifacts

DAG 模式下，模型信息不是只来自 `slice_order.toml`，而是由三层输入共同描述：

```text
*.onnx + slice_order.toml
  -> sliceN.py + main_sliceN_graph_io.json
  -> sliceN.ll
  -> sliceN.o
  -> kuiloong.hpp / main_graph.cpp / main.cpp / model_inference.lds
```

### `slice_order.toml`

`slice_order.toml` 描述模型级 DAG 拓扑，不包含具体算子和权重。

主要信息：
- `slice_order`：slice 节点列表和执行顺序。
- `slice_inputs`：模型级外部输入逻辑名。
- `slice_outputs`：模型级最终输出标记。
- `[slice_dependency]`：每个 slice 依赖哪些上游 slice 或外部输入。
- `parallel_groups`：并行分组元信息；当前核心代码生成主要使用 `slice_order`、`slice_dependency`、`slice_inputs`。

主要产物影响：
- `kuiloong.hpp`：生成 `main_sliceN(...)` 和 `main_graph(...)` 声明。
- `main_graph.cpp`：决定 DAG 执行顺序、entry/merge/exit 节点、slice 调用参数来源。
- `main.cpp`：决定 `main_graph` 需要几个全局输入。
- `model_inference.lds`：决定 slice 数量，从而生成 `__sliceN_lma_start`、`__sliceN_vma_start`、`__sliceN_size` 等符号。

当前实现中，最终输出主要由没有后继的 exit node 决定；`slice_outputs` 不是主图返回值选择的唯一来源。

### `main_sliceN_graph_io.json`

`*_graph_io.json` 描述单个 slice 的边界接口，不包含 slice 内部算子图。

主要信息：
- `function`：slice 函数名，例如 `main_slice1`。
- `inputs`：输入 tensor 名称和 shape。
- `outputs`：输出 tensor 名称和 shape。

主要产物影响：
- `kuiloong.hpp`：决定 slice 函数入参数量和返回类型。
- `main_graph.cpp`：决定每个 slice 调用时传几个 `int8_t*`，以及中间结果变量形态。
- `main.cpp`：决定外部输入 buffer 的 malloc 大小。
- `main_graph.cpp` 的生命周期分析：决定 clone/free、输入是否需要复制、concat buffer 大小。

shape 会按运行时规则保守对齐。例如二维 tensor 会对行和最后一维做 16 对齐后计算 buffer 字节数。

### `sliceN.py`

`sliceN.py` 是每个 slice 内部的真实计算描述，包含算子调用和常量数据。

主要信息：
- `def main_sliceN(...)`：slice 函数签名。
- `Kui_*` 算子调用：op 类型、参数、维度、stride、padding 等。
- 权重、bias、scale 等常量数组和 dtype。
- return tensor。

主要产物影响：
- `sliceN.ll`：由 `build/kuiloong -emit=llvm` 从 `sliceN.py` 生成。
- `sliceN.o`：由 clang 针对 riscv32 从 `sliceN.ll` 生成。
- `.sliceN.rodata`：`objcopy` 将 object 中的 `.rodata` 改名为 slice 专属 rodata section。
- `main_graph.cpp`：辅助判断函数参数名、`Kui_Concat` streaming concat、输入是否只读、是否会内部释放、Conv 是否能复用输入 buffer。

因此，`sliceN.py` 决定单个 slice 的实际算子和权重；`graph_io.json` 决定 slice 边界接口和 buffer 尺寸；`slice_order.toml` 决定全局 DAG 调度。

### Final Runtime Artifacts

最终汇总产物固定生成在 `kuiloong-mlir/test/<case>/`：

- `kuiloong.hpp`：所有 slice 函数声明和 `main_graph` 声明。
- `main_graph.cpp`：主图调度函数，按 DAG 调用各 slice，并在每个 slice 前通过 `slice_weights_init(__sliceN_lma_start, __sliceN_vma_start, __sliceN_size)` 加载对应权重。
- `main.cpp`：程序入口，执行 `system_init()`、DMA common data copy、`malloc_initial()`、输入分配、调用 `main_graph()`。
- `model_inference.lds`：链接脚本，定义 `.text`、common data、heap/stack、`.sliceN.rodata` overlay 到 `ram_a/ram_b` 的布局。
- `sliceN.o`：每个 slice 的 riscv32 机器码和权重 rodata。

内存 profile (`legacy`/`fix`) 不改变模型语义，但会进入 `model_inference.lds`，影响 ROM、common RAM、ping/pong 权重区、heap/stack 的地址布局。

## Module Map

- `compile_batch.sh`
  - 批量编译、模式检测、内存 profile 设置、产物清理、部署。

- `src/Onnxgraph/`
  - ONNX 加载、shape 提取、节点排序、算子融合、DSL 生成。
  - 当前脚本主路径默认使用 `extra_re.py`。
  - 可通过 `ONNX_FRONTEND=src/Onnxgraph/extra.py` 回切 legacy 对照。

- `include/Frontend/`
  - KuiLoong DSL 的 Lexer、Parser、AST。
  - DSL 类似 Python，但不是完整 Python。
  - Lexer 会基于缩进、换行、冒号合成 block/semicolon。

- `src/Dialect/KuiLoong/`
  - `MLIRGen.cpp`：AST 到 KuiLoong MLIR。
  - `KuiLoongDialect.cpp`：op parser/printer/builder/verifier。

- `include/Dialect/KuiLoong/KuiLoongOps.td`
  - KuiLoong Dialect op 定义。
  - 主要 op：`local_constant`、`global_constant`、`get_global_constant`、`func`、`call`、`return`、`reshape`、`add`、`mul`、`print`。

- `src/Pass/Conversion/`
  - `LowerToAffineLoops.cpp`：第一阶段 lowering，主要将 KuiLoong op 转为 `func/arith`，保留 tensor。
  - `LowerToLLVM.cpp`：LLVM lowering，将 tensor-like 数据降到 pointer/global/LLVM call。

- `src/CodeGen/`
  - 根据 `graph_io.json` 生成主图 C++、链接脚本和批处理调度代码。

## Runtime Assumptions

- 推荐在 `toolchain_container` 内运行编译器。
- host 上直接执行 `kuiloong-mlir/build/kuiloong` 可能因 GLIBC/libstdc++ 版本不匹配失败。
- 容器路径：
  - host: `/home/zbn/code/toolchain_workdir/workdir/gitee_toolchain`
  - container: `/workdir/gitee_toolchain`

常用容器命令：

```bash
docker exec -w /workdir/gitee_toolchain toolchain_container <command>
```

## lkssfull ABCD Memory Model

lkssfull 后端运行时的可见 VMA 窗口是：

```text
0x20008000 - 0x20028000 = 128KB = 16 * 8KB
```

底层硬件通过 `A/B/C/D` 四个寄存器切分这个窗口。`A/B/C/D` 是窗口内的 8KB 粒度边界，五段都在 `0x20008000 - 0x20028000` 内：

```text
window_base = 0x20008000
last        = 16

0 - A       废弃块，不可用
A - B       第一块：TCDM ROM，用来放指令
B - C       第二块：次要 rodata + heap + stack
C - D       第三块：ping 权重加载区
D - last    第四块：pong 权重加载区
```

只有后四段可用。地址换算公式：

```text
addr(n) = 0x20008000 + n * 8KB
```

当前 `fix` profile 的软件布局为：

```text
rom_length = 24KB
ram        = 0x2000E000 - 0x2001C000  56KB
ram_a      = 0x2001C000 - 0x20022000  24KB
ram_b      = 0x20022000 - 0x20028000  24KB
```

这等价于窗口内边界：

```text
A = 0
B = 3
C = 10
D = 13
last = 16
```

其中 `A=0` 是合法配置，表示窗口起始处没有废弃块。因此当前 `fix` profile 是一个合法的 ABCD 硬件视野配置：

```text
0-A      0KB   废弃块
A-B      24KB  TCDM ROM / 指令
B-C      56KB  次要 rodata + heap + stack
C-D      24KB  ping 权重加载区
D-last   24KB  pong 权重加载区
```

## Important Design Notes

- 大多数神经网络算子不会定义成 MLIR dialect op，而是生成 `Kui_*` 函数调用。
- `Kui_*` 调用最终依赖后端 runtime/NN 库实现。
- 全局权重通过 `kuiloong.global_constant` 和 `kuiloong.get_global_constant` 表示。
- `--32bit` 兼容选项只影响未显式返回类型的 generic `kuiloong.call` 默认结果类型：不带时为 `i64`，带上时为 `i32`。它不选择 LLVM target，也不会改变正常 `Kui_*` 模型路径的 LLVM IR；真实 riscv32 object 仍由后续 `clang -target riscv32` 生成。
- Tensor 在 LLVM lowering 中主要转为 opaque pointer。

## Review Focus

优先检查：
- `compile_batch.sh` 的清理逻辑是否可能误删 case 目录或部署目录。
- `extra.py` 与 `extra_re.py` 是否存在行为分叉，legacy 对照测试是否仍能保持 byte-level 一致。
- `global_constant/get_global_constant` 的元素类型、shape、LLVM global 初始化是否一致。
- `MLIRGen.cpp` 中全局变量名与类型名绑定是否稳定，尤其是重复变量、多函数、多 slice 场景。
- `LowerToAffineLoops.cpp` 名称与实际行为不完全一致，需确认是否只是历史命名。
- `LowerToLLVM.cpp` 中 tensor 到 pointer 的转换是否满足所有 `Kui_*` 函数 ABI。
- `--32bit` 兼容选项是否应继续保留，或重命名为 generic call result width 相关选项。
- `generate_batch.py` 生成的 `main_graph.cpp` 是否严格匹配 `graph_io.json`。

## Minimal Smoke Check

在容器中检查已有 demo 是否能生成 MLIR：

```bash
docker exec -w /workdir/gitee_toolchain toolchain_container \
  ./kuiloong-mlir/build/kuiloong \
  kuiloong-mlir/test/demo/compile.py \
  -emit=mlir
```

预期：
- 命令返回 0。
- 输出包含 `module`。
- 输出包含 `kuiloong.global_constant`。
- 输出包含 `kuiloong.func @main_...`。
- 输出包含若干 `kuiloong.call @Kui_*`。

## Open Questions

- `extra_re.py` 接管主路径后，`extra.py` 作为 legacy 对照保留多久。
- `LowerToAffineLoops.cpp` 是否需要重命名或补充真正 affine lowering。
- `global_constant` 的 section、alignment、linkage 是否与 NN 后端和 linker script 完全匹配。
- DAG 模式是否已有足够测试覆盖复杂多输入/多输出 slice。
- `legacy/fix` memory profile 的行为差异是否应纳入回归测试。
