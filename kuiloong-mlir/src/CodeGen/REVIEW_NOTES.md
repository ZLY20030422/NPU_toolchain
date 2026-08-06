# CodeGen 说明

本文档描述 `src/CodeGen` 当前承担的职责、输入输出、推荐入口，以及仍然保留但不推荐使用的旧接口。

## 当前定位

`src/CodeGen` 负责在 slice 已经由 ONNX 前端转换成 KuiLoong DSL 之后，生成 batch/DAG 推理所需的 C++ glue code 和链接脚本。

当前 batch 构建的主入口是：

```bash
bash compile_batch.sh <model_path> <case_name> [NN_CASE] [legacy|fix]
```

`compile_batch.sh` 已统一使用 DAG 模式。即使模型拓扑是线性的，也需要用 `slice_order.toml` 表达成单链 DAG。

## Batch 输入

一个 batch 模型目录通常包含：

- `*.onnx`：每个 slice 的 ONNX 输入。
- `slice_order.toml` 或等价 `.toml`：全局 DAG 拓扑。

运行 `compile_batch.sh` 后，`test/<case>/` 中会生成：

- `sliceN.py`：由 `src/Onnxgraph/extra.py` 从 ONNX 生成的 KuiLoong DSL。
- `main_sliceN_graph_io.json`：每个 slice 的函数名、输入输出 tensor 名和 shape。
- `sliceN.ll`：由 `build/kuiloong -emit=llvm` 生成。
- `sliceN.o`：由 clang 编译为 riscv32 object，并将 `.rodata` 改名为 `.sliceN.rodata`。

## DAG 模型信息分层

CodeGen 生成主图时同时依赖三层信息：

```text
slice_order.toml       = 全局 DAG 拓扑
*_graph_io.json        = 每个 slice 的边界接口和 shape
sliceN.py              = 每个 slice 内部的算子调用和常量
```

### `slice_order.toml`

描述模型级拓扑，不包含具体算子和权重。

常用字段：

- `slice_order`：slice 节点列表。
- `slice_inputs`：模型级外部输入逻辑名。
- `slice_outputs`：模型级最终输出标记。
- `[slice_dependency]`：slice 之间的依赖关系。
- `parallel_groups`：并行分组元信息；当前核心生成主要依赖 `slice_order`、`slice_dependency`、`slice_inputs`。

当前主图返回值主要由没有后继的 exit node 决定。

### `*_graph_io.json`

描述单个 slice 的函数接口。

包含：

- `function`：函数名，例如 `main_slice1`。
- `inputs`：输入 tensor 名称和 shape。
- `outputs`：输出 tensor 名称和 shape。

这些信息用于生成函数声明、`main_graph` 调用参数、输入 malloc 大小、中间 tensor 生命周期和 concat buffer 大小。

### `sliceN.py`

描述单个 slice 内部的真实计算。

包含：

- `def main_sliceN(...)` 函数签名。
- `Kui_*` 算子调用。
- 权重、bias、scale 等常量数组。
- return tensor。

CodeGen 会读取 `sliceN.py` 来辅助判断函数参数名、`Kui_Concat` streaming concat、输入是否只读、是否会内部释放，以及部分 Conv 是否可复用输入 buffer。

## 推荐生成入口

batch 入口统一走 `compile_batch.sh`，内部调用：

```bash
python3 src/CodeGen/generate_batch.py --dag -a "$DAG_TOML" -o "$CASE_DIR"
```

不推荐在 batch 流程里手动调用 `generate_batch.py -s ...`。该接口属于旧线性 batch 兼容路径。

## `generate_batch.py`

`generate_batch.py` 是 batch/DAG 主图生成脚本。

当前推荐用法：

```bash
python3 src/CodeGen/generate_batch.py \
  --dag \
  -a model/<case>/slice_order.toml \
  -o test/<case>
```

主要流程：

1. `DAGAnalyzer` 解析 toml，得到 `dag_nodes`。
2. `DAGBatchCodeGenerator` 加载每个节点对应的 `*_graph_io.json` 和 `sliceN.py`。
3. 准备模板上下文，包括 entry/exit、输入大小、调用参数、生命周期动作、streaming concat 和内存 profile。
4. 渲染并写出四个主图产物。

输出文件：

- `kuiloong.hpp`
- `main_graph.cpp`
- `main.cpp`
- `model_inference.lds`

### 旧线性接口

`generate_batch.py` 当前仍保留旧线性 CLI：

```bash
python3 src/CodeGen/generate_batch.py -s <slice_dir> -o <output_dir> -p "*_graph_io.json"
```

这条路径会读取一组 `graph_io.json`，按文件排序构造一条链式 DAG，然后仍交给 `DAGBatchCodeGenerator` 生成主图。

该接口目前不再由 `compile_batch.sh` 调用。若继续收敛接口，可清理：

- `_linear_slices_to_dag_info`
- `code_gen_onnx`
- `SliceAnalyzer` 在 `generate_batch.py` 中的 import
- `-s/--slice-dir`
- `-p/--slice-pattern`
- 不带 `--dag` 时进入线性分支的 CLI 逻辑

## `generate_main.py`

`generate_main.py` 是单文件/单模型路径使用的代码生成脚本。

当前 batch 流程不会再通过 `generate_main.py` 进入线性模式。`compile_file.sh` 仍会调用它生成单文件 demo 的 `kuiloong.hpp` 和 `main.cpp`。

## `generator.py`

`generator.py` 包含主要模板和生成器实现：

- `BatchCodeGenerator`：历史 batch 生成器和通用内存 profile 定义。
- `DAGBatchCodeGenerator`：当前 DAG 主图生成器。

当前模板仍以内嵌 Jinja2 字符串形式存在，而不是外部 `.j2` 文件。

主要 DAG 模板：

- `KUILOONG_HPP_DAG_TEMPLATE`
- `MAIN_GRAPH_CPP_DAG_TEMPLATE`
- `MAIN_CPP_DAG_TEMPLATE`
- `LDS_TEMPLATE`

## 运行时产物含义

### `kuiloong.hpp`

声明所有 `main_sliceN(...)` 函数和总入口 `main_graph(...)`。

### `main_graph.cpp`

实现 DAG 执行调度。

每个普通 slice 执行前会调用：

```cpp
slice_weights_init(
    (uint32_t)(uintptr_t)__sliceN_lma_start,
    (uint32_t)(uintptr_t)__sliceN_vma_start,
    (uint32_t)(uintptr_t)__sliceN_size
);
```

这些符号由 `model_inference.lds` 定义，用于把当前 slice 的权重 rodata 加载到 ping/pong overlay 区。

### `main.cpp`

实现程序入口：

- `system_init()`
- common data DMA copy
- `malloc_initial()`
- 输入 buffer 分配
- 调用 `main_graph()`
- 释放输出

### `model_inference.lds`

定义运行时内存布局：

- `.text` / ROM
- common `.rodata`、`.data`、`.bss`
- heap / stack
- 奇偶 slice 的 `.sliceN.rodata` overlay 到 `ram_a` / `ram_b`
- `__sliceN_lma_start`
- `__sliceN_vma_start`
- `__sliceN_size`

## 内存 Profile

`generator.py` 中定义了两个 profile：

- `legacy`
- `fix`

`compile_batch.sh` 通过环境变量设置：

```bash
export KUILOONG_MEM_PROFILE=legacy
# or
export KUILOONG_MEM_PROFILE=fix
```

内存 profile 不改变模型语义，只影响 `model_inference.lds` 中 ROM、common RAM、ping/pong 权重区、heap 和 stack 的布局。

当前 `fix` profile 对应 lkssfull ABCD 视野：

```text
0x20008000 - 0x20028000 = 128KB

A = 0
B = 3
C = 10
D = 13
last = 16

A-B      24KB  指令区
B-C      56KB  common rodata + heap + stack
C-D      24KB  ping 权重区
D-last   24KB  pong 权重区
```

## 模板实现约定

当前使用内嵌 Jinja2 模板，是为了让生成逻辑和字符串拼接解耦，同时避免维护额外模板文件。

适合当前规模的约定：

- 模板集中在 `generator.py`。
- 模板上下文由 `_prepare_dag_context()` 构造。
- 复杂判断尽量放在 Python 侧准备好字段，模板只做渲染。
- 新增生成字段时优先检查 `dag_nodes` 上是否已有合适的结构。

如果模板数量继续增加，可以再迁移到外部 `.j2` 文件。

## Review 重点

- `slice_order.toml` 中 entry/merge/exit 是否和预期拓扑一致。
- `*_graph_io.json` 的 function 名、输入输出数量和 shape 是否与 `sliceN.py` 对齐。
- `main_graph.cpp` 的生命周期动作是否会提前 free 被后继仍需使用的 buffer。
- streaming concat 是否只在安全的 producer/consumer 结构下启用。
- `model_inference.lds` 中 `.sliceN.rodata` 的 overlay 大小是否满足当前模型权重。
- `legacy/fix` profile 是否和目标硬件 ABCD 配置一致。
