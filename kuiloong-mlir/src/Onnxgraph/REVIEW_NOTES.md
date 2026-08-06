# Onnxgraph Review Notes

本文档记录 `src/Onnxgraph` 当前 review 结论和待确认风险点。

## Current Entry

当前 batch 流程通过 `compile_batch.sh` 调用：

```bash
python3 "$ONNX_FRONTEND" -i "$file" -o "$output_file" -f main_$model_fix
```

其中 `ONNX_FRONTEND` 默认是 `src/Onnxgraph/extra_re.py`；需要 legacy 对照时可显式设置 `ONNX_FRONTEND=src/Onnxgraph/extra.py`。

Onnxgraph 前端对每个 slice 生成：

```text
sliceN.onnx
  -> test/<case>/sliceN.py
  -> test/<case>/main_sliceN_graph_io.json
```

因此 Onnxgraph 前端不只是参数提取脚本，也承担了 ONNX slice 到 KuiLoong DSL 的前端转换、算子融合、shape 参数生成和 graph_io 生成。

维护策略：

- `extra_re.py` 是 `extra.py` 的模块化重构版本，推荐后续 review、调试和新增能力优先使用 `extra_re.py`。
- `extra.py` 保留为 legacy 对照实现；在 `extra_re.py` 完全接管期间，需要继续保持 `extra_re.py` 与 `extra.py` 的 DSL/JSON 产物兼容。

## Main Responsibilities In Onnxgraph Frontend

`dfs_traverse_onnx()` 是主入口，当前流程大致为：

```text
onnx.load
  -> prefix_all_node_op_types
  -> extract_all_tensor_shapes
  -> fuse_pattern
  -> refactor_concat_to_pairwise
  -> DFS traversal
  -> refine_sort
  -> generate_main_graph_function
  -> graph_io json
```

关键输出：

- KuiLoong DSL 函数：`def main_sliceN(...)`
- 常量数组：权重、bias、scale 等 initializer
- `Kui_*` 调用：包含 shape、stride、pad、scale length 等 ABI 参数
- `main_sliceN_graph_io.json`：函数名、输入输出 tensor 名和 shape

## `extra_re.py` Flow Trace

模块化重构版 `extra_re.py` 保留同一个主入口语义：`dfs_traverse_onnx(model_path, output_path, check_model, func_name, fusion_config)`。它把单个 ONNX slice 转成 KuiLoong DSL 与 `graph_io.json`，并把原来集中在 `extra.py` 的逻辑拆到 loader、fusion、traverser、sorter、codegen、tensor utils 等模块。

流程图：

![dfs_traverse_onnx flow](./dfs_traverse_onnx_flow.svg)

输入：

- `model_path`：单个 `.onnx` slice。
- `output_path`：生成的 DSL 文件，例如 `test/<case>/slice1.py`。
- `check_model`：可选 ONNX checker。
- `func_name`：生成的 DSL 函数名，例如 `main_slice1`。
- `fusion_config`：可选融合规则配置，默认使用 `fusion_rules.toml`。

处理顺序：

```text
onnx.load
  -> optional onnx.checker.check_model
  -> prefix_all_node_op_types
  -> collect initializer map
  -> collect_kui_div_initializer_inputs
  -> extract_all_tensor_shapes
  -> apply_fusion_rules
  -> refactor_concat_to_pairwise
  -> build_input_to_nodes_map
  -> select starting_nodes from model inputs
  -> traverse_with_dfs
  -> refine_sort
  -> generate_main_graph_function
  -> atomic replace output_path
```

关键中间状态：

- `kui_div_inits`：记录 `Kui_Div` 的 initializer 输入，常量导出时会转换为 `log2` 编码，影响生成的常量数组内容。
- `tensor_shapes`：来自 value_info/input/output/initializer 的 shape 汇总，融合、Concat 改写和 codegen ABI 参数都会依赖它。
- `input_to_nodes`：图遍历索引，用于从模型输入确定起点，也用于 DFS 和排序阶段寻找后继节点。
- `traversal_ctx`：DFS 产物集合，包含 `node_outputs`、`all_constants`、`node_to_counter`、`shape`、`traversed_nodes`。
- `rank_nodes`：`refine_sort` 后的拓扑执行顺序，直接决定 DSL 中 `Kui_*` 调用的发射顺序。

产物依赖路径：

- `sliceN.py` 依赖 `rank_nodes`、`traversal_ctx.node_outputs`、`initializer_map`、`traversal_ctx.all_constants`、`traversal_ctx.node_to_counter`、`traversal_ctx.shape`、`tensor_shapes`。
- `main_sliceN_graph_io.json` 由 `generate_main_graph_function()` 内部生成，依赖模型输入输出、过滤后的函数参数、输出 tensor 名称和 shape 信息。
- `output_path` 使用临时文件写入后 `os.replace()` 原子替换，避免异常中途留下半截 DSL 文件。

模块溯源：

- `onnx_loader.py`：op 前缀化、tensor shape 抽取。
- `tensor_utils.py`：initializer 格式化、flatten list 生成、`Kui_Div` 常量输入收集。
- `fusion_engine.py`：配置化融合规则与 pairwise Concat 改写。
- `graph_builder.py`：`input -> nodes` 索引构建。
- `node_traverser.py`：DFS 遍历与常量导出策略调用。
- `node_sorter.py`：遍历结果拓扑重排。
- `code_generator.py`：DSL 函数体与 `graph_io.json` 生成。
- `identity_utils.py`：节点标识与常量变量名生成。

## Risk Points

### Resolved During This Review

1. Fusion fanout safety

位置：

- `fusion_engine.py`：`match_pattern()`
- `fusion_engine.py`：`fuse_pattern()`
- `graph_builder.py`：`build_input_to_nodes_map()`

结论：

- `extra_re.py` 的融合匹配已改为使用 `input -> list[nodes]`。
- 中间输出必须只有一个 consumer 才允许继续匹配。
- 中间输出如果是 graph output，会跳过融合，避免删除对外可见路径。
- 多输出节点、已被其他融合规则匹配的节点都会跳过。
- 已补最小验证：fanout 链不会被融合。

2. Multi-output node handling

位置：

- `code_generator.py`：`_emit_node_expr()`

结论：

- 当前 DSL/MLIR/runtime 调用路径只支持单结果 `Kui_*` 调用。
- 多输出节点和零输出节点已改为 fail fast，不再 warning 后只 emit 第一个输出。
- 已补最小验证：多输出/零输出节点会抛 `NotImplementedError`。

3. Shape-dependent ABI guard

位置：

- `code_generator.py`：`_normalize_gather_args()`
- `code_generator.py`：`_normalize_slice_args()`
- `code_generator.py`：`_normalize_transpose_args()`

结论：

- `Kui_Gather`、`Kui_Slice`、`Kui_Transpose` 需要从输入 shape 推导 runtime ABI 参数。
- 参数不足、shape 缺失、axis 越界、perm/rank 不匹配已改为 fail fast，避免生成少参数或错参数 DSL。
- 已补最小验证：缺 shape 的 `Kui_Gather` 和 rank 不匹配的 `Kui_Transpose` 会抛 `ValueError`。

4. Pairwise Concat final shape sync

位置：

- `fusion_engine.py`：`refactor_concat_to_pairwise()`

结论：

- 多输入 `Kui_Concat` 被拆成二元 concat 链后，最后一个新节点输出会改回原始输出名。
- `tensor_shapes` 已同步最终中间 shape 到原始输出名，避免后续 `graph_io` 或 ABI 参数找不到 shape。
- 已补最小验证：三输入 Concat 拆分后，原输出名保留最终 shape。

5. Empty input signature

位置：

- `code_generator.py`：`generate_main_graph_function()`

结论：

- 没有真实外部输入的模型不再生成 `def main_x(None):`。
- `params_str` 已改为空字符串，输出 `def main_x():`。
- 已补最小验证：无输入模型函数签名为 `def no_input():`。

### Remaining Risks

1. `extra.py` legacy divergence

`compile_batch.sh` 默认已切到 `extra_re.py`，但 `extra.py` 仍保留为 legacy 对照。后续如果继续改 `extra_re.py`，需要定期做 `extra.py`/`extra_re.py` 产物对比，直到决定冻结或删除 legacy。

2. Shape guard may expose latent unsupported models

`Kui_Gather`、`Kui_Slice`、`Kui_Transpose` 现在缺 ABI shape 会直接失败。现有 118 个 slice 已通过对比，但未来遇到 shape 不完整的模型时，需要优先修 shape 提取，而不是恢复 silent fallback。

3. Missing dedicated repo-level tests

当前补的是 Docker 内最小验证脚本和 118 slice 回归对比，还没有纳入仓库的自动化测试目录。后续可以把 fanout、Concat shape、空输入、多输出、shape guard 变成固定单测。

## Validation

本轮验证记录：

- 静态检查：
  - `python3 -m py_compile` 覆盖 `extra_re.py`、`fusion_engine.py`、`code_generator.py`、`tensor_utils.py`、`graph_builder.py`。
  - `bash -n compile_batch.sh`。
  - `dfs_traverse_onnx_flow.svg` XML 解析。
  - `git diff --check`。
- 最小边界验证：
  - fanout 融合链不会被融合。
  - pairwise Concat 会把最终 shape 同步回原输出名。
  - 空输入函数签名为 `def no_input():`。
  - 多输出/零输出节点 fail fast。
  - 缺 shape 的 `Kui_Gather` 和 rank 不匹配的 `Kui_Transpose` fail fast。
- Legacy/re byte-level 对比：
  - `run_all_commands.sh` 覆盖的 6 个 case，共 118 个 slice。
  - `extra.py` 与当前 `extra_re.py` 生成的 `.py` / `.json` 总差异为 0。
- 默认入口 smoke：
  - `compile_batch.sh model/mnist_0519_16K/ __smoke_extra_re_mnist fix` 通过。
  - 默认入口显示 `ONNX前端: src/Onnxgraph/extra_re.py`。
- 完整全链路回归：
  - `CONTINUE_ON_ERROR=1 ./run_all_commands.sh batch_logs/extra_re_full_latest`。
  - 6 个 case 的 `01_compile_batch`、`02_my_testcase`、`03_run_pp` 全部 PASS。
  - 状态文件：`batch_logs/extra_re_full_latest/status.tsv`。

## Review Priority

当前优先级：

1. 保持 `extra_re.py` 与 `extra.py` legacy 产物对比，直到 legacy 退场。
2. 把本轮最小验证固化为仓库级自动化测试。
3. 为 shape 不完整的模型补 shape 提取或前置诊断，避免用户只看到后段 fail fast。
