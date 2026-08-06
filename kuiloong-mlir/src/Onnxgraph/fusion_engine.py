import logging
from copy import deepcopy
from pathlib import Path

from onnx import helper

from graph_builder import build_input_to_nodes_map

logger = logging.getLogger(__name__)

# 尝试导入 tomllib (Python 3.11+) 或 toml (Python 3.10 容器环境常用)
try:
    import tomllib
    _TOML_BINARY_MODE = True
except ImportError:
    try:
        import toml as tomllib
        _TOML_BINARY_MODE = False
    except ImportError:
        tomllib = None
        _TOML_BINARY_MODE = False


DEFAULT_FUSION_RULES = [
    {
        "name": "gemm_with_bias_quant",
        "enabled": True,
        "pattern": ["Kui_Gemm", "Kui_Add", "Kui_Div", "Kui_Clip", "Kui_Floor"],
        "fused_op_type": "Kui_Gemm",
        "name_prefix": "KuiGemm",
        "extra_inputs": [(1, 1), (2, 1)],
    },
    {
        "name": "gemm_no_bias_quant",
        "enabled": True,
        "pattern": ["Kui_Gemm", "Kui_Div", "Kui_Clip", "Kui_Floor"],
        "fused_op_type": "Kui_Gemm_NoBias",
        "name_prefix": "KuiGemmNoBias",
        "extra_inputs": [(1, 1)],
    },
    {
        "name": "conv_with_bias_quant",
        "enabled": True,
        "pattern": ["Kui_Conv", "Kui_Add", "Kui_Div", "Kui_Clip", "Kui_Floor"],
        "fused_op_type": "Kui_Conv",
        "name_prefix": "KuiConv",
        "extra_inputs": [(1, 1), (2, 1)],
    },
    {
        "name": "conv_no_bias_quant",
        "enabled": True,
        "pattern": ["Kui_Conv", "Kui_Div", "Kui_Clip", "Kui_Floor"],
        "fused_op_type": "Kui_Conv_NoBias",
        "name_prefix": "KuiConv",
        "extra_inputs": [(1, 1)],
    },
    {
        "name": "matmul_quant_to_fc",
        "enabled": True,
        "pattern": ["Kui_MatMul", "Kui_Div", "Kui_Clip", "Kui_Floor"],
        "fused_op_type": "Kui_FC",
        "name_prefix": "KuiFC",
        "extra_inputs": [(1, 1)],
    },
    {
        "name": "relu_unsqueeze",
        "enabled": True,
        "pattern": ["Kui_Relu", "Kui_Unsqueeze"],
        "fused_op_type": "Kui_Relu",
        "name_prefix": "KuiRelu",
        "extra_inputs": [],
    },
    {
        "name": "softmax_unsqueeze",
        "enabled": True,
        "pattern": ["Kui_Softmax", "Kui_Unsqueeze"],
        "fused_op_type": "Kui_Softmax",
        "name_prefix": "Kui_Softmax",
        "extra_inputs": [],
    },
]


def _build_used_tensor_names(graph):
    used = set()
    for tensor in graph.input:
        used.add(tensor.name)
    for tensor in graph.output:
        used.add(tensor.name)
    for tensor in graph.initializer:
        used.add(tensor.name)
    for node in graph.node:
        used.update(node.input)
        used.update(node.output)
    return used


def _make_unique_tensor_name(base_name, used_names):
    if base_name not in used_names:
        used_names.add(base_name)
        return base_name

    suffix = 1
    while True:
        candidate = f"{base_name}_{suffix}"
        if candidate not in used_names:
            used_names.add(candidate)
            return candidate
        suffix += 1


def match_pattern(nodes, pattern, protected_outputs=None):
    """
    在节点列表中匹配给定的算子链模式
    pattern: ['Gemm', 'Add', 'Div', 'Clip', 'Floor']
    """
    input_to_nodes = build_input_to_nodes_map(nodes)
    protected_outputs = set(protected_outputs or [])
    matches = []
    matched_node_ids = set()

    for node in nodes:
        if node.op_type != pattern[0]:
            continue
        if id(node) in matched_node_ids:
            continue

        match = [node]
        current_node = node

        for op_type in pattern[1:]:
            if len(current_node.output) != 1:
                logger.debug("跳过融合候选 %s: 中间节点有多个输出", current_node.name)
                break

            out = current_node.output[0]
            if out in protected_outputs:
                logger.debug("跳过融合候选 %s: 中间输出 %s 是 graph output", current_node.name, out)
                break

            consumers = input_to_nodes.get(out, [])
            if len(consumers) != 1:
                if consumers:
                    logger.debug(
                        "跳过融合候选 %s: 中间输出 %s 有 %d 个 consumer",
                        current_node.name,
                        out,
                        len(consumers),
                    )
                break

            next_node = consumers[0]
            if not next_node or next_node.op_type != op_type:
                break
            if id(next_node) in matched_node_ids:
                logger.debug("跳过融合候选 %s: 节点已被其他融合规则匹配", next_node.name)
                break
            match.append(next_node)
            current_node = next_node

        if len(match) == len(pattern):
            if any(len(matched.output) != 1 for matched in match):
                logger.debug("跳过融合候选 %s: 融合链包含多输出节点", node.name)
                continue
            matches.append(tuple(match))
            matched_node_ids.update(id(matched) for matched in match)

    return matches


def build_fused_node(name_prefix, fused_op_type, original_nodes, extra_inputs, final_output):
    """
    构建融合后的自定义节点
    - name_prefix: 自定义前缀，如 "KuiGemm"
    - fused_op_type: 新的节点类型名，如 "Kui_Gemm"
    - original_nodes: 原始节点列表
    - extra_inputs: 额外需要保留的输入索引 [(node_index, input_index)]
    - final_output: 输出名称
    """
    inputs = []
    for node in original_nodes:
        inputs.extend(node.input)

    # 可选：只选取需要的输入（如跳过权重等）
    needed_inputs = []
    for idx, input_idx in extra_inputs:
        needed_inputs.append(original_nodes[idx].input[input_idx])

    # 组合输入
    fused_inputs = list(original_nodes[0].input) + needed_inputs

    fused_node = helper.make_node(
        fused_op_type,
        inputs=fused_inputs,
        outputs=[final_output],
        name=f"{name_prefix}_{original_nodes[0].name}",
    )
    # 保留主节点（第一个节点）的属性，例如 Conv 的 strides、pads
    fused_node.attribute.extend(original_nodes[0].attribute)
    return fused_node


def fuse_pattern(model, pattern, fused_op_type, name_prefix, extra_inputs, output_shape, tensor_shapes):
    """
    在模型中识别并融合模式
    pattern: ['Gemm', 'Add', 'Div', 'Clip', 'Floor']
    fused_op_type: 'Kui_Gemm'
    name_prefix: 'KuiGemm'
    extra_inputs: list of (node_index, input_index) to include
    """
    graph = model.graph
    nodes = list(graph.node)
    protected_outputs = {tensor.name for tensor in graph.output}
    matches = match_pattern(nodes, pattern, protected_outputs)

    if not matches:
        logger.debug("未找到 %s 模式", " → ".join(pattern))
        return model, output_shape

    for match in matches:
        logger.info("匹配: %s", " → ".join(n.name for n in match))
        output_shape[match[-1].output[0]] = tensor_shapes.get(match[-1].output[0], [])
        fused_node = build_fused_node(name_prefix, fused_op_type, match, extra_inputs, match[-1].output[0])

        # 移除旧节点
        for node in match:
            graph.node.remove(node)

        # 添加新节点
        graph.node.append(fused_node)

    logger.info("成功融合 %d 个 %s 模式", len(matches), fused_op_type)
    return model, output_shape


def _default_fusion_rules_path():
    return Path(__file__).with_name("fusion_rules.toml")


def _load_toml_file(config_path):
    if tomllib is None:
        raise ImportError("需要 tomllib (Python 3.11+) 或 toml 库来解析融合规则配置")

    if _TOML_BINARY_MODE:
        with open(config_path, "rb") as f:
            return tomllib.load(f)
    with open(config_path, "r", encoding="utf-8") as f:
        return tomllib.load(f)


def _normalize_extra_inputs(extra_inputs):
    normalized = []
    for item in extra_inputs or []:
        if len(item) != 2:
            raise ValueError(f"extra_inputs 项必须是 [node_index, input_index]: {item}")
        normalized.append((int(item[0]), int(item[1])))
    return normalized


def _normalize_fusion_rule(rule, index):
    required = ("pattern", "fused_op_type", "name_prefix")
    for key in required:
        if key not in rule:
            raise ValueError(f"融合规则 #{index} 缺少字段: {key}")

    pattern = list(rule["pattern"])
    if not pattern:
        raise ValueError(f"融合规则 #{index} 的 pattern 不能为空")

    return {
        "name": rule.get("name", rule["fused_op_type"]),
        "enabled": bool(rule.get("enabled", True)),
        "pattern": pattern,
        "fused_op_type": rule["fused_op_type"],
        "name_prefix": rule["name_prefix"],
        "extra_inputs": _normalize_extra_inputs(rule.get("extra_inputs", [])),
    }


def load_fusion_rules(config_path=None):
    """
    加载融合规则配置。

    默认加载同目录的 fusion_rules.toml；如果默认配置不存在，则使用内置规则保底。
    显式传入 config_path 时，配置文件必须存在且可解析。
    """
    explicit_config = config_path is not None
    rules_path = Path(config_path) if config_path else _default_fusion_rules_path()

    if not rules_path.exists():
        if explicit_config:
            raise FileNotFoundError(f"融合规则配置不存在: {rules_path}")
        logger.warning("融合规则配置不存在，使用内置默认规则: %s", rules_path)
        return deepcopy(DEFAULT_FUSION_RULES)

    if tomllib is None:
        if explicit_config:
            raise ImportError("需要 tomllib (Python 3.11+) 或 toml 库来解析融合规则配置")
        logger.warning("TOML 解析库不可用，使用内置默认融合规则")
        return deepcopy(DEFAULT_FUSION_RULES)

    data = _load_toml_file(rules_path)
    if "rules" in data:
        raw_rules = data["rules"]
    elif "fusion_rules" in data:
        raw_rules = data["fusion_rules"]
    else:
        raise ValueError(f"融合规则配置缺少 [[rules]]: {rules_path}")

    rules = [_normalize_fusion_rule(rule, index) for index, rule in enumerate(raw_rules, 1)]
    logger.info("加载融合规则: %s，共 %d 条", rules_path, len(rules))
    return rules


def apply_fusion_rules(model, tensor_shapes, rules=None, config_path=None):
    """
    按顺序执行融合规则。规则顺序即融合优先级。
    """
    output_shape = {}
    fusion_rules = rules if rules is not None else load_fusion_rules(config_path)

    for rule in fusion_rules:
        if not rule.get("enabled", True):
            logger.debug("跳过已禁用融合规则: %s", rule.get("name", rule.get("fused_op_type")))
            continue

        logger.debug("执行融合规则: %s", rule.get("name", rule["fused_op_type"]))
        model, output_shape = fuse_pattern(
            model,
            pattern=rule["pattern"],
            fused_op_type=rule["fused_op_type"],
            name_prefix=rule["name_prefix"],
            extra_inputs=rule.get("extra_inputs", []),
            output_shape=output_shape,
            tensor_shapes=tensor_shapes,
        )

    return model, output_shape


def refactor_concat_to_pairwise(model, tensor_shapes=None):
    """
    把 ONNX 模型中所有输入数大于2的 Concat 节点转换为嵌套的二元 Concat 结构。
    输入: ONNX model, tensor_shapes（可选，传入后会同步写入中间节点的 shape）
    输出: 修改后的 ONNX model
    """
    graph = model.graph
    new_nodes = []
    nodes_to_remove = []
    used_names = _build_used_tensor_names(graph)

    for node in list(graph.node):
        if node.op_type != "Kui_Concat":
            continue
        if len(node.input) <= 2:
            continue  # 已经是2个或更少，不需要处理

        logger.info("拆分 Kui_Concat: %s，输入数 = %d", node.name, len(node.input))

        # 提取 axis 属性（默认 axis=0）
        axis_attr = [attr for attr in node.attribute if attr.name == "axis"]
        axis = axis_attr[0].i if axis_attr else 0

        inputs = list(node.input)

        count = 0
        while len(inputs) > 1:
            inp1 = inputs.pop(0)
            inp2 = inputs.pop(0)

            # 生成中间输出名
            node_name = node.name if node.name else "concat"
            base_intermediate_output = f"{node_name}_pairwise_{count}"
            intermediate_output = _make_unique_tensor_name(base_intermediate_output, used_names)
            count += 1

            # 创建新的 2输入 Concat 节点
            new_concat = helper.make_node(
                "Kui_Concat",
                inputs=[inp1, inp2],
                outputs=[intermediate_output],
                name=f"{node.name}_pairwise_concat_{count}",
                axis=axis,
            )

            new_nodes.append(new_concat)

            # 推导中间输出的 shape 并写入 tensor_shapes
            if tensor_shapes is not None:
                shape1 = tensor_shapes.get(inp1)
                shape2 = tensor_shapes.get(inp2)
                if shape1 is not None and shape2 is not None:
                    try:
                        out_shape = list(shape1)
                        out_shape[axis] = shape1[axis] + shape2[axis]
                        tensor_shapes[intermediate_output] = out_shape
                    except (IndexError, TypeError):
                        pass  # shape 信息不完整时跳过

            # 把这个输出继续放入下一轮 concat
            inputs.insert(0, intermediate_output)

        # 替换原 Concat 节点的输出，并把最终 shape 同步到原输出名。
        final_intermediate_output = new_nodes[-1].output[0]
        original_output = node.output[0]
        new_nodes[-1].output[0] = original_output
        if tensor_shapes is not None and final_intermediate_output in tensor_shapes:
            tensor_shapes[original_output] = tensor_shapes[final_intermediate_output]

        # 标记旧节点删除
        nodes_to_remove.append(node)

    # 更新图
    for old_node in nodes_to_remove:
        graph.node.remove(old_node)
    for new_node in new_nodes:
        graph.node.append(new_node)

    return model
