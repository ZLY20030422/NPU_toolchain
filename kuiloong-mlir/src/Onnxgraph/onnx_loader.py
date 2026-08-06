import onnx


def extract_all_tensor_shapes(model):
    tensor_shapes = {}

    def process_dim(dim):
        if dim.HasField("dim_value"):
            return dim.dim_value
        if dim.HasField("dim_param"):
            dim_param = dim.dim_param
            return 1 if dim_param.startswith("unk__") else dim_param
        return None

    # 1. 模型输入
    for input_tensor in model.graph.input:
        shape = [process_dim(dim) for dim in input_tensor.type.tensor_type.shape.dim]
        tensor_shapes[input_tensor.name] = shape

    # 2. 初始化器
    for initializer in model.graph.initializer:
        tensor_shapes[initializer.name] = list(initializer.dims)

    # 3. 中间值
    for value_info in model.graph.value_info:
        shape = [process_dim(dim) for dim in value_info.type.tensor_type.shape.dim]
        tensor_shapes[value_info.name] = shape

    # 4. 输出
    for output_tensor in model.graph.output:
        shape = [process_dim(dim) for dim in output_tensor.type.tensor_type.shape.dim]
        tensor_shapes[output_tensor.name] = shape

    # 5. 节点输出映射初始化
    node_outputs_map = {}
    for node in model.graph.node:
        for output_name in node.output:
            if output_name not in node_outputs_map:
                node_outputs_map[output_name] = None

    # 利用已有tensor_shapes更新node_outputs_map
    for name in node_outputs_map.keys():
        if name in tensor_shapes:
            node_outputs_map[name] = tensor_shapes[name]

    # 补充tensor_shapes里缺失的节点输入shape
    for node in model.graph.node:
        for inp in node.input:
            if inp not in tensor_shapes and inp in node_outputs_map and node_outputs_map[inp] is not None:
                tensor_shapes[inp] = node_outputs_map[inp]

    return tensor_shapes


def prefix_all_node_op_types(model: onnx.ModelProto, prefix: str = "Kui_") -> onnx.ModelProto:
    """
    给模型中所有节点的 op_type 添加前缀（默认 Kui_）
    e.g., Gemm -> Kui_Gemm
    """
    for node in model.graph.node:
        if not node.op_type.startswith(prefix):
            node.op_type = prefix + node.op_type
    return model
