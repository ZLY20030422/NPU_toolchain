import onnx
from collections import deque, defaultdict
import argparse
import sys
import numpy as np
import copy
from onnx import helper
import uuid
from onnx import mapping
import json
import os
import logging

logger = logging.getLogger(__name__)

def format_array_no_decimal(arr):
    def convert(x):
        if np.isclose(x, round(x)):
            return int(round(x))
        else:
            return float(x)
    return [convert(x) for x in arr.flatten()]
    
def extract_all_tensor_shapes(model):
    tensor_shapes = {}

    def process_dim(dim):
        if dim.HasField("dim_value"):
            return dim.dim_value
        elif dim.HasField("dim_param"):
            dim_param = dim.dim_param
            return 1 if dim_param.startswith("unk__") else dim_param
        else:
            return None

    # 1. 模型输入
    for input_tensor in model.graph.input:
        shape = [process_dim(dim) for dim in input_tensor.type.tensor_type.shape.dim]
        tensor_shapes[input_tensor.name] = shape
    # print("After processing model inputs:")
    # for name, shape in tensor_shapes.items():
    #     print(f"{name}: {shape}")

    # 2. 初始化器
    for initializer in model.graph.initializer:
        tensor_shapes[initializer.name] = list(initializer.dims)
    # print("After processing initializers:")
    # for name, shape in tensor_shapes.items():
    #     print(f"{name}: {shape}")

    # 3. 中间值
    for value_info in model.graph.value_info:
        shape = [process_dim(dim) for dim in value_info.type.tensor_type.shape.dim]
        tensor_shapes[value_info.name] = shape
    # print("After processing value_info:")
    # for name, shape in tensor_shapes.items():
    #     print(f"{name}: {shape}")

    # 4. 输出
    for output_tensor in model.graph.output:
        shape = [process_dim(dim) for dim in output_tensor.type.tensor_type.shape.dim]
        tensor_shapes[output_tensor.name] = shape
    # print("After processing model outputs:")
    # for name, shape in tensor_shapes.items():
    #     print(f"{name}: {shape}")

    # 5. 节点输出映射初始化
    node_outputs_map = {}
    for node in model.graph.node:
        for output_name in node.output:
            if output_name not in node_outputs_map:
                node_outputs_map[output_name] = None
    # print("Node outputs initialized (no shapes yet):")
    # print(node_outputs_map)

    # 利用已有tensor_shapes更新node_outputs_map
    for name in node_outputs_map.keys():
        if name in tensor_shapes:
            node_outputs_map[name] = tensor_shapes[name]
    # print("After updating node_outputs_map with known shapes:")
    # for name, shape in node_outputs_map.items():
    #     print(f"{name}: {shape}")

    # 补充tensor_shapes里缺失的节点输入shape
    for node in model.graph.node:
        for inp in node.input:
            if inp not in tensor_shapes and inp in node_outputs_map and node_outputs_map[inp] is not None:
                tensor_shapes[inp] = node_outputs_map[inp]
    # print("After supplementing tensor_shapes with node input shapes:")
    # for name, shape in tensor_shapes.items():
    #     print(f"??{name}: {shape}")

    return tensor_shapes

def get_node_output_map(nodes):
    output_to_node = {}
    for node in nodes:
        for out in node.output:
            output_to_node[out] = node
        
    return output_to_node

def get_input_to_node_map(nodes):
    input_to_node = {}
    for node in nodes:
        for inp in node.input:
            input_to_node[inp] = node
    return input_to_node

def prefix_all_node_op_types(model: onnx.ModelProto, prefix: str = "Kui_") -> onnx.ModelProto:
    """
    给模型中所有节点的 op_type 添加前缀（默认 Kui_）
    e.g., Gemm → Kui_Gemm
    """
    for node in model.graph.node:
        if not node.op_type.startswith(prefix):
            node.op_type = prefix + node.op_type
    return model

def match_pattern(nodes, pattern):
    """
    在节点列表中匹配给定的算子链模式
    pattern: ['Gemm', 'Add', 'Div', 'Clip', 'Floor']
    """
    output_to_node = get_node_output_map(nodes)
    input_to_node = get_input_to_node_map(nodes)
    matches = []

    for node in nodes:
        if node.op_type != pattern[0]:
            continue

        match = [node]
        current_node = node

        for op_type in pattern[1:]:
            out = current_node.output[0]
            next_node = input_to_node.get(out)
            if not next_node or next_node.op_type != op_type:
                break
            match.append(next_node)
            current_node = next_node

        if len(match) == len(pattern):
            matches.append(tuple(match))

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

    # 去重并保留顺序
    seen = set()
    unique_inputs = [x for x in inputs if not (x in seen or seen.add(x))]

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
        name=f"{name_prefix}_{original_nodes[0].name}"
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
    matches = match_pattern(nodes, pattern)

    if not matches:
        logger.debug("未找到 %s 模式", ' → '.join(pattern))
        return model, output_shape

    for match in matches:
        logger.info("匹配: %s", ' → '.join(n.name for n in match))
        output_shape[match[-1].output[0]] = tensor_shapes.get(match[-1].output[0], [])
        fused_node = build_fused_node(name_prefix, fused_op_type, match, extra_inputs, match[-1].output[0])

        # 移除旧节点
        for node in match:
            graph.node.remove(node)

        # 添加新节点
        graph.node.append(fused_node)

    logger.info("成功融合 %d 个 %s 模式", len(matches), fused_op_type)
    return model, output_shape

def refactor_concat_to_pairwise(model: onnx.ModelProto, tensor_shapes: dict = None) -> onnx.ModelProto:
    """
    把 ONNX 模型中所有输入数大于2的 Concat 节点转换为嵌套的二元 Concat 结构。
    输入: ONNX model, tensor_shapes（可选，传入后会同步写入中间节点的 shape）
    输出: 修改后的 ONNX model
    """
    graph = model.graph
    new_nodes = []
    nodes_to_remove = []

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
        intermediate_output_names = []

        count = 0
        while len(inputs) > 1:
            inp1 = inputs.pop(0)
            inp2 = inputs.pop(0)

            # 生成中间输出名
            intermediate_output = f"{node.name}_pairwise_{count}_{uuid.uuid4().hex[:8]}"
            count += 1

            # 创建新的 2输入 Concat 节点
            new_concat = helper.make_node(
                "Kui_Concat",
                inputs=[inp1, inp2],
                outputs=[intermediate_output],
                name=f"{node.name}_pairwise_concat_{count}",
                axis=axis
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

        # 替换原 Concat 节点的输出
        new_nodes[-1].output[0] = node.output[0]

        # 标记旧节点删除
        nodes_to_remove.append(node)

    # 更新图
    for old_node in nodes_to_remove:
        graph.node.remove(old_node)
    for new_node in new_nodes:
        graph.node.append(new_node)

    return model

# 定义用于替换 -inf 的实际数值
REPLACE_NEG_INF = -1e30
# 浮点数格式化精度
FLOAT_PRECISION = 8

def refine_sort(nodes, input_to_nodes, all_constants, model_inputs, initializer_map, nodes_length):
    node_id_to_node = {get_node_identifier(n): n for n in nodes}
    in_degree = defaultdict(int)

    # 初始化入度
    for node in nodes:
        node_id = get_node_identifier(node)
        in_degree[node_id] = 0

    processed_in = set()

    # 计算入度
    for node in nodes:
        node_id = get_node_identifier(node)
        if node_id in processed_in:
            continue
        for inp in node.input:
            if inp in input_to_nodes and inp not in node.attribute and inp not in initializer_map and inp not in model_inputs:
                in_degree[node_id] += 1
                logger.debug("%s 是其他节点输出, %s 入度+1 -> %d", inp, node_id, in_degree[node_id])
            else:
                logger.debug("%s 不是节点输出, 跳过", inp)
        processed_in.add(node_id)  # 移到 for inp 循环外，确保整个节点只计算一次

    sorted_nodes = []
    processed = set()
    while len(processed) < nodes_length:
        progressed = False
        for node in nodes:
            node_id = get_node_identifier(node)
            if node_id in processed:
                continue
            if in_degree[node_id] == 0:
                sorted_nodes.append(node)
                processed.add(node_id)
                progressed = True

                # 减少依赖它的节点入度
                for out_name in node.output:
                    if out_name in input_to_nodes:
                        for dependent_node in input_to_nodes[out_name]:
                            dependent_id = get_node_identifier(dependent_node)
                            in_degree[dependent_id] -= 1
                            logger.debug("节点 %s 入度减1 -> %d", dependent_id, in_degree[dependent_id])

        if not progressed:
            remaining = [get_node_identifier(n) for n in nodes if get_node_identifier(n) not in processed]
            logger.warning("拓扑排序无法继续: 可能存在环或不可达节点, 已处理 %d/%d, 剩余: %s",
                           len(processed), nodes_length, remaining)
            break

    logger.info("排序完成，共 %d 个节点", len(sorted_nodes))
    return sorted_nodes

def find_all_descendants(node, input_to_nodes, visited, traversed_nodes, node_counters, node_to_counter, node_outputs, initializer_map, output, all_constants, current_group_node, shape, kui_div_inits):
    node_id = get_node_identifier(node)   
    node_counters[node.op_type] += 1
    node_counter = node_counters[node.op_type]
    node_to_counter[node_id] = node_counter  # 记录当前节点的计数器
    constants, shape_map = print_node_lists(node, initializer_map, output, node_counter, shape, kui_div_inits)
    all_constants.extend(constants)
    for i, output_name in enumerate(node.output):
        var_name = f"{node.op_type.lower()}_{node_counter}_out{i}"
        node_outputs[output_name] = var_name
        logger.debug("输出映射: %s -> %s", output_name, var_name)
        if output_name in input_to_nodes:
            for next_node in input_to_nodes[output_name]:
                next_node_id = get_node_identifier(next_node)
                if next_node_id not in visited:
                    traversed_nodes.append(next_node)
                    visited.add(next_node_id)
                    current_group_node.append(next_node)
                    find_all_descendants(next_node, input_to_nodes, visited, traversed_nodes, node_counters, node_to_counter, node_outputs, initializer_map, output, all_constants, current_group_node, shape, kui_div_inits)

def dfs_traverse_onnx(model_path, output_path=None, check_model=False, func_name="main_graph"):
    """读取 ONNX 模型并提取参数为一维 Python 列表"""
    output_file = None
    try:
        # ==================== 第一部分：模型加载与验证 ====================
        model = onnx.load(model_path)
        logger.info("加载模型: %s", model_path)

        # 检查模型有效性
        if check_model:
            onnx.checker.check_model(model)

        # ==================== 第二部分：模型预处理 ====================
        # 给所有节点添加 Kui_ 前缀
        model = prefix_all_node_op_types(model)

        # 收集初始化器字典
        init_dict = {init.name: init for init in model.graph.initializer}

        # 收集 Kui_Div 节点的常量输入（后续需要取对数）
        kui_div_inits = []
        for node in model.graph.node:
            if node.op_type == "Kui_Div":
                for inp in node.input:
                    if inp in init_dict:
                        kui_div_inits.append(inp)

        # ==================== 第三部分：算子融合优化 ====================
        output_shape = {}
        tensor_shapes = extract_all_tensor_shapes(model)
        
        # 融合 Gemm 系列算子
        model, output_shape = fuse_pattern(
                model,
                pattern=['Kui_Gemm', 'Kui_Add', 'Kui_Div', 'Kui_Clip', 'Kui_Floor'],
                fused_op_type='Kui_Gemm',
                name_prefix='KuiGemm',
                extra_inputs=[(1, 1), (2, 1)],  # Add.bias, Div.div_const
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )

        # 融合无 bias Gemm：Gemm -> Div -> Clip -> Floor
        model, output_shape = fuse_pattern(
                model,
                pattern=['Kui_Gemm', 'Kui_Div', 'Kui_Clip', 'Kui_Floor'],
                fused_op_type='Kui_Gemm_NoBias',
                name_prefix='KuiGemmNoBias',
                extra_inputs=[(1, 1)],  # Div.div_const
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )

        # 融合 Conv 系列算子（有 bias）
        model, output_shape = fuse_pattern(
                model,
                pattern=['Kui_Conv', 'Kui_Add', 'Kui_Div', 'Kui_Clip', 'Kui_Floor'],
                fused_op_type='Kui_Conv',
                name_prefix='KuiConv',
                extra_inputs=[(1, 1), (2, 1)],  # Add.bias, Div.div_const
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )

        # 融合 Conv 系列算子（无 bias）
        model, output_shape = fuse_pattern(
                model,
                pattern=['Kui_Conv', 'Kui_Div', 'Kui_Clip', 'Kui_Floor'],
                fused_op_type='Kui_Conv_NoBias',
                name_prefix='KuiConv',
                extra_inputs=[(1, 1)],  # Div.div_const
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )

        # 融合 MatMul 系列算子为 FC
        model,output_shape = fuse_pattern(
                model,
                pattern=['Kui_MatMul', 'Kui_Div', 'Kui_Clip', 'Kui_Floor'],
                fused_op_type='Kui_FC',
                name_prefix='KuiFC',
                extra_inputs=[(1, 1)],  # Div.div_const, Clip.min, Clip.max
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )
        
        # 融合 Relu + Unsqueeze
        model,output_shape = fuse_pattern(
                model,
                pattern=['Kui_Relu', 'Kui_Unsqueeze'],
                fused_op_type='Kui_Relu',
                name_prefix='KuiRelu',
                extra_inputs=[],  # Relu.relu_const, Unsqueeze.unsqueeze_const
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )
        
        # 融合 Softmax + Unsqueeze
        model,output_shape = fuse_pattern(
                model,
                pattern=['Kui_Softmax', 'Kui_Unsqueeze'],
                fused_op_type='Kui_Softmax',
                name_prefix='Kui_Softmax',
                extra_inputs=[],  # Softmax.softmax_const, Unsqueeze.unsqueeze_const
                output_shape=output_shape,
                tensor_shapes=tensor_shapes
        )
        
        # 重构多输入 Concat 为二元嵌套结构
        model = refactor_concat_to_pairwise(model, tensor_shapes)

        # ==================== 第四部分：输出文件设置 ====================
        if output_path:
            output_file = open(output_path, 'w', encoding='utf-8')
            output = lambda s: print(s, file=output_file)
        else:
            output = print
        
        # ==================== 第五部分：构建计算图数据结构 ====================
        # 获取节点列表
        try:
            nodes = list(model.graph.nodes)
        except AttributeError:
            nodes = list(model.graph.node)
        
        # 构建初始化器映射
        initializer_map = {init.name: init for init in model.graph.initializer}
        
        # 构建输入到节点的映射关系
        input_to_nodes = {}
        for node in nodes:
            for inp in node.input:
                if inp not in input_to_nodes:
                    input_to_nodes[inp] = []
                input_to_nodes[inp].append(node)
        
        # ==================== 第六部分：确定遍历起始节点 ====================
        model_inputs = [tensor.name for tensor in model.graph.input]
        starting_nodes = []
        for inp in model_inputs:
            if inp in input_to_nodes:
                starting_nodes.extend(input_to_nodes[inp])
        
        # 如果没有找到起始节点，使用第一个节点
        if not starting_nodes and nodes:
            starting_nodes.append(nodes[0])
        
        # ==================== 第七部分：DFS 遍历计算图 ====================
        # 初始化遍历相关数据结构
        visited = set()
        stack = deque()
        for node in reversed(starting_nodes):
            stack.append(node)
        
        node_counters = defaultdict(int)
        node_outputs = {}  # 跟踪每个节点的输出变量名
        all_constants = []  # 收集所有生成的常量数组名
        node_to_counter = {}  # 记录每个节点的计数器 {node_id: counter}
        traversed_nodes = []
        group_node = {}
        id_num = 0
        unique_nodes = []
        seen = set()
        shape = {}
        
        # 执行 DFS 遍历
        while stack:
            current_node = stack.pop()
            current_group_node = []
            node_id = get_node_identifier(current_node)
            
            if node_id in visited:
                continue
            
            visited.add(node_id)
            traversed_nodes.append(current_node) 
            current_group_node.append(current_node)     

            # 递归查找所有后继节点
            find_all_descendants(current_node, input_to_nodes, visited, traversed_nodes, node_counters, node_to_counter, node_outputs, initializer_map, output, all_constants, current_group_node, shape, kui_div_inits)
            group_node[id_num] = current_group_node
            id_num = id_num + 1

        # ==================== 第八部分：节点去重 ====================
        rank_nodes = []
        for node in traversed_nodes:
            node_id = get_node_identifier(node)
            if node_id not in seen:
                seen.add(node_id)
                unique_nodes.append(node)

        # ==================== 第九部分：拓扑排序 ====================
        rank_nodes = refine_sort(traversed_nodes, input_to_nodes, all_constants, model_inputs, initializer_map, len(unique_nodes))

        # ==================== 第十部分：生成 Python 代码和 JSON ====================
        generate_main_graph_function(model, rank_nodes, node_outputs, initializer_map, all_constants, output, node_to_counter, shape, func_name, output_path, extra_shapes=tensor_shapes)
        
        # ==================== 第十一部分：清理和收尾 ====================
        if output_path:
            print(f"列表定义和函数已保存到 {output_path}")

    except FileNotFoundError:
        print(f"错误: 文件 '{model_path}' 不存在")
    except onnx.checker.ValidationError as e:
        print(f"模型验证错误: {e}")
    except Exception as e:
        import traceback
        print(f"发生未知错误: {str(e)}")
        traceback.print_exc()
    finally:
        if output_file is not None:
            output_file.close()

def print_node_lists(node, initializer_map, output_func = print, node_counter = 1, shape_map = None, kui_div_inits = None):
    """生成节点的参数列表并返回常量数组名"""
    constants = []
    emitted_constants = set()

    for inp in node.input:
        if inp in initializer_map:
            initializer = initializer_map[inp]
            list_name = generate_list_name(node, initializer.name, node_counter)
            if list_name in emitted_constants:
                continue
            emitted_constants.add(list_name)
            
            data_type = initializer.data_type  # 比如 1 代表 float32

            np_dtype = mapping.TENSOR_TYPE_TO_NP_TYPE.get(data_type, None)
            if np_dtype is not None:
                logger.debug("张量数据类型: %s", np_dtype)
            else:
                logger.warning("未知数据类型: data_type=%d", data_type)
            # 普通 flatten
            list_definition = generate_flattened_list_definition(initializer)
            # 如果是 Kui_Div 的常量输入，就取对数
            if inp in kui_div_inits:
                arr = onnx.numpy_helper.to_array(initializer)
                arr = np.log2(arr)
                list_definition = format_array_no_decimal(arr)
            output_func(f"{list_name} = [\"{str(np_dtype)}\", {list_definition}]")
            constants.append(list_name)
            shape_map[list_name] = tuple(initializer.dims)
    # 没有被调用的数组不用生成    
    # for attr in node.attribute:
    #     if is_exportable_attribute(attr):
    #         list_name = generate_list_name(node, attr.name, node_counter)
    #         list_definition = generate_attribute_flattened_list_definition(attr)
    #         output_func(f"{list_name} = {list_definition}")
    #         constants.append(list_name)
    
    return constants, shape_map

def generate_list_name(node, param_name, counter):
    if node.name:
        base_name = node.name
    else:
        base_name = node.op_type
    
    base_name = "".join(c for c in base_name if c.isalnum() or c == '_')
    param_name = "".join(c for c in param_name if c.isalnum() or c == '_')
    return f"{base_name}_{param_name}_{counter}"

def format_float(value):
    """格式化浮点数，禁用科学计数法"""
    if np.isinf(value) or np.isnan(value):
        return str(value)
    return f"{value:.{FLOAT_PRECISION}f}".rstrip('0').rstrip('.') if '.' in f"{value:.{FLOAT_PRECISION}f}" else f"{value:.{FLOAT_PRECISION}f}"

def generate_flattened_list_definition(initializer):
    try:
        import onnx.numpy_helper
        np_array = onnx.numpy_helper.to_array(initializer)
        np_array = np.where(np_array == -np.inf, REPLACE_NEG_INF, np_array)
        flattened = np_array.flatten()
        return "[" + ", ".join([format_float(v) for v in flattened]) + "]"
    except Exception as e:
        return f"[]  # 无法解析张量值: {str(e)}"

def generate_attribute_flattened_list_definition(attr):
    """生成属性的扁平化一维列表定义"""
    value = get_attribute_value(attr)
    if value == -np.inf:
        value = REPLACE_NEG_INF
    
    if attr.HasField('f'):
        return f"[{format_float(value)}]"
    elif attr.HasField('i'):
        return f"[{value}]"
    elif attr.HasField('s'):
        return f"['{value}']"
    elif attr.HasField('t'):
        try:
            import onnx.numpy_helper
            np_array = onnx.numpy_helper.to_array(attr.t)
            np_array = np.where(np_array == -np.inf, REPLACE_NEG_INF, np_array)
            flattened = np_array.flatten()
            return "[" + ", ".join([format_float(v) for v in flattened]) + "]"
        except:
            return "[]  # 无法解析张量属性"
    elif len(attr.floats) > 0:
        return "[" + ", ".join([format_float(v) for v in attr.floats]) + "]"
    elif len(attr.ints) > 0:
        return str(list(attr.ints))
    elif len(attr.strings) > 0:
        return "[" + ", ".join([f"'{s.decode('utf-8')}'" for s in attr.strings]) + "]"
    else:
        return "[]  # 不支持导出的属性类型"

def is_exportable_attribute(attr):
    return (attr.HasField('f') or attr.HasField('i') or attr.HasField('s') or 
            attr.HasField('t') or len(attr.floats) > 0 or 
            len(attr.ints) > 0 or len(attr.strings) > 0)

def get_attribute_value(attr):
    if attr.HasField('f'):
        return attr.f
    elif attr.HasField('i'):
        return attr.i
    elif attr.HasField('s'):
        return attr.s.decode('utf-8')
    elif attr.HasField('t'):
        try:
            import onnx.numpy_helper
            np_array = onnx.numpy_helper.to_array(attr.t)
            return np_array.flatten().tolist()
        except:
            return None
    elif len(attr.floats) > 0:
        return list(attr.floats)
    elif len(attr.ints) > 0:
        return list(attr.ints)
    elif len(attr.strings) > 0:
        return [s.decode('utf-8') for s in attr.strings]
    else:
        return None

def sanitize_name(name: str) -> str:
    """将张量名中的非法 Python 标识符字符（/ : 等）替换为下划线，并去除开头的下划线"""
    return name.replace("/", "_").replace(":", "_").lstrip("_")

def _parse_call_arg(arg_text):
    """Parse call arg string like 'x, 1, 4, 64' into ('x', [1,4,64])."""
    parts = [p.strip() for p in arg_text.split(",") if p.strip()]
    if not parts:
        return None, None

    dims = []
    for dim_text in parts[1:]:
        try:
            dims.append(int(dim_text))
        except ValueError:
            # 非数字维度（异常拼接场景）不做归一化，避免误改
            return parts[0], None
    return parts[0], dims

def _format_call_arg(var_name, dims):
    if dims:
        return f"{var_name}, {', '.join(str(d) for d in dims)}"
    return var_name

def _shape_to_nchw(dims):
    shape = list(dims or [])
    if len(shape) < 4:
        while len(shape) < 4:
            shape = [1] + shape
    elif len(shape) > 4:
        leading = 1
        for dim in shape[:-3]:
            leading *= dim
        shape = [leading] + shape[-3:]
    return shape

def _shape_total(dims):
    total = 1
    for dim in dims or []:
        total *= dim
    return total

def _format_nchw_elementwise_call(node, input_vars, initializer_map, tensor_shapes=None):
    """
    Convert Mul/Add/Clip calls to full-tensor NCHW wrapper calls.

    The generated C wrapper expects the activation first:
      Kui_Mul_NCHW(input, N,C,H,W, rhs, rhs_n)
      Kui_Add_NCHW(input, N,C,H,W, rhs, rhs_n)
      Kui_Clip_NCHW(input, N,C,H,W, min, min_n, max, max_n)
    """
    parsed = [_parse_call_arg(v) for v in input_vars]
    if any(var_name is None for var_name, _ in parsed):
        return node.op_type, input_vars

    node_inputs = [inp for inp in node.input if inp]

    if node.op_type in ("Kui_Mul", "Kui_Add"):
        if len(parsed) != 2 or len(node_inputs) != 2:
            return node.op_type, input_vars

        is_init = [inp in initializer_map for inp in node_inputs]
        tensor_idx = 1 if is_init[0] and not is_init[1] else 0
        rhs_idx = 1 - tensor_idx

        tensor_name, tensor_dims = parsed[tensor_idx]
        rhs_name, rhs_dims = parsed[rhs_idx]
        output_dims = None
        if tensor_shapes and node.output:
            output_dims = tensor_shapes.get(node.output[0])
        dims_for_nchw = output_dims or tensor_dims
        if dims_for_nchw is None:
            return node.op_type, input_vars

        nchw = _shape_to_nchw(dims_for_nchw)
        rhs_n = _shape_total(rhs_dims) if rhs_dims else 1
        new_op = f"{node.op_type}_NCHW"
        new_args = [
            _format_call_arg(tensor_name, nchw),
            _format_call_arg(rhs_name, [rhs_n]),
        ]
        return new_op, new_args

    if node.op_type == "Kui_Div":
        if len(parsed) != 2 or len(node_inputs) != 2:
            return node.op_type, input_vars

        is_init = [inp in initializer_map for inp in node_inputs]
        if not (not is_init[0] and is_init[1]):
            return node.op_type, input_vars

        tensor_name, tensor_dims = parsed[0]
        scale_name, scale_dims = parsed[1]
        output_dims = None
        if tensor_shapes and node.output:
            output_dims = tensor_shapes.get(node.output[0])
        dims_for_nchw = output_dims or tensor_dims
        if dims_for_nchw is None:
            return node.op_type, input_vars

        nchw = _shape_to_nchw(dims_for_nchw)
        scale_n = _shape_total(scale_dims) if scale_dims else 1
        return "Kui_Div", [
            _format_call_arg(tensor_name, nchw),
            _format_call_arg(scale_name, [scale_n]),
        ]

    if node.op_type == "Kui_Clip":
        if len(parsed) < 3:
            return node.op_type, input_vars

        input_name, input_dims = parsed[0]
        output_dims = None
        if tensor_shapes and node.output:
            output_dims = tensor_shapes.get(node.output[0])
        dims_for_nchw = output_dims or input_dims
        if dims_for_nchw is None:
            return node.op_type, input_vars

        nchw = _shape_to_nchw(dims_for_nchw)
        new_args = [_format_call_arg(input_name, nchw)]
        for name, dims in parsed[1:3]:
            param_n = _shape_total(dims) if dims else 1
            new_args.append(_format_call_arg(name, [param_n]))
        return "Kui_Clip_NCHW", new_args

    return node.op_type, input_vars

def _first_call_arg_name(input_vars):
    if not input_vars:
        return None
    name, _ = _parse_call_arg(input_vars[0])
    return name

def _is_depthwise_conv_call(input_vars):
    if len(input_vars) < 2:
        return False

    _, input_dims = _parse_call_arg(input_vars[0])
    _, kernel_dims = _parse_call_arg(input_vars[1])
    if not input_dims or not kernel_dims or len(input_dims) < 4 or len(kernel_dims) < 4:
        return False

    in_c = input_dims[1]
    out_c, kernel_c, kernel_h, kernel_w = kernel_dims[:4]
    return kernel_c == 1 and out_c == in_c and kernel_h == kernel_w

def _should_emit_conv_nofree(op_name, input_vars, alias_roots):
    if op_name not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return None
    input_name = _first_call_arg_name(input_vars)
    if input_name not in alias_roots or not _is_depthwise_conv_call(input_vars):
        return None
    if op_name == "Kui_Conv":
        return "Kui_Conv_NoFree"
    return "Kui_Conv_NoBias_NoFree"

def _specialized_conv_op(op_name, input_vars):
    if op_name not in ("Kui_Conv", "Kui_Conv_NoBias") or len(input_vars) < 2:
        return op_name

    _, input_dims = _parse_call_arg(input_vars[0])
    _, kernel_dims = _parse_call_arg(input_vars[1])
    if not input_dims or not kernel_dims or len(input_dims) < 4 or len(kernel_dims) < 4:
        return op_name

    in_c = input_dims[1]
    in_h = input_dims[2]
    out_c, kernel_c, kernel_h, kernel_w = kernel_dims[:4]
    is_depthwise = kernel_c == 1 and out_c == in_c
    prefix = "Kui_Conv_NoBias" if op_name == "Kui_Conv_NoBias" else "Kui_Conv"

    if kernel_h == 1 and kernel_w == 1:
        return f"{prefix}_PW1D" if in_h == 1 else f"{prefix}_PW2D"
    if kernel_h == 1 and kernel_w > 1:
        if op_name == "Kui_Conv_NoBias" and is_depthwise:
            return "Kui_Conv_NoBias_DW1D"
        return f"{prefix}_1D"
    if kernel_h == kernel_w:
        if is_depthwise:
            return f"{prefix}_DW2D"
        return f"{prefix}_2D"
    return f"{prefix}_IM2COL"

def _op_aliases_first_input(op_name):
    return op_name in {
        "Kui_Relu",
        "Kui_LeakyRelu",
        "Kui_Add_NCHW",
        "Kui_Clip_NCHW",
        "Kui_Mul_NCHW",
        "Kui_Div",
        "Kui_Floor",
        "Kui_Flatten",
        "Kui_Reshape",
        "Kui_Concat",
    }

def _normalize_kui_add_input_vars(node, input_vars, initializer_map):
    """
    归一化 Kui_Add 的输入形状参数，避免同一 slice 中出现 6 参/8 参混用。
    仅处理「一侧常量 + 一侧张量」且张量至少 3 维的广播场景。
    """
    if node.op_type != "Kui_Add" or len(input_vars) != 2:
        return input_vars

    parsed = [_parse_call_arg(v) for v in input_vars]
    if any(var_name is None for var_name, _ in parsed):
        return input_vars
    if any(dims is None for _, dims in parsed):
        return input_vars

    add_inputs = [inp for inp in node.input if inp]
    if len(add_inputs) != 2:
        return input_vars

    is_init = [inp in initializer_map for inp in add_inputs]
    if is_init.count(True) != 1:
        return input_vars

    const_idx = 0 if is_init[0] else 1
    peer_idx = 1 - const_idx

    const_name, const_dims = parsed[const_idx]
    _, peer_dims = parsed[peer_idx]

    # 只在 3D/4D 等广播形态下补齐常量前导 1，降低对既有 2D case 的影响
    if len(peer_dims) < 3:
        return input_vars
    if len(const_dims) == 0 or len(const_dims) >= len(peer_dims):
        return input_vars

    new_const_dims = [1] * (len(peer_dims) - len(const_dims)) + const_dims

    normalized = list(input_vars)
    normalized[const_idx] = _format_call_arg(const_name, new_const_dims)
    logger.debug(
        "Normalize Kui_Add broadcast dims: node=%s const=%s %s -> %s",
        node.name,
        const_name,
        const_dims,
        new_const_dims,
    )
    return normalized

def _get_int_attr(node, name, default):
    return next((attr.i for attr in node.attribute if attr.name == name), default)


def _product(values):
    total = 1
    for value in values:
        total *= value
    return total


def _normalize_kui_gather_input_vars(node, input_vars, logger=None):
    if len(input_vars) < 2:
        if logger:
            logger.warning("Kui_Gather 节点 %s 参数不足(%d)", node.name, len(input_vars))
        return input_vars

    axis = _get_int_attr(node, "axis", 0)
    name, input_dims = _parse_call_arg(input_vars[0])
    if axis < 0:
        axis += len(input_dims)
    if not name or axis < 0 or len(input_dims) <= axis:
        if logger:
            logger.warning("Kui_Gather 节点 %s shape 信息不足: %s", node.name, input_vars[0])
        return input_vars
    outer = _product(input_dims[:axis]) if axis > 0 else 1
    axis_dim = input_dims[axis]
    block = _product(input_dims[axis + 1:]) if axis + 1 < len(input_dims) else 1
    normalized = list(input_vars)
    normalized[0] = _format_call_arg(name, [outer, axis_dim, block, 1])
    return normalized


def _initializer_int_values(initializer):
    return [int(value) for value in onnx.numpy_helper.to_array(initializer).flatten()]


def _positive_initializer_shape(initializer):
    values = [int(value) for value in onnx.numpy_helper.to_array(initializer).flatten()]
    return values if values and all(value > 0 for value in values) else None


def _reshape_target_shape(node, initializer_map):
    if len(node.input) < 2 or node.input[1] not in initializer_map:
        return None
    return _positive_initializer_shape(initializer_map[node.input[1]])


def _infer_input_shape_from_reshape(nodes, initializer_map, safe_input_name):
    for node in nodes:
        if node.op_type != "Kui_Reshape" or len(node.input) < 2:
            continue
        if sanitize_name(node.input[0]) != safe_input_name:
            continue
        target_shape = _reshape_target_shape(node, initializer_map)
        if target_shape:
            return target_shape
    return None


def _normalize_kui_reshape_input_vars(node, input_vars, initializer_map):
    if not input_vars:
        return input_vars
    data_name, data_dims = _parse_call_arg(input_vars[0])
    if not data_name or data_dims:
        return input_vars
    target_shape = _reshape_target_shape(node, initializer_map)
    if not target_shape:
        return input_vars
    normalized = list(input_vars)
    normalized[0] = _format_call_arg(data_name, _normalize_shape_for_op("Kui_Reshape", target_shape))
    return normalized


def _normalize_kui_slice_input_vars(node, input_vars, initializer_map, logger=None):
    if len(input_vars) < 3:
        if logger:
            logger.warning("Kui_Slice 节点 %s 参数不足(%d)", node.name, len(input_vars))
        return input_vars

    name, input_dims = _parse_call_arg(input_vars[0])
    if not name or not input_dims:
        if logger:
            logger.warning("Kui_Slice 节点 %s shape 信息不足: %s", node.name, input_vars[0])
        return input_vars

    axis = 0
    if len(node.input) > 3 and node.input[3] in initializer_map:
        axes = _initializer_int_values(initializer_map[node.input[3]])
        if axes:
            axis = axes[0]
    if axis < 0:
        axis += len(input_dims)
    if axis < 0 or len(input_dims) <= axis:
        if logger:
            logger.warning("Kui_Slice 节点 %s axis 越界: axis=%d, shape=%s", node.name, axis, input_dims)
        return input_vars

    outer = _product(input_dims[:axis]) if axis > 0 else 1
    axis_dim = input_dims[axis]
    inner = _product(input_dims[axis + 1:]) if axis + 1 < len(input_dims) else 1
    normalized = list(input_vars)
    normalized[0] = _format_call_arg(name, [outer, axis_dim, inner, 1])
    return normalized


def _normalize_kui_transpose_input_vars(node, input_vars, logger=None):
    if not input_vars:
        if logger:
            logger.warning("Kui_Transpose 节点 %s 参数不足", node.name)
        return input_vars

    name, input_dims = _parse_call_arg(input_vars[0])
    if not name or not input_dims:
        if logger:
            logger.warning("Kui_Transpose 节点 %s shape 信息不足: %s", node.name, input_vars[0])
        return input_vars

    rank = len(input_dims)
    perm = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), list(reversed(range(rank))))
    if len(perm) != rank:
        if logger:
            logger.warning("Kui_Transpose 节点 %s perm/rank 不匹配: perm=%s, shape=%s", node.name, perm, input_dims)
        return input_vars

    dims5 = list(input_dims) + [1] * (5 - rank)
    full_perm = list(perm) + list(range(rank, 5))
    normalized = list(input_vars)
    normalized[0] = _format_call_arg(name, dims5 + [rank] + full_perm)
    return normalized


def _normalize_shape_for_op(op_type, shape):
    """Normalize tensor shape emitted into call args for specific Kui ops."""
    shape_to_use = list(shape)

    if op_type == "Kui_Transpose":
        return shape_to_use

    if op_type in ("Kui_Reshape", "Kui_LeakyRelu", "Kui_Relu", "Kui_Concat", "Kui_Mul", "Kui_Add", "Kui_Clip"):
        while len(shape_to_use) < 4:
            shape_to_use = [1] + shape_to_use
        if len(shape_to_use) > 4:
            leading = 1
            for dim in shape_to_use[:-3]:
                leading *= dim
            shape_to_use = [leading] + shape_to_use[-3:]
        return shape_to_use

    if op_type in ("Kui_Conv", "Kui_Conv_NoBias", "Kui_GlobalAveragePool"):
        while len(shape_to_use) < 4:
            shape_to_use = shape_to_use[:-1] + [1] + shape_to_use[-1:]
        return shape_to_use

    if op_type == "Kui_MatMul":
        while len(shape_to_use) < 4:
            shape_to_use = [1] + shape_to_use
        if len(shape_to_use) > 4:
            leading = 1
            for dim in shape_to_use[:-3]:
                leading *= dim
            shape_to_use = [leading] + shape_to_use[-3:]
        return shape_to_use

    if op_type == "Kui_LayerNormalization":
        if len(shape_to_use) >= 2:
            rows = 1
            for dim in shape_to_use[:-1]:
                rows *= dim
            return [rows, shape_to_use[-1]]
        return [1, shape_to_use[0]] if shape_to_use else [1, 1]

    if op_type == "Kui_Softmax":
        if len(shape_to_use) >= 2:
            rows = 1
            for dim in shape_to_use[:-1]:
                rows *= dim
            return [rows, shape_to_use[-1]]
        return [1, shape_to_use[0]] if shape_to_use else [1, 1]

    return shape_to_use

def _initializer_num_elements(initializer):
    """Return the number of scalar values stored in an ONNX initializer."""
    if not initializer.dims:
        return 1
    total = 1
    for dim in initializer.dims:
        total *= dim
    return total

def get_node_identifier(node):
    if node.name:
        return node.name
    inputs_str = ",".join(sorted(node.input))
    outputs_str = ",".join(sorted(node.output))
    return f"{node.op_type}_{inputs_str}_{outputs_str}"

def generate_main_graph_function(model, nodes, node_outputs, initializer_map, all_constants, output_func, node_to_counter, constant_shape, func_name, output_path=None, extra_shapes=None):
    """生成 main_graph 函数定义, 按照DFS遍历顺序生成节点操作表达式"""
    output_func("\n\n# ======================================")
    output_func("# 模型计算图的函数定义")
    output_func("# ======================================")
    model_inputs = [sanitize_name(tensor.name) for tensor in model.graph.input]
    model_input_names = [sanitize_name(name) for name in (list(model_inputs.keys()) if isinstance(model_inputs, dict) else model_inputs)]
    filtered_names = [name for name in model_input_names if name and name not in initializer_map]
    emitted_names = set(filtered_names)
    alias_roots = {name: name for name in filtered_names}
    params_str = ", ".join(filtered_names) if filtered_names else None
    output_func(f"def {func_name}({params_str}):")
    output_func("    # 按照DFS遍历顺序定义模型计算流程")
    input_shapes = extract_all_tensor_shapes(model)
    if extra_shapes:
        input_shapes.update(extra_shapes)  # 补入 pairwise 等动态生成的中间节点 shape
    for node in nodes:
        node_id = get_node_identifier(node)
        node_counter = node_to_counter.get(node_id, 1)  # 获取当前节点的实际计数器
        # 解析节点输入变量
        input_vars = []
        matrices = []
        for idx, inp in enumerate(node.input):
            if not inp:  # 跳过 ONNX 可选输入的空字符串占位符（如 GRU 的 sequence_lens）
                continue
            inp_fixed = sanitize_name(inp)
            if node.op_type in ("Kui_Gemm", "Kui_Gemm_NoBias"):
                if inp in initializer_map:
                    initializer = initializer_map[inp]
                    const_name = generate_list_name(node, initializer.name, node_counter)
                    shape = constant_shape.get(const_name)
                    if shape:
                        input_vars.append(f"{const_name}")
                        matrices.append(shape)
                    else:
                        input_vars.append(const_name)
                elif inp in node_outputs:
                    shape_node_in = input_shapes.get(inp)
                    if shape_node_in:
                        input_vars.append(f"{node_outputs[inp]}")
                        matrices.append(shape_node_in)
                    else:
                        # print(f"[DEBUG] {node_outputs[inp]} has no shape info.")
                        input_vars.append(node_outputs[inp])
                elif inp in model_inputs:
                    shape_node_in = input_shapes.get(inp)
                    if shape_node_in:
                        input_vars.append(f"{inp}")
                        matrices.append(shape_node_in)
                    else:
                        # print(f"[DEBUG] {inp} has no shape info.")
                        input_vars.append(inp)                
                elif inp_fixed in model_inputs:
                    shape_node_in = input_shapes.get(inp_fixed)
                    if shape_node_in:
                        input_vars.append(f"{inp_fixed}")
                        matrices.append(shape_node_in)
                    else:
                        # print(f"[DEBUG] {inp_fixed} has no shape info.")
                        input_vars.append(inp_fixed)   
                else:
                    input_vars.append(f"UNKNOWN_INPUT_{inp}")
                
                

            else:
                if inp in initializer_map:
                    initializer = initializer_map[inp]
                    const_name = generate_list_name(node, initializer.name, node_counter)
                    if node.op_type == "Kui_Reshape" and idx == 1:
                        input_vars.append(f"{const_name}, {_initializer_num_elements(initializer)}")
                        continue
                    if node.op_type == "Kui_Gather" and idx == 1:
                        input_vars.append(f"{const_name}, {_initializer_num_elements(initializer)}")
                        continue
                    if node.op_type == "Kui_Slice" and idx > 0:
                        input_vars.append(f"{const_name}, {_initializer_num_elements(initializer)}")
                        continue
                    shape = constant_shape.get(const_name)
                    if shape:
                        shape_to_use = list(shape)
                        if node.op_type in ("Kui_Conv", "Kui_Conv_NoBias") and idx == 1:
                            # kernel：补到4维(在倒数第2位插入1)
                            while len(shape_to_use) < 4:
                                shape_to_use = shape_to_use[:-1] + [1] + shape_to_use[-1:]
                            shape_str = ", ".join(str(dim) for dim in shape_to_use)
                            input_vars.append(f"{const_name}, {shape_str}")
                        elif node.op_type in ("Kui_Conv", "Kui_Conv_NoBias") and idx > 1:
                            # bias / scale：接口只需元素总数，无论 ONNX 中存几维
                            total = 1
                            for d in shape_to_use:
                                total *= d
                            input_vars.append(f"{const_name}, {total}")
                        else:
                            shape_to_use = _normalize_shape_for_op(node.op_type, shape_to_use)
                            shape_str = ", ".join(str(dim) for dim in shape_to_use)
                            input_vars.append(f"{const_name}, {shape_str}")
                    else:
                        input_vars.append(const_name)
                elif inp in node_outputs:
                    shape_node_in = input_shapes.get(inp)
                    if shape_node_in:
                        shape_to_use = _normalize_shape_for_op(node.op_type, shape_node_in)
                        shape_node_in_str = ", ".join(str(dim) for dim in shape_to_use)
                        # print(f"[DEBUG] {node_outputs[inp]} shape: {shape_node_in_str}")
                        input_vars.append(f"{node_outputs[inp]}, {shape_node_in_str}")
                    else:
                        # print(f"[DEBUG] {node_outputs[inp]} has no shape info.")
                        input_vars.append(node_outputs[inp])
                elif inp in model_inputs:
                    shape_node_in = input_shapes.get(inp)
                    if shape_node_in:
                        shape_to_use = _normalize_shape_for_op(node.op_type, shape_node_in)
                        shape_node_in_str = ", ".join(str(dim) for dim in shape_to_use)
                        # print(f"[DEBUG] {inp} shape: {shape_node_in_str}")
                        input_vars.append(f"{inp}, {shape_node_in_str}")
                    else:
                        # print(f"[DEBUG] {inp} has no shape info.")
                        input_vars.append(inp)                
                elif inp_fixed in model_inputs:
                    shape_node_in = input_shapes.get(inp_fixed)
                    if shape_node_in:
                        shape_to_use = _normalize_shape_for_op(node.op_type, shape_node_in)
                        shape_node_in_str = ", ".join(str(dim) for dim in shape_to_use)
                        # print(f"[DEBUG] {inp_fixed} shape: {shape_node_in_str}")
                        input_vars.append(f"{inp_fixed}, {shape_node_in_str}")
                    else:
                        # print(f"[DEBUG] {inp_fixed} has no shape info.")
                        input_vars.append(inp_fixed)   
                else:
                    input_vars.append(f"UNKNOWN_INPUT_{inp}")
        if node.op_type in ("Kui_Gemm", "Kui_Gemm_NoBias"):
            if len(matrices) < 2 or len(matrices[0]) < 2 or len(matrices[1]) < 2:
                logger.warning("Kui_Gemm 节点 %s shape 信息不足: matrices=%s，跳过维度附加", node.name, matrices)
            else:
                trans_a = next((attr.i for attr in node.attribute if attr.name == "transA"), 0)
                trans_b = next((attr.i for attr in node.attribute if attr.name == "transB"), 0)

                a_rows, a_cols = matrices[0][0], matrices[0][1]
                b_rows, b_cols = matrices[1][0], matrices[1][1]

                # ONNX Gemm: Y = alpha * A' * B' + beta * C
                # A': (M, K), B': (K, N)
                M = a_cols if trans_a else a_rows
                K = a_rows if trans_a else a_cols
                N = b_rows if trans_b else b_cols
                k_from_b = b_cols if trans_b else b_rows

                if isinstance(K, int) and isinstance(k_from_b, int) and K != k_from_b:
                    logger.warning(
                        "Kui_Gemm 节点 %s K 维度不匹配: A 推导 K=%s, B 推导 K=%s (transA=%s, transB=%s)",
                        node.name, K, k_from_b, trans_a, trans_b
                    )
                if node.op_type == "Kui_Gemm_NoBias":
                    S = matrices[2][0] if len(matrices) > 2 and len(matrices[2]) > 0 else 1
                elif len(matrices) > 3 and len(matrices[3]) > 0:
                    S = matrices[3][0]
                else:
                    S = 1
                input_vars.extend(str(x) for x in [M, K, N, S])
        elif node.op_type == "Kui_Conv":
            # 融合后输入顺序: [input, kernel, bias, scale]
            # 接口要求: (input, b,C,H,W, kernel, oC,kC,kH,kW, bias, bias_len, stride, pad_H, pad_W, scale, scale_n)
            # 需要在 bias（index 2）之后、scale（index 3）之前插入 stride, pad_H, pad_W
            strides = next((list(attr.ints) for attr in node.attribute if attr.name == "strides"), [1, 1])
            pads = next((list(attr.ints) for attr in node.attribute if attr.name == "pads"), [0, 0, 0, 0])
            stride_val = strides[0]   # take H stride (assuming stride_H == stride_W)
            pad_H = pads[0] if len(pads) > 0 else 0           # pad_H_begin (assuming H symmetric)
            pad_W = pads[1] if len(pads) > 1 else pad_H       # pad_W_begin (assuming W symmetric)
            if len(input_vars) >= 3:
                input_vars.insert(3, f"{stride_val}, {pad_H}, {pad_W}")
            else:
                logger.warning("Kui_Conv node %s input_vars too few(%d), cannot insert stride/pad_H/pad_W",
                               node.name, len(input_vars))
        elif node.op_type == "Kui_Conv_NoBias":
            # 接口要求: (input, b,C,H,W, kernel, oC,kC,kH,kW, stride, pad_H, pad_W, scale, scale_n)
            # 需要在 kernel（index 1）之后、scale（index 2）之前插入 stride, pad_H, pad_W
            strides = next((list(attr.ints) for attr in node.attribute if attr.name == "strides"), [1, 1])
            pads = next((list(attr.ints) for attr in node.attribute if attr.name == "pads"), [0, 0, 0, 0])
            stride_val = strides[0]
            pad_H = pads[0] if len(pads) > 0 else 0
            pad_W = pads[1] if len(pads) > 1 else pad_H
            if len(input_vars) >= 2:
                input_vars.insert(2, f"{stride_val}, {pad_H}, {pad_W}")
            else:
                logger.warning("Kui_Conv_NoBias node %s input_vars too few(%d), cannot insert stride/pad_H/pad_W",
                               node.name, len(input_vars))
        elif node.op_type == "Kui_Reshape":
            input_vars = _normalize_kui_reshape_input_vars(node, input_vars, initializer_map)
        elif node.op_type == "Kui_Gather":
            input_vars = _normalize_kui_gather_input_vars(node, input_vars, logger)
        elif node.op_type == "Kui_Slice":
            input_vars = _normalize_kui_slice_input_vars(node, input_vars, initializer_map, logger)
        elif node.op_type == "Kui_Transpose":
            input_vars = _normalize_kui_transpose_input_vars(node, input_vars, logger)
        elif node.op_type == "Kui_Add":
            input_vars = _normalize_kui_add_input_vars(node, input_vars, initializer_map)
        # 获取模型输出名
        model_outputs = [tensor.name for tensor in model.graph.output]

        # ✅ 替换：如果是模型输出，则用原始名 out，并把 ":" 替换成 "_"
        final_output_vars = [
            sanitize_name(out) if out in model_outputs
            else sanitize_name(node_outputs.get(out, f"output_{out}"))
            for out in node.output
        ]
        emitted_output_vars = final_output_vars
        if len(final_output_vars) > 1:
            logger.warning(
                "节点 %s 有 %d 个输出，当前前端调用只支持单结果，保留第一个输出 %s",
                node.name or node.op_type,
                len(final_output_vars),
                final_output_vars[0],
            )
            emitted_output_vars = final_output_vars[:1]
        emitted_names.update(emitted_output_vars)

        # 生成操作表达式 - 对Concat操作特殊处理，添加输入数量
        op_name = node.op_type
        if op_name in ("Kui_Mul", "Kui_Add", "Kui_Div", "Kui_Clip"):
            op_name, input_vars = _format_nchw_elementwise_call(node, input_vars, initializer_map, input_shapes)
        borrowed_op_name = _should_emit_conv_nofree(op_name, input_vars, alias_roots)
        if borrowed_op_name:
            op_name = borrowed_op_name
        if op_name == "Kui_Concat":
            input_count = len(input_vars)
            op_name = f"{op_name}{input_count}"  # 例如：Concat2, Concat3
        else:
            op_name = _specialized_conv_op(op_name, input_vars)

        # 生成操作表达式
        op_expr = f"{', '.join(emitted_output_vars)} = {op_name}({', '.join(input_vars)})"
        first_input_name = _first_call_arg_name(input_vars)
        if _op_aliases_first_input(op_name) and first_input_name in alias_roots:
            for output_var in emitted_output_vars:
                alias_roots[output_var] = alias_roots[first_input_name]
        else:
            for output_var in emitted_output_vars:
                alias_roots.pop(output_var, None)
        
        # 节点属性注释（单独成行）
        attrs = []
        for attr in node.attribute:
            if is_exportable_attribute(attr):
                attrs.append(f"{attr.name}={get_attribute_value(attr)}")
        
        if attrs:
            output_func(f"    # attrs: {', '.join(attrs)}")
        output_func(f"    {op_expr}")
    
    safe_model_outputs = [sanitize_name(name) for name in model_outputs]
    returned_model_outputs = [name for name in safe_model_outputs if name in emitted_names]
    dropped_model_outputs = [name for name in safe_model_outputs if name not in emitted_names]
    if dropped_model_outputs:
        logger.warning("跳过未生成的模型输出: %s", ", ".join(dropped_model_outputs))
    if not returned_model_outputs:
        returned_model_outputs = safe_model_outputs

    output_func("\n    # 返回模型输出")
    if len(returned_model_outputs) == 1:
        output_func(f"    return {returned_model_outputs[0]}")
    else:
        output_func(f"    return {', '.join(returned_model_outputs)}")

    graph_io = {
        "function":func_name,
        "inputs": [],
        "outputs": []
    }


    # 处理 inputs
    for name in filtered_names:
        # 用原始名查 shape（input_shapes 的 key 是原始张量名）
        original_name = next((t.name for t in model.graph.input if sanitize_name(t.name) == name), name)
        shape = input_shapes.get(original_name) or input_shapes.get(name)
        if not shape:
            shape = _infer_input_shape_from_reshape(nodes, initializer_map, name)
        graph_io["inputs"].append({
            "name": name,
            "shape": shape if shape else None
        })

    # 处理 outputs
    for name in returned_model_outputs:
        original_name = next((t.name for t in model.graph.output if sanitize_name(t.name) == name), name)
        shape = input_shapes.get(original_name) or input_shapes.get(name)
        graph_io["outputs"].append({
            "name": name,
            "shape": shape if shape else None
        })

    # 生成 graph_io.json (使用函数名作为文件名)
    if output_path is None:
        logger.warning("output_path 未指定，跳过 graph_io.json 生成")
        return
    gen_output_path = os.path.dirname(output_path)
    graph_io_filename = f"{gen_output_path}/{func_name}_graph_io.json" if gen_output_path else f"test/{func_name}_graph_io.json"
    with open(graph_io_filename, "w", encoding="utf-8") as f:
        json.dump(graph_io, f, indent=4, ensure_ascii=False)

    logger.info("%s 已生成，内容: %s", graph_io_filename, graph_io)

def main():
    parser = argparse.ArgumentParser(description='ONNX模型参数提取工具--修复常量名称匹配问题')
    parser.add_argument('-i', '--input', help='输入ONNX模型文件路径')
    parser.add_argument('-o', '--output', help='输出结果文件路径（可选）')
    parser.add_argument('-c', '--checkmodel', default=False, help='检查onnx模型有效性--可选')
    parser.add_argument('-f', '--function', default='main_graph', help='自定义主图函数名称--默认: main_graph')
    args = parser.parse_args()
    dfs_traverse_onnx(args.input, args.output, args.checkmodel, args.function)

if __name__ == "__main__":
    main()
