import onnx
import argparse
import numpy as np
from onnx import mapping
import logging
import os
from pathlib import Path
import sys
import traceback
from onnx_loader import extract_all_tensor_shapes, prefix_all_node_op_types
from tensor_utils import (
    collect_kui_div_initializer_inputs,
    conv_dw2d_packed_w_name,
    conv2d_packed_b_name,
    conv_pw1d_packed_b_name,
    conv_pw2d_packed_b_name,
    describe_conv_pack,
    fc_packed_b_name,
    format_array_no_decimal,
    gemm_kn_padded_b_name,
    generate_flattened_list_definition,
    get_node_int_attribute,
    is_packable_dw2d_conv_w,
    is_packable_conv2d_conv_b,
    is_packable_fc_b,
    is_packable_pw1d_conv_b,
    is_packable_pw2d_conv_b,
    normalize_conv_input_shape,
    pack_dw2d_kernel_by_tile,
    pack_conv2d_kernel_ic_k_oc,
    pack_conv2d_bias_oc_padded,
    pack_fc_b_kn_padded,
    pack_gemm_b_kn_padded,
    pack_pw1d_kernel_kn_padded,
    should_kn_pad_gemm_b,
)
from graph_builder import build_input_to_nodes_map
from fusion_engine import apply_fusion_rules, refactor_concat_to_pairwise
from node_sorter import refine_sort
from node_traverser import traverse_with_dfs
from code_generator import generate_main_graph_function
from identity_utils import generate_list_name, get_node_identifier

logger = logging.getLogger(__name__)


def _configure_logging():
    if logging.getLogger().handlers:
        return
    level_name = os.environ.get("KUILOONG_PACK_REPORT_LOGLEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(level=level, format="%(levelname)s:%(name)s:%(message)s")


def _parse_bool_flag(value):
    if isinstance(value, bool):
        return value

    normalized = value.lower()
    if normalized in ("1", "true", "yes", "on"):
        return True
    if normalized in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"无效布尔值: {value}")


def _prepare_output(output_path):
    if not output_path:
        return None, print, None

    final_path = Path(output_path)
    if final_path.parent != Path("."):
        final_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = final_path.with_name(f".{final_path.name}.tmp.{os.getpid()}")
    output_file = open(tmp_path, "w", encoding="utf-8")
    output = lambda s: print(s, file=output_file)
    return output_file, output, tmp_path


def dfs_traverse_onnx(model_path, output_path=None, check_model=False, func_name="main_graph", fusion_config=None):
    """读取 ONNX 模型并提取参数为一维 Python 列表"""
    output_file, output, tmp_output_path = _prepare_output(output_path)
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
        kui_div_inits = collect_kui_div_initializer_inputs(model, init_dict)

        # ==================== 第三部分：算子融合优化 ====================
        tensor_shapes = extract_all_tensor_shapes(model)
        model, _output_shape = apply_fusion_rules(model, tensor_shapes, config_path=fusion_config)
        
        # 重构多输入 Concat 为二元嵌套结构
        model = refactor_concat_to_pairwise(model, tensor_shapes)

        # ==================== 第五部分：构建计算图数据结构 ====================
        # 获取节点列表
        try:
            nodes = list(model.graph.nodes)
        except AttributeError:
            nodes = list(model.graph.node)
        
        # 构建初始化器映射
        initializer_map = {init.name: init for init in model.graph.initializer}
        
        # 构建输入到节点的映射关系
        input_to_nodes = build_input_to_nodes_map(nodes)
        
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
        # print_node_lists 是注入给遍历器的常量导出策略；
        # DFS 每访问一个节点时调用它，遍历器本身不关心常量如何落盘。
        def print_node_lists_with_shapes(node, initializer_map, output_func=print, node_counter=1, shape_map=None, kui_div_inits=None):
            return print_node_lists(
                node,
                initializer_map,
                output_func,
                node_counter,
                shape_map,
                kui_div_inits,
                tensor_shapes=tensor_shapes,
            )

        traversal_ctx = traverse_with_dfs(
            starting_nodes=starting_nodes,
            input_to_nodes=input_to_nodes,
            initializer_map=initializer_map,
            output=output,
            kui_div_inits=kui_div_inits,
            print_node_lists=print_node_lists_with_shapes,
            get_node_identifier=get_node_identifier,
            logger=logger,
        )

        # ==================== 第九部分：拓扑排序 ====================
        rank_nodes = refine_sort(
            nodes=traversal_ctx.traversed_nodes,
            input_to_nodes=input_to_nodes,
            model_inputs=model_inputs,
            initializer_map=initializer_map,
            nodes_length=len(traversal_ctx.unique_nodes),
            get_node_identifier=get_node_identifier,
            logger=logger,
        )

        # ==================== 第十部分：生成 Python 代码和 JSON ====================
        generate_main_graph_function(
            model,
            rank_nodes,
            traversal_ctx.node_outputs,
            initializer_map,
            traversal_ctx.all_constants,
            output,
            traversal_ctx.node_to_counter,
            traversal_ctx.shape,
            func_name,
            output_path,
            extra_shapes=tensor_shapes,
            generate_list_name=generate_list_name,
            get_node_identifier=get_node_identifier,
            logger=logger,
        )
        
        # ==================== 第十一部分：清理和收尾 ====================
        if output_file is not None:
            output_file.close()
            output_file = None
            os.replace(tmp_output_path, output_path)
        if output_path:
            print(f"列表定义和函数已保存到 {output_path}")
    finally:
        if output_file is not None:
            output_file.close()
        if tmp_output_path is not None and Path(tmp_output_path).exists():
            Path(tmp_output_path).unlink()

def print_node_lists(node, initializer_map, output_func = print, node_counter = 1, shape_map = None, kui_div_inits = None, tensor_shapes = None):
    """导出单个 ONNX 节点依赖的 initializer 常量。

    传给 node_traverser.traverse_with_dfs 的策略函数，不负责图遍历、
    拓扑排序或 Kui_* 算子调用生成。它的职责是：
    1. 对节点输入中的 initializer 生成 Python 顶层常量列表；
    2. 返回本节点新增的常量名，供后续 code_generator 匹配算子参数；
    3. 更新 shape_map，保留权重、bias、scale 等常量的 shape 信息。

    node.attribute 当前只由 code_generator 以注释形式保留；运行 ABI 不消费
    attr 数组，因此这里不生成未被调用的 attr 常量。
    """
    if shape_map is None:
        shape_map = {}
    kui_div_inits = set(kui_div_inits or [])
    constants = []
    emitted_constants = set()

    for inp in node.input:
        if inp in initializer_map:
            initializer = initializer_map[inp]
            list_name = generate_list_name(node, initializer.name, node_counter)
            # 同一节点可能多次引用同一个 initializer；只导出一次。
            if list_name in emitted_constants:
                continue
            emitted_constants.add(list_name)
            
            data_type = initializer.data_type  # 比如 1 代表 float32

            np_dtype = mapping.TENSOR_TYPE_TO_NP_TYPE.get(data_type, None)
            if np_dtype is not None:
                logger.debug("张量数据类型: %s", np_dtype)
            else:
                logger.warning("未知数据类型: data_type=%d", data_type)
            shape_map[list_name] = tuple(initializer.dims)

            a_shape = tensor_shapes.get(node.input[0]) if tensor_shapes and node.input else None
            conv_pack_report = None
            if node.op_type in ("Kui_Conv", "Kui_Conv_NoBias") and len(node.input) > 1 and inp == node.input[1]:
                conv_pack_report = describe_conv_pack(node, inp, initializer, a_shape, initializer_map)
                logger.info(
                    "conv pack constant report: op=%s input_shape=%s kernel_shape=%s pack_kind=%s packable=%s reason=%s packed_bytes=%s estimated_static_bytes=%s budget_bytes=%s",
                    node.op_type,
                    conv_pack_report.get("input_shape"),
                    conv_pack_report.get("kernel_shape"),
                    conv_pack_report.get("kind"),
                    conv_pack_report.get("packable"),
                    conv_pack_report.get("reason"),
                    conv_pack_report.get("packed_bytes"),
                    conv_pack_report.get("estimated_static_bytes"),
                    conv_pack_report.get("budget_bytes"),
                )

            if (node.op_type == "Kui_Conv" and len(node.input) > 2 and inp == node.input[2]):
                weight_initializer = initializer_map.get(node.input[1])
                if weight_initializer is not None:
                    bias_pack_report = describe_conv_pack(
                        node, node.input[1], weight_initializer, a_shape, initializer_map
                    )
                    if bias_pack_report.get("packable") and bias_pack_report.get("kind") == "conv2d_ic_k_oc":
                        out_c = int(weight_initializer.dims[0])
                        bias_arr = onnx.numpy_helper.to_array(initializer).flatten()
                        padded_bias = pack_conv2d_bias_oc_padded(
                            [int(value) for value in bias_arr], out_c
                        )
                        output_func(f"{list_name} = [\"{str(np_dtype)}\", {padded_bias}]")
                        constants.append(list_name)
                        continue
            if should_kn_pad_gemm_b(node, inp, initializer, a_shape):
                b_arr = onnx.numpy_helper.to_array(initializer).astype(np.int8, copy=False).flatten()
                rows, cols = [int(dim) for dim in initializer.dims]
                trans_b = get_node_int_attribute(node, "transB", 0)
                kn_padded_name = gemm_kn_padded_b_name(list_name)
                kn_padded_values = pack_gemm_b_kn_padded([int(value) for value in b_arr], rows, cols, trans_b)
                output_func(f"{kn_padded_name} = [\"{str(np_dtype)}\", {kn_padded_values}]")
                constants.append(kn_padded_name)
                continue

            if is_packable_dw2d_conv_w(node, inp, initializer, a_shape, initializer_map=initializer_map):
                kernel_arr = onnx.numpy_helper.to_array(initializer).astype(np.int8, copy=False).flatten()
                channels = int(initializer.dims[0])
                strides = next((list(attr.ints) for attr in node.attribute if attr.name == "strides"), [1, 1])
                pads = next((list(attr.ints) for attr in node.attribute if attr.name == "pads"), [0, 0, 0, 0])
                stride = int(strides[0]) if strides else 1
                pad_h = int(pads[0]) if len(pads) > 0 else 0
                packed_name = conv_dw2d_packed_w_name(list_name)
                packed_shape = normalize_conv_input_shape(a_shape)
                packed_values = pack_dw2d_kernel_by_tile(
                    [int(value) for value in kernel_arr],
                    channels,
                    int(packed_shape[2]),
                    int(packed_shape[3]),
                    stride,
                    pad_h,
                )
                output_func(f"{packed_name} = [\"{str(np_dtype)}\", {packed_values}]")
                constants.append(packed_name)
                continue

            if is_packable_conv2d_conv_b(node, inp, initializer, a_shape):
                kernel_arr = onnx.numpy_helper.to_array(initializer).astype(np.int8, copy=False).flatten()
                out_c, in_c, kernel_h, kernel_w = [int(dim) for dim in initializer.dims]
                packed_name = conv2d_packed_b_name(list_name)
                packed_values = pack_conv2d_kernel_ic_k_oc(
                    [int(value) for value in kernel_arr],
                    out_c,
                    in_c,
                    kernel_h,
                    kernel_w,
                )
                output_func(f"{packed_name} = [\"{str(np_dtype)}\", {packed_values}]")
                constants.append(packed_name)
                continue

            if is_packable_pw1d_conv_b(node, inp, initializer, a_shape):
                kernel_arr = onnx.numpy_helper.to_array(initializer).astype(np.int8, copy=False).flatten()
                out_c, in_c = int(initializer.dims[0]), int(initializer.dims[1])
                packed_name = conv_pw1d_packed_b_name(list_name)
                packed_values = pack_pw1d_kernel_kn_padded([int(value) for value in kernel_arr], out_c, in_c)
                output_func(f"{packed_name} = [\"{str(np_dtype)}\", {packed_values}]")
                constants.append(packed_name)
                continue

            if is_packable_pw2d_conv_b(node, inp, initializer, a_shape):
                kernel_arr = onnx.numpy_helper.to_array(initializer).astype(np.int8, copy=False).flatten()
                out_c, in_c = int(initializer.dims[0]), int(initializer.dims[1])
                packed_name = conv_pw2d_packed_b_name(list_name)
                packed_values = pack_pw1d_kernel_kn_padded([int(value) for value in kernel_arr], out_c, in_c)
                output_func(f"{packed_name} = [\"{str(np_dtype)}\", {packed_values}]")
                constants.append(packed_name)
                continue

            if is_packable_fc_b(node, inp, initializer):
                b_arr = onnx.numpy_helper.to_array(initializer).astype(np.int8, copy=False).flatten()
                rows, cols = [int(dim) for dim in initializer.dims]
                packed_name = fc_packed_b_name(list_name)
                packed_values = pack_fc_b_kn_padded([int(value) for value in b_arr], rows, cols)
                output_func(f"{packed_name} = [\"{str(np_dtype)}\", {packed_values}]")
                constants.append(packed_name)
                continue

            list_definition = generate_flattened_list_definition(initializer)
            # 如果是 Kui_Div 的常量输入，就取对数
            if inp in kui_div_inits:
                arr = onnx.numpy_helper.to_array(initializer)
                non_positive = int(np.count_nonzero(arr <= 0))
                if non_positive > 0:
                    logger.warning(
                        "Kui_Div 常量 %s 包含 %d 个非正数，log2 后可能出现 -inf/nan",
                        inp,
                        non_positive,
                    )
                arr = np.log2(arr)
                list_definition = format_array_no_decimal(arr)
            output_func(f"{list_name} = [\"{str(np_dtype)}\", {list_definition}]")
            constants.append(list_name)
    # 没有被调用的数组不用生成--死代码消除
    # for attr in node.attribute:
    #     if is_exportable_attribute(attr):
    #         list_name = generate_list_name(node, attr.name, node_counter)
    #         list_definition = generate_attribute_flattened_list_definition(attr)
    #         output_func(f"{list_name} = {list_definition}")
    #         constants.append(list_name)
    
    return constants, shape_map

def main():
    _configure_logging()
    parser = argparse.ArgumentParser(description='ONNX模型参数提取工具--修复常量名称匹配问题')
    parser.add_argument('-i', '--input', required=True, help='输入ONNX模型文件路径')
    parser.add_argument('-o', '--output', help='输出结果文件路径（可选）')
    parser.add_argument(
        '-c',
        '--checkmodel',
        nargs='?',
        const=True,
        default=False,
        type=_parse_bool_flag,
        help='检查onnx模型有效性--可选',
    )
    parser.add_argument('-f', '--function', default='main_graph', help='自定义主图函数名称--默认: main_graph')
    parser.add_argument('--fusion-config', default=None, help='融合规则 TOML 配置文件路径（可选）')
    args = parser.parse_args()

    # main flow
    try:
        # main flow process
        dfs_traverse_onnx(args.input, args.output, args.checkmodel, args.function, args.fusion_config)
    except FileNotFoundError as e:
        print(f"文件不存在: {e.filename or e}", file=sys.stderr)
        sys.exit(1)
    except onnx.checker.ValidationError as e:
        print(f"模型验证错误: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"发生未知错误: {e}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
