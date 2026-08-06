import json
import os

from onnx import numpy_helper
from onnx_loader import extract_all_tensor_shapes
from tensor_utils import (
    conv_dw2d_packed_w_name,
    conv2d_packed_b_name,
    conv_pw1d_packed_b_name,
    conv_pw2d_packed_b_name,
    describe_conv_pack,
    fc_packed_b_name,
    gemm_kn_padded_b_name,
    is_exportable_attribute,
    is_gemm_aligned_for_gemm_i8,
    is_packable_dw2d_conv_w,
    is_packable_conv2d_conv_b,
    is_packable_fc_b,
    is_packable_pw1d_conv_b,
    is_packable_pw2d_conv_b,
    should_kn_pad_gemm_b,
    get_attribute_value,
    sanitize_name,
)


def _initializer_num_elements(initializer):
    """Return the number of scalar values stored in an ONNX initializer."""
    if not initializer.dims:
        return 1
    total = 1
    for dim in initializer.dims:
        total *= dim
    return total


def _positive_initializer_shape(initializer):
    values = [int(value) for value in numpy_helper.to_array(initializer).flatten()]
    return values if values and all(value > 0 for value in values) else None


def _reshape_target_shape(node, initializer_map):
    if len(node.input) < 2 or node.input[1] not in initializer_map:
        return None
    return _positive_initializer_shape(initializer_map[node.input[1]])


def _infer_input_shape_from_reshape(model, nodes, initializer_map, safe_input_name):
    for node in nodes:
        if node.op_type != "Kui_Reshape" or len(node.input) < 2:
            continue
        if sanitize_name(node.input[0]) != safe_input_name:
            continue
        target_shape = _reshape_target_shape(node, initializer_map)
        if target_shape:
            return target_shape
    return None


def _node_input_shape(node, input_shapes, index=0):
    if len(node.input) <= index:
        return None
    name = node.input[index]
    safe_name = sanitize_name(name)
    return input_shapes.get(name) or input_shapes.get(safe_name)


def _packed_conv_kernel_name(node, const_name, initializer, input_shapes, initializer_map=None):
    a_shape = _node_input_shape(node, input_shapes, 0)
    kernel_name = node.input[1] if len(node.input) > 1 else None
    if is_packable_dw2d_conv_w(node, kernel_name, initializer, a_shape, initializer_map=initializer_map):
        return conv_dw2d_packed_w_name(const_name)
    if is_packable_conv2d_conv_b(node, kernel_name, initializer, a_shape):
        return conv2d_packed_b_name(const_name)
    if is_packable_pw1d_conv_b(node, kernel_name, initializer, a_shape):
        return conv_pw1d_packed_b_name(const_name)
    if is_packable_pw2d_conv_b(node, kernel_name, initializer, a_shape):
        return conv_pw2d_packed_b_name(const_name)
    return const_name


def _packed_fc_weight_name(node, const_name, initializer):
    if len(node.input) > 1 and is_packable_fc_b(node, node.input[1], initializer):
        return fc_packed_b_name(const_name)
    return const_name


def _ensure_reshape_data_dims(node, input_vars, initializer_map):
    if node.op_type != "Kui_Reshape" or not input_vars:
        return
    data_name = _first_call_arg_name(input_vars)
    if not data_name or _parse_call_dims(input_vars[0]):
        return
    target_shape = _reshape_target_shape(node, initializer_map)
    if not target_shape:
        return
    shape_to_use = _normalize_shape_for_op("Kui_Reshape", target_shape)
    input_vars[0] = data_name + ", " + ", ".join(str(dim) for dim in shape_to_use)


def _normalize_shape_for_op(op_type, shape):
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
    if op_type in ("Kui_Softmax", "Kui_LayerNormalization"):
        if len(shape_to_use) >= 2:
            rows = 1
            for dim in shape_to_use[:-1]:
                rows *= dim
            return [rows, shape_to_use[-1]]
        return [1, shape_to_use[0]] if shape_to_use else [1, 1]
    return shape_to_use


def _resolve_node_inputs(
    node,
    node_counter,
    initializer_map,
    node_outputs,
    model_inputs,
    input_shapes,
    constant_shape,
    generate_list_name,
):
    input_vars = []
    matrices = []

    for idx, inp in enumerate(node.input):
        if not inp:
            continue
        inp_fixed = sanitize_name(inp)

        if node.op_type in ("Kui_Gemm", "Kui_Gemm_NoBias"):
            if inp in initializer_map:
                initializer = initializer_map[inp]
                const_name = generate_list_name(node, initializer.name, node_counter)
                shape = constant_shape.get(const_name)
                call_name = gemm_kn_padded_b_name(const_name) if should_kn_pad_gemm_b(node, inp, initializer, matrices[0] if matrices else None) else const_name
                if shape:
                    input_vars.append(f"{call_name}")
                    matrices.append(shape)
                else:
                    input_vars.append(call_name)
            elif inp in node_outputs:
                shape_node_in = input_shapes.get(inp)
                if shape_node_in:
                    input_vars.append(f"{node_outputs[inp]}")
                    matrices.append(shape_node_in)
                else:
                    input_vars.append(node_outputs[inp])
            elif inp in model_inputs:
                shape_node_in = input_shapes.get(inp)
                if shape_node_in:
                    input_vars.append(f"{inp}")
                    matrices.append(shape_node_in)
                else:
                    input_vars.append(inp)
            elif inp_fixed in model_inputs:
                shape_node_in = input_shapes.get(inp_fixed)
                if shape_node_in:
                    input_vars.append(f"{inp_fixed}")
                    matrices.append(shape_node_in)
                else:
                    input_vars.append(inp_fixed)
            else:
                input_vars.append(f"UNKNOWN_INPUT_{inp}")
            continue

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
                    call_name = _packed_conv_kernel_name(node, const_name, initializer, input_shapes, initializer_map)
                    while len(shape_to_use) < 4:
                        shape_to_use = shape_to_use[:-1] + [1] + shape_to_use[-1:]
                    shape_str = ", ".join(str(dim) for dim in shape_to_use)
                    input_vars.append(f"{call_name}, {shape_str}")
                elif node.op_type in ("Kui_Conv", "Kui_Conv_NoBias") and idx > 1:
                    total = 1
                    for d in shape_to_use:
                        total *= d
                    input_vars.append(f"{const_name}, {total}")
                else:
                    call_name = _packed_fc_weight_name(node, const_name, initializer) if idx == 1 else const_name
                    shape_to_use = _normalize_shape_for_op(node.op_type, shape_to_use)
                    shape_str = ", ".join(str(dim) for dim in shape_to_use)
                    input_vars.append(f"{call_name}, {shape_str}")
            else:
                input_vars.append(const_name)
        elif inp in node_outputs:
            shape_node_in = input_shapes.get(inp)
            if shape_node_in:
                shape_to_use = list(shape_node_in)
                shape_to_use = _normalize_shape_for_op(node.op_type, shape_to_use)
                shape_node_in_str = ", ".join(str(dim) for dim in shape_to_use)
                input_vars.append(f"{node_outputs[inp]}, {shape_node_in_str}")
            else:
                input_vars.append(node_outputs[inp])
        elif inp in model_inputs:
            shape_node_in = input_shapes.get(inp)
            if shape_node_in:
                shape_to_use = list(shape_node_in)
                shape_to_use = _normalize_shape_for_op(node.op_type, shape_to_use)
                shape_node_in_str = ", ".join(str(dim) for dim in shape_to_use)
                input_vars.append(f"{inp}, {shape_node_in_str}")
            else:
                input_vars.append(inp)
        elif inp_fixed in model_inputs:
            shape_node_in = input_shapes.get(inp_fixed)
            if shape_node_in:
                shape_to_use = list(shape_node_in)
                shape_to_use = _normalize_shape_for_op(node.op_type, shape_to_use)
                shape_node_in_str = ", ".join(str(dim) for dim in shape_to_use)
                input_vars.append(f"{inp_fixed}, {shape_node_in_str}")
            else:
                input_vars.append(inp_fixed)
        else:
            input_vars.append(f"UNKNOWN_INPUT_{inp}")

    return input_vars, matrices


def _append_special_op_args(node, input_vars, matrices, logger, initializer_map=None):
    if node.op_type in ("Kui_Gemm", "Kui_Gemm_NoBias"):
        if len(matrices) < 2 or len(matrices[0]) < 2 or len(matrices[1]) < 2:
            logger.warning("Kui_Gemm 节点 %s shape 信息不足: matrices=%s，跳过维度附加", node.name, matrices)
            return

        trans_a = next((attr.i for attr in node.attribute if attr.name == "transA"), 0)
        trans_b = next((attr.i for attr in node.attribute if attr.name == "transB"), 0)

        a_rows, a_cols = matrices[0][0], matrices[0][1]
        b_rows, b_cols = matrices[1][0], matrices[1][1]

        M = a_cols if trans_a else a_rows
        K = a_rows if trans_a else a_cols
        N = b_rows if trans_b else b_cols
        k_from_b = b_cols if trans_b else b_rows

        if isinstance(K, int) and isinstance(k_from_b, int) and K != k_from_b:
            logger.warning(
                "Kui_Gemm 节点 %s K 维度不匹配: A 推导 K=%s, B 推导 K=%s (transA=%s, transB=%s)",
                node.name,
                K,
                k_from_b,
                trans_a,
                trans_b,
            )

        if node.op_type == "Kui_Gemm_NoBias":
            S = matrices[2][0] if len(matrices) > 2 and len(matrices[2]) > 0 else 1
        elif len(matrices) > 3 and len(matrices[3]) > 0:
            S = matrices[3][0]
        else:
            S = 1
        input_vars.extend(str(x) for x in [M, K, N, S])
        return

    if node.op_type == "Kui_Conv":
        strides = next((list(attr.ints) for attr in node.attribute if attr.name == "strides"), [1, 1])
        pads = next((list(attr.ints) for attr in node.attribute if attr.name == "pads"), [0, 0, 0, 0])
        stride_val = strides[0]
        pad_H = pads[0] if len(pads) > 0 else 0
        pad_W = pads[1] if len(pads) > 1 else pad_H
        if len(input_vars) >= 3:
            input_vars.insert(3, f"{stride_val}, {pad_H}, {pad_W}")
        else:
            logger.warning(
                "Kui_Conv 节点 %s input_vars 数量不足(%d)，无法插入 stride/pad_H/pad_W",
                node.name,
                len(input_vars),
            )
        return

    if node.op_type == "Kui_Conv_NoBias":
        strides = next((list(attr.ints) for attr in node.attribute if attr.name == "strides"), [1, 1])
        pads = next((list(attr.ints) for attr in node.attribute if attr.name == "pads"), [0, 0, 0, 0])
        stride_val = strides[0]
        pad_H = pads[0] if len(pads) > 0 else 0
        pad_W = pads[1] if len(pads) > 1 else pad_H
        if len(input_vars) >= 2:
            input_vars.insert(2, f"{stride_val}, {pad_H}, {pad_W}")
        else:
            logger.warning(
                "Kui_Conv_NoBias 节点 %s input_vars 数量不足(%d)，无法插入 stride/pad_H/pad_W",
                node.name,
                len(input_vars),
            )
        return

    if node.op_type == "Kui_Reshape":
        _ensure_reshape_data_dims(node, input_vars, initializer_map or {})
        return

    if node.op_type == "Kui_Gather":
        _normalize_gather_args(node, input_vars, logger)
        return

    if node.op_type == "Kui_Slice":
        _normalize_slice_args(node, input_vars, initializer_map or {}, logger)
        return

    if node.op_type == "Kui_Transpose":
        _normalize_transpose_args(node, input_vars, logger)
        return

    if node.op_type == "Kui_Add":
        input_vars[:] = _normalize_add_args(node, input_vars, initializer_map or {})
        return


def _get_int_attr(node, name, default):
    return next((attr.i for attr in node.attribute if attr.name == name), default)


def _product(values):
    total = 1
    for value in values:
        total *= value
    return total


def _normalize_gather_args(node, input_vars, logger=None):
    if len(input_vars) < 2:
        raise ValueError(f"Kui_Gather 节点 {node.name} 参数不足({len(input_vars)})")

    axis = _get_int_attr(node, "axis", 0)
    input_dims = _parse_call_dims(input_vars[0])
    data_name = _first_call_arg_name(input_vars)
    if not data_name or not input_dims:
        raise ValueError(f"Kui_Gather 节点 {node.name} shape 信息不足: {input_vars[0]}")
    if axis < 0:
        axis += len(input_dims)
    if axis < 0 or len(input_dims) <= axis:
        raise ValueError(f"Kui_Gather 节点 {node.name} axis 越界: axis={axis}, shape={input_dims}")
    outer = _product(input_dims[:axis]) if axis > 0 else 1
    axis_dim = input_dims[axis]
    inner = _product(input_dims[axis + 1:]) if axis + 1 < len(input_dims) else 1
    input_vars[0] = f"{data_name}, {outer}, {axis_dim}, {inner}, 1"


def _initializer_int_values(initializer):
    return [int(value) for value in numpy_helper.to_array(initializer).flatten()]


def _normalize_slice_args(node, input_vars, initializer_map, logger=None):
    if len(input_vars) < 3:
        raise ValueError(f"Kui_Slice 节点 {node.name} 参数不足({len(input_vars)})")

    input_dims = _parse_call_dims(input_vars[0])
    data_name = _first_call_arg_name(input_vars)
    if not data_name or not input_dims:
        raise ValueError(f"Kui_Slice 节点 {node.name} shape 信息不足: {input_vars[0]}")

    axis = 0
    if len(node.input) > 3 and node.input[3] in initializer_map:
        axes = _initializer_int_values(initializer_map[node.input[3]])
        if axes:
            axis = axes[0]
    if axis < 0:
        axis += len(input_dims)
    if axis < 0 or len(input_dims) <= axis:
        raise ValueError(f"Kui_Slice 节点 {node.name} axis 越界: axis={axis}, shape={input_dims}")

    outer = _product(input_dims[:axis]) if axis > 0 else 1
    axis_dim = input_dims[axis]
    inner = _product(input_dims[axis + 1:]) if axis + 1 < len(input_dims) else 1
    input_vars[0] = f"{data_name}, {outer}, {axis_dim}, {inner}, 1"


def _normalize_transpose_args(node, input_vars, logger=None):
    if not input_vars:
        raise ValueError(f"Kui_Transpose 节点 {node.name} 参数不足")

    input_dims = _parse_call_dims(input_vars[0])
    data_name = _first_call_arg_name(input_vars)
    if not data_name or not input_dims:
        raise ValueError(f"Kui_Transpose 节点 {node.name} shape 信息不足: {input_vars[0]}")

    rank = len(input_dims)
    perm = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), list(reversed(range(rank))))
    if len(perm) != rank:
        raise ValueError(f"Kui_Transpose 节点 {node.name} perm/rank 不匹配: perm={perm}, shape={input_dims}")

    dims5 = list(input_dims) + [1] * (5 - rank)
    full_perm = list(perm) + list(range(rank, 5))
    args = dims5 + [rank] + full_perm
    input_vars[0] = f"{data_name}, {', '.join(str(x) for x in args)}"


def _parse_call_arg(arg_text):
    """Parse call arg string like 'x, 1, 4, 64' into ('x', [1, 4, 64])."""
    parts = [part.strip() for part in arg_text.split(",") if part.strip()]
    if not parts:
        return None, None

    dims = []
    for dim_text in parts[1:]:
        try:
            dims.append(int(dim_text, 0))
        except ValueError:
            return parts[0], None
    return parts[0], dims


def _format_call_arg(var_name, dims):
    if dims:
        return f"{var_name}, {', '.join(str(dim) for dim in dims)}"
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
    Convert full-tensor elementwise calls to the same NCHW wrappers used by extra.py.
    """
    parsed = [_parse_call_arg(value) for value in input_vars]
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
        output_dims = tensor_shapes.get(node.output[0]) if tensor_shapes and node.output else None
        dims_for_nchw = output_dims or tensor_dims
        if dims_for_nchw is None:
            return node.op_type, input_vars

        nchw = _shape_to_nchw(dims_for_nchw)
        rhs_n = _shape_total(rhs_dims) if rhs_dims else 1
        return f"{node.op_type}_NCHW", [
            _format_call_arg(tensor_name, nchw),
            _format_call_arg(rhs_name, [rhs_n]),
        ]

    if node.op_type == "Kui_Div":
        if len(parsed) != 2 or len(node_inputs) != 2:
            return node.op_type, input_vars

        is_init = [inp in initializer_map for inp in node_inputs]
        if not (not is_init[0] and is_init[1]):
            return node.op_type, input_vars

        tensor_name, tensor_dims = parsed[0]
        scale_name, scale_dims = parsed[1]
        output_dims = tensor_shapes.get(node.output[0]) if tensor_shapes and node.output else None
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
        output_dims = tensor_shapes.get(node.output[0]) if tensor_shapes and node.output else None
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


def _normalize_add_args(node, input_vars, initializer_map):
    if node.op_type != "Kui_Add" or len(input_vars) != 2:
        return input_vars

    parsed = [_parse_call_arg(value) for value in input_vars]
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

    if len(peer_dims) < 3:
        return input_vars
    if len(const_dims) == 0 or len(const_dims) >= len(peer_dims):
        return input_vars

    normalized = list(input_vars)
    normalized[const_idx] = _format_call_arg(const_name, [1] * (len(peer_dims) - len(const_dims)) + const_dims)
    return normalized


def _emit_node_expr(node, op_name, input_vars, node_outputs, model_outputs, output_func, emitted_names=None, logger=None):
    final_output_vars = [
        sanitize_name(out) if out in model_outputs else sanitize_name(node_outputs.get(out, f"output_{out}"))
        for out in node.output
    ]
    if not final_output_vars:
        raise NotImplementedError(f"节点 {node.name or node.op_type} 没有输出，当前前端调用只支持单结果")
    if len(final_output_vars) > 1:
        raise NotImplementedError(
            f"节点 {node.name or node.op_type} 有 {len(final_output_vars)} 个输出，当前前端调用只支持单结果"
        )
    emitted_output_vars = final_output_vars
    if emitted_names is not None:
        emitted_names.update(emitted_output_vars)

    op_expr = f"{', '.join(emitted_output_vars)} = {op_name}({', '.join(input_vars)})"

    attrs = []
    for attr in node.attribute:
        if is_exportable_attribute(attr):
            attrs.append(f"{attr.name}={get_attribute_value(attr)}")

    if attrs:
        output_func(f"    # attrs: {', '.join(attrs)}")
    output_func(f"    {op_expr}")
    return emitted_output_vars

def _first_call_arg_name(input_vars):
    if not input_vars:
        return None
    name, _ = _parse_call_arg(input_vars[0])
    return name

def _parse_call_dims(arg_text):
    _, dims = _parse_call_arg(arg_text)
    return dims or []

def _is_depthwise_conv_call(input_vars):
    if len(input_vars) < 2:
        return False
    input_dims = _parse_call_dims(input_vars[0])
    kernel_dims = _parse_call_dims(input_vars[1])
    if len(input_dims) < 4 or len(kernel_dims) < 4:
        return False
    in_c = input_dims[1]
    out_c, kernel_c, kernel_h, kernel_w = kernel_dims[:4]
    return kernel_c == 1 and out_c == in_c and kernel_h == kernel_w


def _specialized_conv_op(op_name, input_vars):
    if op_name not in ("Kui_Conv", "Kui_Conv_NoBias") or len(input_vars) < 2:
        return op_name

    input_dims = _parse_call_dims(input_vars[0])
    kernel_dims = _parse_call_dims(input_vars[1])
    if len(input_dims) < 4 or len(kernel_dims) < 4:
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

def _should_emit_conv_nofree(op_name, input_vars, alias_roots):
    if op_name not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return None
    input_name = _first_call_arg_name(input_vars)
    if input_name not in alias_roots or not _is_depthwise_conv_call(input_vars):
        return None
    if op_name == "Kui_Conv":
        return "Kui_Conv_NoFree"
    return "Kui_Conv_NoBias_NoFree"

def _should_emit_gemm_aligned(node, initializer_map, matrices):
    if node.op_type != "Kui_Gemm" or len(node.input) <= 1 or not matrices:
        return False
    b_name = node.input[1]
    return b_name in initializer_map and is_gemm_aligned_for_gemm_i8(node, b_name, initializer_map[b_name], matrices[0])


def _should_emit_gemm_kn_padded_b(node, initializer_map, matrices):
    if node.op_type != "Kui_Gemm" or len(node.input) <= 1:
        return False
    b_name = node.input[1]
    a_shape = matrices[0] if matrices else None
    return b_name in initializer_map and should_kn_pad_gemm_b(node, b_name, initializer_map[b_name], a_shape)


def _should_emit_dw2d_packed_w(node, initializer_map, input_shapes):
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias") or len(node.input) <= 1:
        return False
    kernel_name = node.input[1]
    a_shape = _node_input_shape(node, input_shapes, 0)
    return (
        kernel_name in initializer_map
        and is_packable_dw2d_conv_w(
            node,
            kernel_name,
            initializer_map[kernel_name],
            a_shape,
            initializer_map=initializer_map,
        )
    )


def _should_emit_conv2d_packed_b(node, initializer_map, input_shapes):
    if node.op_type != "Kui_Conv" or len(node.input) <= 1:
        return False
    kernel_name = node.input[1]
    a_shape = _node_input_shape(node, input_shapes, 0)
    return kernel_name in initializer_map and is_packable_conv2d_conv_b(node, kernel_name, initializer_map[kernel_name], a_shape)


def _should_emit_pw1d_packed_b(node, initializer_map, input_shapes):
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias") or len(node.input) <= 1:
        return False
    kernel_name = node.input[1]
    a_shape = _node_input_shape(node, input_shapes, 0)
    return kernel_name in initializer_map and is_packable_pw1d_conv_b(node, kernel_name, initializer_map[kernel_name], a_shape)


def _should_emit_pw2d_packed_b(node, initializer_map, input_shapes):
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias") or len(node.input) <= 1:
        return False
    kernel_name = node.input[1]
    a_shape = _node_input_shape(node, input_shapes, 0)
    return kernel_name in initializer_map and is_packable_pw2d_conv_b(node, kernel_name, initializer_map[kernel_name], a_shape)


def _should_emit_fc_packed_b(node, initializer_map):
    if node.op_type != "Kui_FC" or len(node.input) <= 1:
        return False
    b_name = node.input[1]
    return b_name in initializer_map and is_packable_fc_b(node, b_name, initializer_map[b_name])


def _with_packed_conv_op(op_name, node, initializer_map, input_shapes):
    if _should_emit_dw2d_packed_w(node, initializer_map, input_shapes):
        if op_name == "Kui_Conv_NoFree":
            return "Kui_Conv_NoFree_PackedW"
        if op_name == "Kui_Conv_NoBias_NoFree":
            return "Kui_Conv_NoBias_NoFree_PackedW"
        if op_name == "Kui_Conv_DW2D":
            return "Kui_Conv_DW2D_PackedW"
        if op_name == "Kui_Conv_NoBias_DW2D":
            return "Kui_Conv_NoBias_DW2D_PackedW"
    if _should_emit_conv2d_packed_b(node, initializer_map, input_shapes):
        if op_name == "Kui_Conv_2D":
            return "Kui_Conv_2D_PackedB"
        if op_name == "Kui_Conv_NoBias_2D":
            return "Kui_Conv_NoBias_2D_PackedB"
    if _should_emit_pw1d_packed_b(node, initializer_map, input_shapes):
        if op_name == "Kui_Conv_PW1D":
            return "Kui_Conv_PW1D_PackedB"
        if op_name == "Kui_Conv_NoBias_PW1D":
            return "Kui_Conv_NoBias_PW1D_PackedB"
    if _should_emit_pw2d_packed_b(node, initializer_map, input_shapes):
        if op_name == "Kui_Conv_PW2D":
            return "Kui_Conv_PW2D_PackedB"
        if op_name == "Kui_Conv_NoBias_PW2D":
            return "Kui_Conv_NoBias_PW2D_PackedB"
    return op_name


def _log_conv_pack_report(node, specialized_op, final_op, initializer_map, input_shapes, logger):
    if logger is None or node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias") or len(node.input) <= 1:
        return
    kernel_name = node.input[1]
    if kernel_name not in initializer_map:
        return
    report = describe_conv_pack(
        node,
        kernel_name,
        initializer_map[kernel_name],
        _node_input_shape(node, input_shapes, 0),
        initializer_map,
    )
    logger.info(
        "conv pack report: op=%s input_shape=%s kernel_shape=%s specialized_op=%s final_op=%s packable=%s reason=%s packed_bytes=%s estimated_static_bytes=%s budget_bytes=%s",
        node.op_type,
        report.get("input_shape"),
        report.get("kernel_shape"),
        specialized_op,
        final_op,
        report.get("packable"),
        report.get("reason"),
        report.get("packed_bytes"),
        report.get("estimated_static_bytes"),
        report.get("budget_bytes"),
    )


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


def _build_graph_io(model, filtered_names, safe_model_outputs, input_shapes, func_name, nodes=None, initializer_map=None):
    graph_io = {
        "function": func_name,
        "inputs": [],
        "outputs": [],
    }

    for name in filtered_names:
        original_name = next((t.name for t in model.graph.input if sanitize_name(t.name) == name), name)
        shape = input_shapes.get(original_name) or input_shapes.get(name)
        if not shape and nodes is not None and initializer_map is not None:
            shape = _infer_input_shape_from_reshape(model, nodes, initializer_map, name)
        graph_io["inputs"].append(
            {
                "name": name,
                "shape": shape if shape else None,
            }
        )

    for name in safe_model_outputs:
        original_name = next((t.name for t in model.graph.output if sanitize_name(t.name) == name), name)
        shape = input_shapes.get(original_name) or input_shapes.get(name)
        graph_io["outputs"].append(
            {
                "name": name,
                "shape": shape if shape else None,
            }
        )

    return graph_io


def generate_main_graph_function(
    model,
    nodes,
    node_outputs,
    initializer_map,
    all_constants,
    output_func,
    node_to_counter,
    constant_shape,
    func_name,
    output_path=None,
    extra_shapes=None,
    generate_list_name=None,
    get_node_identifier=None,
    logger=None,
):
    """生成 main_graph 函数定义, 按照DFS遍历顺序生成节点操作表达式"""
    output_func("\n\n# ======================================")
    output_func("# 模型计算图的函数定义")
    output_func("# ======================================")

    model_inputs = [sanitize_name(tensor.name) for tensor in model.graph.input]
    model_input_names = [
        sanitize_name(name) for name in (list(model_inputs.keys()) if isinstance(model_inputs, dict) else model_inputs)
    ]
    filtered_names = [name for name in model_input_names if name and name not in initializer_map]
    params_str = ", ".join(filtered_names)
    output_func(f"def {func_name}({params_str}):")
    output_func("    # 按照DFS遍历顺序定义模型计算流程")

    input_shapes = extract_all_tensor_shapes(model)
    if extra_shapes:
        input_shapes.update(extra_shapes)

    model_outputs = [tensor.name for tensor in model.graph.output]
    emitted_names = set(filtered_names)
    alias_roots = {name: name for name in filtered_names}

    for node in nodes:
        node_id = get_node_identifier(node)
        node_counter = node_to_counter.get(node_id, 1)

        input_vars, matrices = _resolve_node_inputs(
            node=node,
            node_counter=node_counter,
            initializer_map=initializer_map,
            node_outputs=node_outputs,
            model_inputs=model_inputs,
            input_shapes=input_shapes,
            constant_shape=constant_shape,
            generate_list_name=generate_list_name,
        )

        _append_special_op_args(node, input_vars, matrices, logger, initializer_map)

        op_name = node.op_type
        if op_name in ("Kui_Mul", "Kui_Add", "Kui_Div", "Kui_Clip"):
            op_name, input_vars = _format_nchw_elementwise_call(node, input_vars, initializer_map, input_shapes)

        if _should_emit_gemm_aligned(node, initializer_map, matrices):
            op_name = "Kui_Gemm_Aligned"
        elif _should_emit_gemm_kn_padded_b(node, initializer_map, matrices):
            op_name = "Kui_Gemm_PackedB"

        borrowed_op_name = _should_emit_conv_nofree(op_name, input_vars, alias_roots)
        if borrowed_op_name:
            op_name = borrowed_op_name

        if op_name == "Kui_Concat":
            op_name = f"{op_name}{len(input_vars)}"
        else:
            specialized_op_name = _specialized_conv_op(op_name, input_vars)
            op_name = _with_packed_conv_op(specialized_op_name, node, initializer_map, input_shapes)
            _log_conv_pack_report(node, specialized_op_name, op_name, initializer_map, input_shapes, logger)

        if _should_emit_fc_packed_b(node, initializer_map):
            op_name = "Kui_FC_PackedB"

        emitted_output_vars = _emit_node_expr(
            node,
            op_name,
            input_vars,
            node_outputs,
            model_outputs,
            output_func,
            emitted_names,
            logger,
        )
        first_input_name = _first_call_arg_name(input_vars)
        if _op_aliases_first_input(op_name) and first_input_name in alias_roots:
            for output_var in emitted_output_vars:
                alias_roots[output_var] = alias_roots[first_input_name]
        else:
            for output_var in emitted_output_vars:
                alias_roots.pop(output_var, None)

    safe_model_outputs = [sanitize_name(name) for name in model_outputs]
    returned_model_outputs = [name for name in safe_model_outputs if name in emitted_names]
    dropped_model_outputs = [name for name in safe_model_outputs if name not in emitted_names]
    if dropped_model_outputs and logger:
        logger.warning("跳过未生成的模型输出: %s", ", ".join(dropped_model_outputs))
    if not returned_model_outputs:
        returned_model_outputs = safe_model_outputs

    output_func("\n    # 返回模型输出")
    if len(returned_model_outputs) == 1:
        output_func(f"    return {returned_model_outputs[0]}")
    else:
        output_func(f"    return {', '.join(returned_model_outputs)}")

    graph_io = _build_graph_io(model, filtered_names, returned_model_outputs, input_shapes, func_name, nodes, initializer_map)

    if output_path is None:
        if logger:
            logger.warning("output_path 未指定，跳过 graph_io.json 生成")
        return

    gen_output_path = os.path.dirname(output_path)
    graph_io_filename = (
        f"{gen_output_path}/{func_name}_graph_io.json" if gen_output_path else f"test/{func_name}_graph_io.json"
    )
    with open(graph_io_filename, "w", encoding="utf-8") as f:
        json.dump(graph_io, f, indent=4, ensure_ascii=False)

    logger.info("%s 已生成，内容: %s", graph_io_filename, graph_io)
