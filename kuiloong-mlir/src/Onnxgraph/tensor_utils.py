import os

import numpy as np
import onnx
from onnx import TensorProto

# 定义用于替换 -inf 的实际数值
REPLACE_NEG_INF = -1e30
# 浮点数格式化精度
FLOAT_PRECISION = 8


def format_array_no_decimal(arr):
    def convert(x):
        if np.isclose(x, round(x)):
            return int(round(x))
        return float(x)

    return [convert(x) for x in arr.flatten()]


def format_float(value):
    """格式化浮点数，禁用科学计数法"""
    if np.isinf(value) or np.isnan(value):
        return str(value)
    text = f"{value:.{FLOAT_PRECISION}f}"
    if "." in text:
        return text.rstrip("0").rstrip(".")
    return text


def generate_flattened_list_definition(initializer):
    try:
        np_array = onnx.numpy_helper.to_array(initializer)
        np_array = np.where(np_array == -np.inf, REPLACE_NEG_INF, np_array)
        flattened = np_array.flatten()
        return "[" + ", ".join([format_float(v) for v in flattened]) + "]"
    except Exception as e:
        return f"[]  # 无法解析张量值: {str(e)}"


def get_node_int_attribute(node, name, default=0):
    return next((attr.i for attr in node.attribute if attr.name == name), default)


def gemm_kn_padded_b_name(const_name):
    return f"{const_name}_kn_padded"


def packed_weight_name(const_name, suffix):
    return f"{const_name}_{suffix}"


def conv_dw2d_packed_w_name(const_name):
    return packed_weight_name(const_name, "dw2d_packedw")


def conv_pw1d_packed_b_name(const_name):
    return packed_weight_name(const_name, "pw1d_kn_padded")


def conv_pw2d_packed_b_name(const_name):
    return packed_weight_name(const_name, "pw2d_kn_padded")


def conv2d_packed_b_name(const_name):
    return packed_weight_name(const_name, "conv2d_ic_k_oc")


def fc_packed_b_name(const_name):
    return packed_weight_name(const_name, "fc_kn_padded")


def _round_up(value, block):
    return ((value + block - 1) // block) * block


def _env_int(name, default):
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        parsed = int(value, 0)
    except ValueError:
        return default
    return parsed if parsed >= 0 else default


def _env_flag(name):
    value = os.environ.get(name)
    if value is None:
        return False
    return value.strip().lower() not in ("", "0", "false", "no", "off")


def _conv_pack_disabled():
    return _env_flag("KUILOONG_DISABLE_CONV_PACK")


def normalize_conv_input_shape(shape):
    if not shape:
        return None
    shape_to_use = list(shape)
    while len(shape_to_use) < 4:
        shape_to_use = shape_to_use[:-1] + [1] + shape_to_use[-1:]
    if len(shape_to_use) > 4:
        leading = 1
        for dim in shape_to_use[:-3]:
            leading *= dim
        shape_to_use = [leading] + shape_to_use[-3:]
    return shape_to_use


def normalize_conv_kernel_shape(shape):
    if not shape:
        return None
    shape_to_use = list(shape)
    if len(shape_to_use) == 3:
        shape_to_use = shape_to_use[:2] + [1] + shape_to_use[2:]
    return shape_to_use


def _tensor_num_elements(initializer):
    total = 1
    for dim in initializer.dims:
        total *= int(dim)
    return total


def _tensor_element_size(data_type):
    sizes = {
        TensorProto.FLOAT: 4,
        TensorProto.UINT8: 1,
        TensorProto.INT8: 1,
        TensorProto.UINT16: 2,
        TensorProto.INT16: 2,
        TensorProto.INT32: 4,
        TensorProto.INT64: 8,
        TensorProto.STRING: 0,
        TensorProto.BOOL: 1,
        TensorProto.FLOAT16: 2,
        TensorProto.DOUBLE: 8,
        TensorProto.UINT32: 4,
        TensorProto.UINT64: 8,
        TensorProto.COMPLEX64: 8,
        TensorProto.COMPLEX128: 16,
    }
    bfloat16 = getattr(TensorProto, "BFLOAT16", None)
    if bfloat16 is not None:
        sizes[bfloat16] = 2
    return sizes.get(data_type)


def initializer_nbytes(initializer):
    element_size = _tensor_element_size(initializer.data_type)
    if element_size is not None:
        return _tensor_num_elements(initializer) * element_size
    try:
        return onnx.numpy_helper.to_array(initializer).nbytes
    except Exception:
        return 0


def _initializer_map_nbytes(initializer_map):
    return sum(initializer_nbytes(initializer) for initializer in (initializer_map or {}).values())


def _dw2d_static_budget_bytes():
    total_budget = _env_int("KUILOONG_CONV_PACK_STATIC_BUDGET_BYTES", 24 * 1024)
    code_reserve = _env_int("KUILOONG_CONV_PACK_CODE_RESERVE_BYTES", 8 * 1024)
    if code_reserve >= total_budget:
        return 0
    return total_budget - code_reserve


def _dw2d_packed_w_bytes(out_c, kernel_h=3, kernel_w=3, block=16):
    return int(out_c) * int(kernel_h) * int(kernel_w) * block


def _pw_packed_b_bytes(in_c, out_c, block=16):
    k_pad = _round_up(in_c, block)
    tile_oc = _pw1d_tile_oc(in_c, out_c, block)
    packed = 0
    for oc_base in range(0, out_c, tile_oc):
        tile_n = min(tile_oc, out_c - oc_base)
        packed += k_pad * _round_up(tile_n, block)
    return packed


def _dwconv_output_shape(in_h, in_w, stride, padding):
    if in_h <= 0 or in_w <= 0 or stride <= 0 or padding < 0:
        return None
    if stride == 2 and padding == 0:
        return (in_h - 1) // stride + 1, (in_w - 1) // stride + 1
    numerator_h = in_h + 2 * padding - 3
    numerator_w = in_w + 2 * padding - 3
    if numerator_h < 0 or numerator_w < 0:
        return None
    return numerator_h // stride + 1, numerator_w // stride + 1


def _padding_npu_output_pitch(out_w, block=16):
    return _round_up(out_w, block)


def _padding_npu_input_pitch(in_w, out_w_pitch, kernel_w, stride, padding, block=16):
    required = (out_w_pitch - 1) * stride + kernel_w
    available = in_w + 2 * padding
    return _round_up(max(required, available), block)


def _dwconv_calc_scratch_bytes_for_tile_c(in_c, in_h, in_w, stride, padding, tile_c,
                                          scratch_limit=32 * 1024, tile_out_h=2, block=16):
    out_shape = _dwconv_output_shape(in_h, in_w, stride, padding)
    if tile_c <= 0 or out_shape is None:
        return scratch_limit + 1
    out_h, out_w = out_shape
    out_w_pitch = _padding_npu_output_pitch(out_w, block)
    input_w_pitch = _padding_npu_input_pitch(in_w, out_w_pitch, 3, stride, padding, block)
    row_step = block // 2 if stride == 2 else block
    max_tile_out_h = tile_out_h
    if max_tile_out_h <= 0:
        return scratch_limit + 1
    if max_tile_out_h > out_h:
        max_tile_out_h = out_h
    max_tile_input_h = (max_tile_out_h - 1) * stride + 3
    tile_h_pitch = _round_up(max_tile_out_h, row_step) + block

    padded_bytes = tile_c * max_tile_input_h * input_w_pitch
    output_tmp_bytes = tile_c * tile_h_pitch * out_w_pitch
    kernel_tile_bytes = 9 * tile_c * block
    bias_tile_bytes = tile_c * block * 2
    output_compact_bytes = in_c * out_h * out_w
    return padded_bytes + output_tmp_bytes + kernel_tile_bytes + bias_tile_bytes + output_compact_bytes


def select_dwconv_tile_c(in_c, in_h, in_w, stride, padding,
                         scratch_limit=32 * 1024, preferred=32, block=16):
    if in_c <= 0:
        return 0
    preferred_tile_c = in_c if in_c <= 32 else preferred
    if preferred_tile_c > 32:
        preferred_tile_c = 32
    if preferred_tile_c > in_c:
        preferred_tile_c = in_c
    if preferred_tile_c <= 0:
        return 0

    if _dwconv_calc_scratch_bytes_for_tile_c(in_c, in_h, in_w, stride, padding,
                                             preferred_tile_c, scratch_limit) <= scratch_limit:
        return preferred_tile_c
    if preferred_tile_c > block and in_c > block:
        if _dwconv_calc_scratch_bytes_for_tile_c(in_c, in_h, in_w, stride, padding,
                                                 block, scratch_limit) <= scratch_limit:
            return block
    return 0


def _conv_stride_pad(node):
    strides = next((list(attr.ints) for attr in node.attribute if attr.name == "strides"), [1, 1])
    pads = next((list(attr.ints) for attr in node.attribute if attr.name == "pads"), [0, 0, 0, 0])
    stride = int(strides[0]) if strides else 1
    pad_h = int(pads[0]) if len(pads) > 0 else 0
    pad_w = int(pads[1]) if len(pads) > 1 else pad_h
    return stride, pad_h, pad_w


def _conv_pack_report(kind, packable, reason, input_shape=None, kernel_shape=None,
                      packed_bytes=0, estimated_static_bytes=None, budget_bytes=None):
    return {
        "kind": kind,
        "packable": packable,
        "reason": reason,
        "input_shape": input_shape,
        "kernel_shape": kernel_shape,
        "packed_bytes": packed_bytes,
        "estimated_static_bytes": estimated_static_bytes,
        "budget_bytes": budget_bytes,
    }


def _conv_kernel_shape(initializer):
    return [int(dim) for dim in initializer.dims]


def describe_dw2d_packed_w(node, input_name, initializer, input_shape=None, initializer_map=None,
                            block=16, max_packed_bytes=None):
    shape = normalize_conv_input_shape(input_shape)
    kernel_shape = _conv_kernel_shape(initializer)
    if _conv_pack_disabled():
        return _conv_pack_report("dw2d_packedw", False, "conv_pack_disabled", shape, kernel_shape)
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return _conv_pack_report("dw2d_packedw", False, "not_conv", shape, kernel_shape)
    if len(node.input) <= 1 or input_name != node.input[1]:
        return _conv_pack_report("dw2d_packedw", False, "not_kernel_input", shape, kernel_shape)
    if initializer.data_type != TensorProto.INT8:
        return _conv_pack_report("dw2d_packedw", False, "kernel_not_int8", shape, kernel_shape)
    if len(initializer.dims) != 4:
        return _conv_pack_report("dw2d_packedw", False, "kernel_rank_not_4", shape, kernel_shape)

    out_c, kernel_c, kernel_h, kernel_w = kernel_shape
    packed_bytes = _dw2d_packed_w_bytes(out_c, kernel_h, kernel_w, block)
    if out_c <= 0 or kernel_c != 1 or kernel_h != 3 or kernel_w != 3:
        return _conv_pack_report("dw2d_packedw", False, "not_dw2d_3x3", shape, kernel_shape, packed_bytes)
    if not shape or len(shape) < 4:
        return _conv_pack_report("dw2d_packedw", False, "missing_input_shape", shape, kernel_shape, packed_bytes)

    in_c, in_h, in_w = int(shape[1]), int(shape[2]), int(shape[3])
    if in_c != out_c:
        return _conv_pack_report("dw2d_packedw", False, "input_output_channel_mismatch", shape, kernel_shape, packed_bytes)
    if in_h <= 0 or in_w <= 0:
        return _conv_pack_report("dw2d_packedw", False, "invalid_input_hw", shape, kernel_shape, packed_bytes)

    stride, pad_h, pad_w = _conv_stride_pad(node)
    if pad_h != pad_w:
        return _conv_pack_report("dw2d_packedw", False, "asymmetric_padding", shape, kernel_shape, packed_bytes)
    if stride not in (1, 2):
        return _conv_pack_report("dw2d_packedw", False, "unsupported_stride", shape, kernel_shape, packed_bytes)
    if pad_h not in (0, 1):
        return _conv_pack_report("dw2d_packedw", False, "unsupported_padding", shape, kernel_shape, packed_bytes)
    if select_dwconv_tile_c(in_c, in_h, in_w, stride, pad_h) <= 0:
        return _conv_pack_report("dw2d_packedw", False, "tile_selection_failed", shape, kernel_shape, packed_bytes)

    if max_packed_bytes is not None:
        budget_bytes = max_packed_bytes
        estimated_static_bytes = packed_bytes
    else:
        budget_bytes = _dw2d_static_budget_bytes()
        if initializer_map is not None:
            estimated_static_bytes = (
                _initializer_map_nbytes(initializer_map)
                - initializer_nbytes(initializer)
                + packed_bytes
            )
        else:
            estimated_static_bytes = packed_bytes

    if estimated_static_bytes > budget_bytes:
        reason = f"static_budget_exceeded:{estimated_static_bytes}>{budget_bytes}"
        return _conv_pack_report(
            "dw2d_packedw",
            False,
            reason,
            shape,
            kernel_shape,
            packed_bytes,
            estimated_static_bytes,
            budget_bytes,
        )

    return _conv_pack_report(
        "dw2d_packedw",
        True,
        "ok",
        shape,
        kernel_shape,
        packed_bytes,
        estimated_static_bytes,
        budget_bytes,
    )


def is_packable_dw2d_conv_w(node, input_name, initializer, input_shape=None, block=16,
                            max_packed_bytes=None, initializer_map=None):
    return describe_dw2d_packed_w(
        node,
        input_name,
        initializer,
        input_shape,
        initializer_map=initializer_map,
        block=block,
        max_packed_bytes=max_packed_bytes,
    )["packable"]


def pack_dw2d_kernel_by_tile(values, channels, in_h, in_w, stride, padding, block=16):
    tile_c = select_dwconv_tile_c(channels, in_h, in_w, stride, padding, block=block)
    if tile_c <= 0:
        raise ValueError("invalid DW2D tile_C")
    packed = []
    for tile_c_base in range(0, channels, tile_c):
        current_tile_c = min(tile_c, channels - tile_c_base)
        for tap in range(9):
            for c in range(current_tile_c):
                value = values[(tile_c_base + c) * 9 + tap]
                packed.extend([value] * block)
    return packed


def describe_pw1d_packed_b(node, input_name, initializer, input_shape=None, block=16):
    shape = normalize_conv_input_shape(input_shape)
    kernel_shape = normalize_conv_kernel_shape(_conv_kernel_shape(initializer))
    if _conv_pack_disabled():
        return _conv_pack_report("pw1d_packedb", False, "conv_pack_disabled", shape, kernel_shape)
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return _conv_pack_report("pw1d_packedb", False, "not_conv", shape, kernel_shape)
    if len(node.input) <= 1 or input_name != node.input[1]:
        return _conv_pack_report("pw1d_packedb", False, "not_kernel_input", shape, kernel_shape)
    if initializer.data_type != TensorProto.INT8:
        return _conv_pack_report("pw1d_packedb", False, "kernel_not_int8", shape, kernel_shape)
    if not kernel_shape or len(kernel_shape) != 4:
        return _conv_pack_report("pw1d_packedb", False, "kernel_rank_not_3_or_4", shape, kernel_shape)

    out_c, kernel_c, kernel_h, kernel_w = kernel_shape
    packed_bytes = _pw_packed_b_bytes(kernel_c, out_c, block) if out_c > 0 and kernel_c > 0 else 0
    if out_c <= 0 or kernel_c <= 0 or kernel_h != 1 or kernel_w != 1:
        return _conv_pack_report("pw1d_packedb", False, "not_pointwise_1x1", shape, kernel_shape, packed_bytes)
    if not shape or len(shape) < 4:
        return _conv_pack_report("pw1d_packedb", False, "missing_input_shape", shape, kernel_shape, packed_bytes)

    in_c, in_h = int(shape[1]), int(shape[2])
    if in_h != 1:
        return _conv_pack_report("pw1d_packedb", False, "input_h_not_1", shape, kernel_shape, packed_bytes)
    if in_c != kernel_c:
        return _conv_pack_report("pw1d_packedb", False, "input_kernel_channel_mismatch", shape, kernel_shape, packed_bytes)
    return _conv_pack_report("pw1d_packedb", True, "ok", shape, kernel_shape, packed_bytes)


def is_packable_pw1d_conv_b(node, input_name, initializer, input_shape=None, block=16):
    return describe_pw1d_packed_b(node, input_name, initializer, input_shape, block)["packable"]


def describe_pw2d_packed_b(node, input_name, initializer, input_shape=None, block=16):
    shape = normalize_conv_input_shape(input_shape)
    kernel_shape = normalize_conv_kernel_shape(_conv_kernel_shape(initializer))
    if _conv_pack_disabled():
        return _conv_pack_report("pw2d_packedb", False, "conv_pack_disabled", shape, kernel_shape)
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return _conv_pack_report("pw2d_packedb", False, "not_conv", shape, kernel_shape)
    if len(node.input) <= 1 or input_name != node.input[1]:
        return _conv_pack_report("pw2d_packedb", False, "not_kernel_input", shape, kernel_shape)
    if initializer.data_type != TensorProto.INT8:
        return _conv_pack_report("pw2d_packedb", False, "kernel_not_int8", shape, kernel_shape)
    if not kernel_shape or len(kernel_shape) != 4:
        return _conv_pack_report("pw2d_packedb", False, "kernel_rank_not_3_or_4", shape, kernel_shape)

    out_c, kernel_c, kernel_h, kernel_w = kernel_shape
    packed_bytes = _pw_packed_b_bytes(kernel_c, out_c, block) if out_c > 0 and kernel_c > 0 else 0
    if out_c <= 0 or kernel_c <= 0 or kernel_h != 1 or kernel_w != 1:
        return _conv_pack_report("pw2d_packedb", False, "not_pointwise_1x1", shape, kernel_shape, packed_bytes)
    if not input_shape or len(input_shape) != 4:
        return _conv_pack_report("pw2d_packedb", False, "input_rank_not_4", shape, kernel_shape, packed_bytes)
    if not shape or len(shape) < 4:
        return _conv_pack_report("pw2d_packedb", False, "missing_input_shape", shape, kernel_shape, packed_bytes)

    in_c, in_h, in_w = int(shape[1]), int(shape[2]), int(shape[3])
    if in_h <= 1 or in_w <= 0:
        return _conv_pack_report("pw2d_packedb", False, "not_2d_feature_map", shape, kernel_shape, packed_bytes)
    if in_c != kernel_c:
        return _conv_pack_report("pw2d_packedb", False, "input_kernel_channel_mismatch", shape, kernel_shape, packed_bytes)

    stride, pad_h, pad_w = _conv_stride_pad(node)
    if stride != 1:
        return _conv_pack_report("pw2d_packedb", False, "unsupported_stride", shape, kernel_shape, packed_bytes)
    if pad_h != 0 or pad_w != 0:
        return _conv_pack_report("pw2d_packedb", False, "unsupported_padding", shape, kernel_shape, packed_bytes)
    return _conv_pack_report("pw2d_packedb", True, "ok", shape, kernel_shape, packed_bytes)


def is_packable_pw2d_conv_b(node, input_name, initializer, input_shape=None, block=16):
    return describe_pw2d_packed_b(node, input_name, initializer, input_shape, block)["packable"]


def describe_conv2d_packed_b(node, input_name, initializer, input_shape=None, block=16):
    shape = normalize_conv_input_shape(input_shape)
    kernel_shape = normalize_conv_kernel_shape(_conv_kernel_shape(initializer))
    if _conv_pack_disabled():
        return _conv_pack_report("conv2d_ic_k_oc", False, "conv_pack_disabled", shape, kernel_shape)
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return _conv_pack_report("conv2d_ic_k_oc", False, "not_conv", shape, kernel_shape)
    if len(node.input) <= 1 or input_name != node.input[1]:
        return _conv_pack_report("conv2d_ic_k_oc", False, "not_kernel_input", shape, kernel_shape)
    if initializer.data_type != TensorProto.INT8:
        return _conv_pack_report("conv2d_ic_k_oc", False, "kernel_not_int8", shape, kernel_shape)
    if not kernel_shape or len(kernel_shape) != 4:
        return _conv_pack_report("conv2d_ic_k_oc", False, "kernel_rank_not_4", shape, kernel_shape)

    out_c, kernel_c, kernel_h, kernel_w = kernel_shape
    packed_bytes = _round_up(out_c, block) * kernel_c * kernel_h * kernel_w if out_c > 0 and kernel_c > 0 else 0
    if out_c <= 0 or kernel_c <= 0 or kernel_h != 3 or kernel_w != 3:
        return _conv_pack_report("conv2d_ic_k_oc", False, "not_3x3_conv2d", shape, kernel_shape, packed_bytes)
    if not input_shape or len(input_shape) != 4:
        return _conv_pack_report("conv2d_ic_k_oc", False, "input_rank_not_4", shape, kernel_shape, packed_bytes)
    if not shape or len(shape) < 4:
        return _conv_pack_report("conv2d_ic_k_oc", False, "missing_input_shape", shape, kernel_shape, packed_bytes)

    in_c, in_h, in_w = int(shape[1]), int(shape[2]), int(shape[3])
    if in_h <= 0 or in_w <= 0:
        return _conv_pack_report("conv2d_ic_k_oc", False, "invalid_input_hw", shape, kernel_shape, packed_bytes)
    if in_c != kernel_c:
        return _conv_pack_report("conv2d_ic_k_oc", False, "input_kernel_channel_mismatch", shape, kernel_shape, packed_bytes)

    stride, pad_h, pad_w = _conv_stride_pad(node)
    if stride not in (1, 2):
        return _conv_pack_report("conv2d_ic_k_oc", False, "unsupported_stride", shape, kernel_shape, packed_bytes)
    if pad_h != pad_w or pad_h not in (0, 1):
        return _conv_pack_report("conv2d_ic_k_oc", False, "unsupported_padding", shape, kernel_shape, packed_bytes)
    return _conv_pack_report("conv2d_ic_k_oc", True, "ok", shape, kernel_shape, packed_bytes)


def is_packable_conv2d_conv_b(node, input_name, initializer, input_shape=None, block=16):
    return describe_conv2d_packed_b(node, input_name, initializer, input_shape, block)["packable"]


def pack_conv2d_kernel_ic_k_oc(values, out_c, in_c, kernel_h=3, kernel_w=3, block=16):
    out_c_pad = _round_up(out_c, block)
    packed = []
    for ic in range(in_c):
        for kh in range(kernel_h):
            for kw in range(kernel_w):
                for oc in range(out_c_pad):
                    if oc < out_c:
                        packed.append(values[((oc * in_c + ic) * kernel_h + kh) * kernel_w + kw])
                    else:
                        packed.append(0)
    return packed

def pack_conv2d_bias_oc_padded(values, out_c, block=16):
    if out_c <= 0 or len(values) < out_c:
        raise ValueError("invalid Conv2D bias length")
    out_c_pad = _round_up(out_c, block)
    return list(values[:out_c]) + [0] * (out_c_pad - out_c)



def describe_conv_pack(node, input_name, initializer, input_shape=None, initializer_map=None, block=16):
    shape = normalize_conv_input_shape(input_shape)
    kernel_shape = normalize_conv_kernel_shape(_conv_kernel_shape(initializer))
    if _conv_pack_disabled():
        return _conv_pack_report("none", False, "conv_pack_disabled", shape, kernel_shape)
    if node.op_type not in ("Kui_Conv", "Kui_Conv_NoBias"):
        return _conv_pack_report("none", False, "not_conv", shape, kernel_shape)
    if len(node.input) <= 1 or input_name != node.input[1]:
        return _conv_pack_report("none", False, "not_kernel_input", shape, kernel_shape)
    if initializer.data_type != TensorProto.INT8:
        return _conv_pack_report("none", False, "kernel_not_int8", shape, kernel_shape)
    if not kernel_shape or len(kernel_shape) != 4:
        return _conv_pack_report("none", False, "kernel_rank_not_3_or_4", shape, kernel_shape)

    out_c, kernel_c, kernel_h, kernel_w = kernel_shape
    if kernel_c == 1 and kernel_h == 3 and kernel_w == 3:
        dw_report = describe_dw2d_packed_w(
            node,
            input_name,
            initializer,
            input_shape,
            initializer_map=initializer_map,
            block=block,
        )
        if dw_report.get("packable"):
            return dw_report
    if kernel_h == 1 and kernel_w == 1:
        if shape and len(shape) >= 4 and int(shape[2]) == 1:
            return describe_pw1d_packed_b(node, input_name, initializer, input_shape, block)
        return describe_pw2d_packed_b(node, input_name, initializer, input_shape, block)

    if kernel_h == 3 and kernel_w == 3:
        conv2d_report = describe_conv2d_packed_b(node, input_name, initializer, input_shape, block)
        if conv2d_report.get("packable"):
            return conv2d_report

    packed_bytes = 0
    if out_c > 0 and kernel_c > 0:
        packed_bytes = out_c * kernel_c * kernel_h * kernel_w
    return _conv_pack_report("none", False, "no_matching_packed_runtime", shape, kernel_shape, packed_bytes)


def _pw1d_tile_oc(in_c, out_c, block=16):
    k_pad = _round_up(in_c, block)
    if k_pad <= 64 and out_c >= 128:
        return 128
    if k_pad <= 64 and out_c >= 64:
        return 64
    return block


def pack_pw1d_kernel_kn_padded(values, out_c, in_c, block=16):
    k_pad = _round_up(in_c, block)
    tile_oc = _pw1d_tile_oc(in_c, out_c, block)
    packed = []
    for oc_base in range(0, out_c, tile_oc):
        tile_n = min(tile_oc, out_c - oc_base)
        tile_n_pad = _round_up(tile_n, block)
        for ic in range(k_pad):
            for n in range(tile_n_pad):
                if ic < in_c and n < tile_n:
                    packed.append(values[(oc_base + n) * in_c + ic])
                else:
                    packed.append(0)
    return packed


def is_packable_fc_b(node, input_name, initializer, block=16):
    if node.op_type != "Kui_FC":
        return False
    if len(node.input) <= 1 or input_name != node.input[1]:
        return False
    if initializer.data_type != TensorProto.INT8 or len(initializer.dims) != 2:
        return False
    k, n = [int(dim) for dim in initializer.dims]
    return k > 0 and 0 < n < block and (k % block) == 0


def pack_fc_b_kn_padded(values, k, n, block=16):
    n_pad = _round_up(n, block)
    packed = []
    for row in range(k):
        for col in range(n_pad):
            packed.append(values[row * n + col] if col < n else 0)
    return packed


def is_kn_paddable_gemm_b(node, input_name, initializer):
    if node.op_type != "Kui_Gemm":
        return False
    if len(node.input) <= 1 or input_name != node.input[1]:
        return False
    if get_node_int_attribute(node, "transB", 0) not in (0, 1):
        return False
    if initializer.data_type != TensorProto.INT8:
        return False
    if len(initializer.dims) != 2:
        return False
    return all(int(dim) > 0 for dim in initializer.dims)


def _is_static_int(value):
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _gemm_mkn(node, a_shape, b_shape):
    if not a_shape or not b_shape or len(a_shape) < 2 or len(b_shape) < 2:
        return None

    trans_a = get_node_int_attribute(node, "transA", 0)
    trans_b = get_node_int_attribute(node, "transB", 0)
    a_rows, a_cols = a_shape[0], a_shape[1]
    b_rows, b_cols = b_shape[0], b_shape[1]

    M = a_cols if trans_a else a_rows
    K = a_rows if trans_a else a_cols
    N = b_rows if trans_b else b_cols
    k_from_b = b_cols if trans_b else b_rows
    return M, K, N, k_from_b


def is_gemm_aligned_for_gemm_i8(node, input_name, initializer, a_shape, block=16):
    if not is_kn_paddable_gemm_b(node, input_name, initializer):
        return False
    if get_node_int_attribute(node, "transA", 0) != 0:
        return False

    dims = _gemm_mkn(node, a_shape, initializer.dims)
    if dims is None:
        return False
    M, K, N, k_from_b = dims
    if not all(_is_static_int(dim) for dim in (M, K, N, k_from_b)):
        return False
    if K != k_from_b:
        return False
    return all(int(dim) % block == 0 for dim in (M, K, N))


def should_kn_pad_gemm_b(node, input_name, initializer, a_shape=None, block=16):
    if not is_kn_paddable_gemm_b(node, input_name, initializer):
        return False
    if a_shape is None:
        return True
    if is_gemm_aligned_for_gemm_i8(node, input_name, initializer, a_shape, block):
        return get_node_int_attribute(node, "transB", 0) != 0
    return True


def pack_gemm_b_kn_padded(values, rows, cols, trans_b, block=16):
    if trans_b:
        N, K = rows, cols
    else:
        K, N = rows, cols

    Kpad = ((K + block - 1) // block) * block
    Npad = ((N + block - 1) // block) * block
    kn_padded = []

    for k in range(Kpad):
        for n in range(Npad):
            if k < K and n < N:
                index = n * K + k if trans_b else k * N + n
                kn_padded.append(values[index])
            else:
                kn_padded.append(0)

    return kn_padded


def collect_kui_div_initializer_inputs(model, initializer_map):
    """收集需要按 Kui_Div ABI 转成 log2 编码的 initializer 名称。

    ONNX 中 Div 的第二输入常作为除数/scale 常量；后端 Kui_Div ABI 消费
    log2(scale)，因此常量导出阶段需要知道哪些 initializer 要特殊处理。
    """
    kui_div_inits = []
    for node in model.graph.node:
        if node.op_type != "Kui_Div":
            continue
        for inp in node.input:
            if inp in initializer_map:
                kui_div_inits.append(inp)
    return kui_div_inits


def get_attribute_value(attr):
    if attr.HasField("f"):
        return attr.f
    if attr.HasField("i"):
        return attr.i
    if attr.HasField("s"):
        return attr.s.decode("utf-8")
    if attr.HasField("t"):
        try:
            np_array = onnx.numpy_helper.to_array(attr.t)
            return np_array.flatten().tolist()
        except Exception:
            return None
    if len(attr.floats) > 0:
        return list(attr.floats)
    if len(attr.ints) > 0:
        return list(attr.ints)
    if len(attr.strings) > 0:
        return [s.decode("utf-8") for s in attr.strings]
    return None


def generate_attribute_flattened_list_definition(attr):
    """生成属性的扁平化一维列表定义"""
    value = get_attribute_value(attr)
    if value == -np.inf:
        value = REPLACE_NEG_INF

    if attr.HasField("f"):
        return f"[{format_float(value)}]"
    if attr.HasField("i"):
        return f"[{value}]"
    if attr.HasField("s"):
        return f"['{value}']"
    if attr.HasField("t"):
        try:
            np_array = onnx.numpy_helper.to_array(attr.t)
            np_array = np.where(np_array == -np.inf, REPLACE_NEG_INF, np_array)
            flattened = np_array.flatten()
            return "[" + ", ".join([format_float(v) for v in flattened]) + "]"
        except Exception:
            return "[]  # 无法解析张量属性"
    if len(attr.floats) > 0:
        return "[" + ", ".join([format_float(v) for v in attr.floats]) + "]"
    if len(attr.ints) > 0:
        return str(list(attr.ints))
    if len(attr.strings) > 0:
        return "[" + ", ".join([f"'{s.decode('utf-8')}'" for s in attr.strings]) + "]"
    return "[]  # 不支持导出的属性类型"


def is_exportable_attribute(attr):
    return (
        attr.HasField("f")
        or attr.HasField("i")
        or attr.HasField("s")
        or attr.HasField("t")
        or len(attr.floats) > 0
        or len(attr.ints) > 0
        or len(attr.strings) > 0
    )


def sanitize_name(name: str) -> str:
    """将张量名中的非法 Python 标识符字符（/ : 等）替换为下划线，并去除开头的下划线"""
    return name.replace("/", "_").replace(":", "_").lstrip("_")
