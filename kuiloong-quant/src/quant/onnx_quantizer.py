#!/usr/bin/env python3
import onnx
from onnx import helper, numpy_helper, shape_inference, TensorProto
import numpy as np
import onnx_graphsurgeon as gs
import argparse
from typing import List, Dict, Set
from collections import deque
import os
import sys
import math

# ---------------- config ----------------
class QuantConfig:
    def __init__(self,
                 input_scale=16,
                 bias_mode="clip_first",
                 weight_bits=8,
                 act_bits=16):
        self.input_scale = input_scale
        self.bias_mode = bias_mode
        self.w_bits = weight_bits
        self.a_bits = act_bits

# ---------------- integer scale estimator ----------------
def compute_integer_scale(tensor, bits,
                          kl_threshold=0.01,
                          num_bins=2048,
                          num_samples=10000,
                          allow_overflow=False,
                          overflow_penalty=0.1):
    if args.verbose:
        print(f"[DEBUG] compute_integer_scale called on: {tensor.shape}, max abs={np.max(np.abs(tensor))}")

    np.random.seed(0)

    if np.max(np.abs(tensor)) == 0:
        return 1

    flat_tensor = tensor.flatten()
    if flat_tensor.size > num_samples:
        indices = np.random.choice(flat_tensor.size, num_samples, replace=False)
        samples = flat_tensor[indices]
    else:
        samples = flat_tensor

    max_val = np.max(np.abs(samples))
    max_quant = 2 ** (bits - 1) - 1
    hist, bin_edges = np.histogram(samples, bins=num_bins, range=(-max_val, max_val))
    hist = hist.astype(np.float32) + 1e-10
    hist /= np.sum(hist)

    min_scale = 1
    theoretical_max_scale = max_quant / (max_val + 1e-9)
    max_scale = theoretical_max_scale * (1.5 if allow_overflow else 1.0)

    best_kl = float('inf')
    best_scale = min_scale

    min_exp = 0
    max_exp = int(np.ceil(np.log2(max_scale))) if max_scale > 1 else 0
    scale_candidates = [2 ** exp for exp in range(min_exp, max_exp + 1)]
    scale_candidates = sorted(set(scale_candidates))

    for scale in scale_candidates:
        quantized = np.clip(np.round(samples * scale), -max_quant, max_quant)
        overflow_ratio = np.mean(np.abs(samples * scale) > max_quant)
        dequantized = quantized / scale
        q_hist, _ = np.histogram(dequantized, bins=bin_edges)
        q_hist = q_hist.astype(np.float32) + 1e-10
        q_hist /= np.sum(q_hist)
        kl_div = np.sum(hist * np.log(hist / q_hist))
        kl_div *= (1 + overflow_penalty * overflow_ratio)
        if kl_div < best_kl:
            best_kl = kl_div
            best_scale = scale
        if best_kl < kl_threshold:
            break

    if best_scale < 1:
        best_scale = 1
    exponent = np.floor(np.log2(best_scale))
    final_scale = int(2 ** exponent)

    if not allow_overflow and final_scale > theoretical_max_scale:
        final_scale = int(2 ** np.floor(np.log2(theoretical_max_scale)))
    else:
        final_scale = int(final_scale / 2)

    if final_scale <= 0:
        print(f"[WARNING] Computed scale is {final_scale}, fallback to 1")
        final_scale = 1

    return final_scale

# ---------------- predefined LUT ----------------
PREDEFINED_SOFTMAX_LUT = np.array([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 20, 21, 21, 22, 23, 23, 24, 25, 26, 27, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 45, 46, 47, 49, 50, 52, 54, 55, 57, 59, 61, 63, 64, 67, 69, 71, 73, 75, 78, 80, 83, 85, 88, 91, 94, 97, 100, 103, 106, 109, 113, 116, 120, 124, 127], dtype=np.int8)


def process_gather_layers(graph, config: QuantConfig) -> List[str]:
    processed_inputs = []
    for node in graph.node:
        if node.op_type != 'Gather':
            continue
        data_input_name = node.input[0]
        data_initializer = next((init for init in graph.initializer if init.name == data_input_name), None)
        if data_initializer:
            data = numpy_helper.to_array(data_initializer)
            clip_min = -2 ** (config.a_bits - 1)
            clip_max = 2 ** (config.a_bits - 1) - 1
            quantized_data = np.clip(np.round(data * config.input_scale), clip_min, clip_max)
            new_data = numpy_helper.from_array(
                quantized_data.astype(np.float32),
                name=f"{data_input_name}_quantized"
            )
            graph.initializer.remove(data_initializer)
            graph.initializer.append(new_data)
            node.input[0] = new_data.name
            processed_inputs.append(data_input_name)
            print(f"Processed Gather layer '{node.name}': quantized data '{data_input_name}'")
    return processed_inputs

def analyze_input_paths(graph: onnx.GraphProto) -> Dict[str, Dict]:
    input_info = {}
    output_to_consumers = {}
    for node in graph.node:
        for input_name in node.input:
            if input_name not in output_to_consumers:
                output_to_consumers[input_name] = []
            output_to_consumers[input_name].append(node)

    for input_node in graph.input:
        input_name = input_node.name
        input_info[input_name] = {
            'has_gather_before_mul': False,
            'debug_chain': [],
            'mul_ops': []
        }
        visited = set()
        queue = deque([(input_name, False, [input_name])])
        while queue:
            current_output, has_gather, path_nodes = queue.popleft()
            if current_output in visited:
                continue
            visited.add(current_output)
            input_info[input_name]['debug_chain'].append({
                'node': current_output,
                'has_gather': has_gather,
                'has_mul': False
            })
            consumers = output_to_consumers.get(current_output, [])
            for consumer in consumers:
                consumer_op_type = consumer.op_type
                consumer_name = consumer.name
                new_path = path_nodes + [consumer_name]
                if consumer_op_type in ['Conv', 'MatMul', 'Gemm', 'Mul']:
                    input_info[input_name]['mul_ops'].append(consumer_name)
                    if has_gather:
                        input_info[input_name]['has_gather_before_mul'] = True
                    input_info[input_name]['debug_chain'].append({
                        'node': consumer_name,
                        'has_gather': has_gather,
                        'has_mul': True
                    })
                    continue
                new_has_gather = has_gather
                if consumer_op_type == 'Gather':
                    data_input = consumer.input[0]
                    is_data_initializer = any(init.name == data_input for init in graph.initializer)
                    if is_data_initializer:
                        new_has_gather = True
                queue.append((consumer.output[0], new_has_gather, new_path))
                input_info[input_name]['debug_chain'].append({
                    'node': consumer_name,
                    'has_gather': new_has_gather,
                    'has_mul': False
                })
    return input_info

def process_inputs(graph, config: QuantConfig) -> List[str]:
    processed_inputs = []
    input_info = analyze_input_paths(graph)
    clip_min = helper.make_tensor('clip_min', onnx.TensorProto.FLOAT, [1], [-2 ** (config.a_bits - 1)])
    clip_max = helper.make_tensor('clip_max', onnx.TensorProto.FLOAT, [1], [2 ** (config.a_bits - 1) - 1])
    input_quant_scale = helper.make_tensor('input_quant_scale', onnx.TensorProto.FLOAT, [1], [config.input_scale])
    graph.initializer.extend([clip_min, clip_max, input_quant_scale])
    gather_processed = process_gather_layers(graph, config)
    for input_node in graph.input:
        input_name = input_node.name
        info = input_info.get(input_name, {})
        if info.get('has_gather_before_mul', False):
            print(f"Skip input '{input_name}': has data-containing Gather before Mul")
            continue
        if not info.get('mul_ops', []):
            print(f"Skip input '{input_name}': does not reach any Mul ops")
            continue
        processed_name = f"{input_name}_processed"
        nodes = [
            helper.make_node('Mul', [input_name, 'input_quant_scale'], [f"{input_name}_quant"], f"{input_name}_mul"),
            helper.make_node('Clip', [f"{input_name}_quant", 'clip_min', 'clip_max'], [f"{input_name}_clip"], f"{input_name}_clip"),
            helper.make_node('Round', [f"{input_name}_clip"], [processed_name], f"{input_name}_round")
        ]

        for node in reversed(nodes):
            graph.node.insert(0, node)
        preprocess_node_names = [n.name for n in nodes]
        for node in graph.node:
            if node.name in preprocess_node_names:
                continue
            for i in range(len(node.input)):
                if node.input[i] == input_name:
                    node.input[i] = processed_name
        processed_inputs.append(input_name)
    return list(set(processed_inputs + gather_processed))

# ---------------- core processing function ----------------
def process_onnx(input_path: str, output_path: str, config: QuantConfig, software_mode: bool):
    model = onnx.load(input_path)
    model.ir_version = 10
    graph = model.graph
    clip_min_w = -2 ** (config.w_bits - 1)
    clip_max_w = 2 ** (config.w_bits - 1) - 1
    print("\n===== 量化参数 =====")
    print(f"输入缩放系数: {config.input_scale}")
    print(f"激活位宽: {config.a_bits}bit")
    processed_inputs = process_inputs(graph, config)
    scale_values = []
    layer_names = []
    processed_weights = set()

    # ================= 处理MatMul/Mul =================
    for node in list(graph.node):
        if node.op_type not in ['MatMul', 'Mul']:
            continue
        if any(node.name.startswith(f"{inp}_") for inp in processed_inputs):
            continue
        if len(node.input) != 2:
            continue
        quant_input_idx = None
        for idx in [1, 0]:
            weight_name = node.input[idx]
            if weight_name in processed_weights or weight_name.endswith('_quant'):
                continue
            try:
                weight_initializer = next(init for init in graph.initializer if init.name == weight_name)
                quant_input_idx = idx
                break
            except StopIteration:
                continue
        if quant_input_idx is None:
            print(f"Warning: {node.op_type} layer '{node.name}' has no constant input, skip quantization")
            continue
        weight_initializer = next(init for init in graph.initializer if init.name == node.input[quant_input_idx])
        weight = numpy_helper.to_array(weight_initializer)
        w_scale = compute_integer_scale(weight, config.w_bits, args.kl_thre, args.kl_num_bins,
                                        args.kl_num_samples, allow_overflow=args.kl_overflow)
        scale_values.append(w_scale)
        layer_names.append(f"{node.name}({node.op_type})")
        quantized_weight = np.clip(np.round(weight * w_scale), clip_min_w, clip_max_w)
        new_weight = numpy_helper.from_array(quantized_weight.astype(np.float32),
                                             name=f"{node.input[quant_input_idx]}_quant")
        graph.initializer.append(new_weight)
        node.input[quant_input_idx] = new_weight.name
        processed_weights.add(node.input[quant_input_idx])
        original_output = node.output[0]
        node.output[0] = f"{original_output}_weight_only"
        post_nodes = [
            helper.make_node('Div', [f"{original_output}_weight_only", f"{node.name}_scale"],
                             [f"{original_output}_div"], f"{node.name}_div"),
            helper.make_node('Clip', [f"{original_output}_div", 'clip_min', 'clip_max'],
                             [f"{original_output}_clip"], f"{node.name}_clip"),
            helper.make_node('Floor', [f"{original_output}_clip"], [original_output], f"{node.name}_floor")
        ]
        scale = helper.make_tensor(f"{node.name}_scale", onnx.TensorProto.FLOAT, [1], [w_scale])
        graph.initializer.append(scale)
        insert_pos = next((i for i, n in enumerate(graph.node) if n.name == node.name), None)
        if insert_pos is not None:
            for post_node in reversed(post_nodes):
                graph.node.insert(insert_pos + 1, post_node)

    # ================= 处理Conv/Gemm =================
    for node in list(graph.node):
        if node.op_type not in ['Conv', 'Gemm']:
            continue

        # 权重量化处理
        weight_initializer = next(init for init in graph.initializer if init.name == node.input[1])
        weight = numpy_helper.to_array(weight_initializer)

        # 动态计算缩放系数
        w_scale = compute_integer_scale(weight, config.w_bits, args.kl_thre, args.kl_num_bins, args.kl_num_samples,
                                        allow_overflow=args.kl_overflow)

        # 记录缩放系数和层名称
        scale_values.append(w_scale)
        layer_names.append(f"{node.name}({node.op_type})")

        # 量化权重
        quantized_weight = np.clip(np.round(weight * w_scale), clip_min_w, clip_max_w)
        new_weight = numpy_helper.from_array(quantized_weight.astype(np.float32), name=f"{node.input[1]}_quant")

        graph.initializer.append(new_weight)
        node.input[1] = new_weight.name

        original_output = node.output[0]

        processed_weights.add(new_weight.name)


        # 处理无 bias 的 Conv/Gemm
        node_list_snapshot = list(graph.node)
        node_to_index = {id(n): i for i, n in enumerate(node_list_snapshot)}
        original_consumers = []
        for other in node_list_snapshot:
            for i_inp, inp in enumerate(other.input):
                if inp == original_output:
                    original_consumers.append((other, i_inp))

        if any(n.name == f"{node.name}_div" for n in graph.node):
            if args.verbose:
                print(f"[SKIP] Post-chain for {node.name} already exists, skipping insertion.")
        else:
            if len(node.input) <= 2:
                weight_only_name = f"{original_output}_weight_only"
                node.output[0] = weight_only_name

                div_out = f"{original_output}_div"
                clip_out = f"{original_output}_clip"
                floor_out = original_output

                div_node = helper.make_node('Div', [weight_only_name, f"{node.name}_scale"],
                                            [div_out], f"{node.name}_div")
                clip_node = helper.make_node('Clip', [div_out, 'clip_min', 'clip_max'],
                                             [clip_out], f"{node.name}_clip")
                floor_node = helper.make_node('Floor', [clip_out], [floor_out], f"{node.name}_floor")

                post_nodes = [div_node, clip_node, floor_node]

                # append scale initializer（与 MatMul/Mul 一致）
                scale = helper.make_tensor(f"{node.name}_scale", onnx.TensorProto.FLOAT, [1], [w_scale])
                graph.initializer.append(scale)

                insert_at = None
                if original_consumers:
                    consumer_indices = []
                    for cons_node, _ in original_consumers:
                        if id(cons_node) in node_to_index:
                            consumer_indices.append(node_to_index[id(cons_node)])
                    if consumer_indices:
                        insert_at = min(consumer_indices)
                if insert_at is None:
                    insert_at = next((i for i, n in enumerate(graph.node) if n is node), None)
                    if insert_at is None:
                        insert_at = len(graph.node)
                    else:
                        insert_at = insert_at + 1

                for pn in reversed(post_nodes):
                    graph.node.insert(insert_at, pn)

                post_node_names = {n.name for n in post_nodes}
                for cons_node, inp_idx in original_consumers:
                    if cons_node.name in post_node_names:
                        continue
                    if cons_node.input[inp_idx] == original_output:
                        cons_node.input[inp_idx] = floor_out

                if args.verbose:
                    print(f"[FIX] Inserted post-chain for node {node.name} at index {insert_at} (consumers: {len(original_consumers)})")


        # ================= 偏置处理 =================
        if len(node.input) > 2:
            bias_initializer = next(init for init in graph.initializer if init.name == node.input[2])
            bias = numpy_helper.to_array(bias_initializer)

            weight = numpy_helper.to_array(next(init for init in graph.initializer if init.name == node.input[1]))
            weight_init = next(init for init in graph.initializer if init.name == node.input[1])
            weight_arr = numpy_helper.to_array(weight_init)


            
            if node.op_type == 'Conv':
                out_channels = weight.shape[0]
                if weight_arr.ndim == 4:
                    # Conv2D: [out, in, kh, kw] -> bias dims [1, out, 1, 1]
                    bias_dims = [1, out_channels, 1, 1]
                elif weight_arr.ndim == 3:
                    # Conv1D: [out, in, k] -> bias dims [1, out, 1]
                    bias_dims = [1, out_channels, 1]

                # bias_dims = [1, out_channels, 1, 1]
                if config.bias_mode == "clip_first":
                    scaled_bias = np.round(bias * config.input_scale)
                    clip_min_w = -2 ** (config.w_bits - 1)
                    clip_max_w = 2 ** (config.w_bits - 1) - 1
                    scaled_bias = np.clip(scaled_bias, clip_min_w, clip_max_w).reshape([out_channels])
                else:
                    total_scale = config.input_scale * w_scale
                    scaled_bias = np.round(bias * total_scale).reshape([out_channels])

                scaled_bias = scaled_bias.reshape([1, out_channels, 1, 1])

            elif node.op_type in ['Gemm', 'MatMul']:
                transB = 0
                for attr in node.attribute:
                    if attr.name == 'transB':
                        transB = attr.i
                if transB:
                    out_channels = weight.shape[0]
                else:
                    out_channels = weight.shape[1]

                if len(bias_initializer.dims) == 1:
                    bias_dims = [out_channels]

                if config.bias_mode == "clip_first":
                    # clip_first: bias * input_scale -> clip -> round
                    scaled_bias = np.round(bias * config.input_scale)
                    clip_min_w = -2 ** (config.w_bits - 1)
                    clip_max_w = 2 ** (config.w_bits - 1) - 1
                    scaled_bias = np.clip(scaled_bias, clip_min_w, clip_max_w)
                else:
                    # add_first / total scaling: bias * (input_scale * w_scale)
                    total_scale = config.input_scale * w_scale
                    scaled_bias = np.round(bias * total_scale)

                try:
                    scaled_bias = scaled_bias.reshape(bias_dims)
                except Exception:
                    scaled_bias = scaled_bias.flatten()
                    if scaled_bias.size != np.prod(bias_dims):
                        scaled_bias = np.resize(scaled_bias, (out_channels,))
                        scaled_bias = scaled_bias.reshape(bias_dims)
                    else:
                        scaled_bias = scaled_bias.reshape(bias_dims)

            new_bias = numpy_helper.from_array(
                scaled_bias.astype(np.float32),
                name=f"{node.input[2]}_scaled_round"
            )
            new_bias.dims[:] = bias_dims

            graph.initializer.append(new_bias)
            node.input.remove(node.input[2])

            node.output[0] = f"{original_output}_weight_only"

            if config.bias_mode == "clip_first":
                post_nodes = [
                    helper.make_node('Div',
                                     [f"{original_output}_weight_only", f"{node.name}_scale"],
                                     [f"{original_output}_div"],
                                     f"{node.name}_div"),
                    helper.make_node('Floor', [f"{original_output}_div"],
                                     [f"{original_output}_flr_mid"], f"{node.name}_flr_mid"),
                    helper.make_node('Add', [f"{original_output}_flr_mid", new_bias.name],
                                     [f"{original_output}_add"], f"{node.name}_bias_add"),
                    helper.make_node('Clip', [f"{original_output}_add", 'clip_min', 'clip_max'],
                                     [f"{original_output}_clip"], f"{node.name}_clip"),
                    helper.make_node('Floor', [f"{original_output}_clip"],
                                     [original_output], f"{node.name}_floor")
                ]

            else:
                post_nodes = [
                    helper.make_node('Add',
                                     [f"{original_output}_weight_only", new_bias.name],
                                     [f"{original_output}_biased"],
                                     f"{node.name}_bias_add"),
                    helper.make_node('Div', [f"{original_output}_biased", f"{node.name}_scale"],
                                     [f"{original_output}_div"], f"{node.name}_div"),
                    helper.make_node('Clip', [f"{original_output}_div", 'clip_min', 'clip_max'],
                                     [f"{original_output}_clip"], f"{node.name}_clip"),
                    helper.make_node('Floor', [f"{original_output}_clip"],
                                     [original_output], f"{node.name}_floor")
                ]

            scale = helper.make_tensor(
                f"{node.name}_scale",
                onnx.TensorProto.FLOAT,
                [1],
                [w_scale]
            )
            graph.initializer.append(scale)

            insert_pos = next((i for i, n in enumerate(graph.node) if n.name == node.name), None)
            if insert_pos is not None:
                for post_node in reversed(post_nodes):
                    graph.node.insert(insert_pos + 1, post_node)

    # ==================== 处理浮点Add层 ====================
    for node in list(graph.node):
        if node.op_type != 'Add':
            continue
        if node.name.endswith('_bias_add'):
            continue

        clip_min = -2 ** (config.a_bits - 1)
        clip_max = 2 ** (config.a_bits - 1) - 1

        has_const = False
        for inp in node.input:
            if any(init.name == inp for init in graph.initializer):
                has_const = True
                break
        if not has_const:
            continue

        new_inputs = []
        for idx, input_name in enumerate(node.input):
            if not any(init.name == input_name for init in graph.initializer):
                new_inputs.append(input_name)
                continue

            bias_initializer = next(init for init in graph.initializer if init.name == input_name)
            bias = numpy_helper.to_array(bias_initializer)

            scaled_bias = bias * config.input_scale
            clipped_bias = np.clip(scaled_bias, clip_min, clip_max)
            rounded_bias = np.round(clipped_bias)

            new_bias_name = f"{input_name}_scaled_round"
            new_bias = numpy_helper.from_array(
                rounded_bias.astype(np.float32),
                name=new_bias_name
            )
            graph.initializer.append(new_bias)
            new_inputs.append(new_bias_name)
            if args.verbose:
                print(f"Processed Add layer '{node.name}': scaled+clipped+rounded input [{idx}] {input_name}")

        original_output = node.output[0]
        add_out_alias = f"{original_output}_add_out"
        node.output[0] = add_out_alias
        node.input[:] = new_inputs

        clip_node = helper.make_node(
            'Clip',
            inputs=[add_out_alias, 'clip_min', 'clip_max'],
            outputs=[original_output],
            name=f"{node.name}_clip"
        )
        insert_pos = next(i for i, n in enumerate(graph.node) if n == node)
        graph.node.insert(insert_pos + 1, clip_node)

    # ===== 替换 Softmax 为 RowMaxSub + LUT（仅在 software 模式） =====
    softmax_outputs = set()
    if software_mode:
        softmax_outputs = replace_softmax_with_lut(graph)

    # ===== In software mode: insert Div127 -> Floor -> Clip after nodes suffixed with "_softmax" -----
    if software_mode:
        div127_name = "const_div_127_0"
        if not any(init.name == div127_name for init in graph.initializer):
            graph.initializer.append(helper.make_tensor(div127_name, onnx.TensorProto.FLOAT, [1], [127.0]))

        post_clip_min_name = "post_div127_clip_min"
        post_clip_max_name = "post_div127_clip_max"
        if not any(init.name == post_clip_min_name for init in graph.initializer):
            graph.initializer.append(helper.make_tensor(post_clip_min_name, onnx.TensorProto.FLOAT, [1], [-128.0]))
        if not any(init.name == post_clip_max_name for init in graph.initializer):
            graph.initializer.append(helper.make_tensor(post_clip_max_name, onnx.TensorProto.FLOAT, [1], [127.0]))

        nodes_snapshot = list(graph.node)
        suffixed_nodes = [n for n in nodes_snapshot if (n.name and n.name.endswith("_softmax"))]
        if suffixed_nodes and args.verbose:
            print(f"[SOFTWARE] Found {len(suffixed_nodes)} nodes with '_softmax' suffix; inserting Div127->Floor->Clip after each")
        inserted_count = 0

        for n in suffixed_nodes:
            if not n.output:
                continue
            original_output = n.output[0]

            original_consumers = []
            for other in list(graph.node):
                for i, inp in enumerate(other.input):
                    if inp == original_output:
                        original_consumers.append((other, i))

            expected_div_name = f"{n.name}_div127"
            if any(node.name == expected_div_name for node in graph.node):
                if args.verbose:
                    print(f"[SOFTWARE] Skipping {n.name} because div node already exists")
                continue

            # build names/outs
            div_out = f"{original_output}_div127"
            floor_out = f"{original_output}_floor127"
            clip_out = f"{original_output}_div127_clip"

            # create nodes
            div_node = helper.make_node("Div", [original_output, div127_name], [div_out], name=expected_div_name)
            floor_node = helper.make_node("Floor", [div_out], [floor_out], name=f"{n.name}_floor127")
            clip_node = helper.make_node("Clip", [floor_out, post_clip_min_name, post_clip_max_name],
                                        [clip_out], name=f"{n.name}_post_clip127")

            # insert nodes immediately after this node (if found), otherwise append to end
            idx = next((i for i, node in enumerate(graph.node) if node is n), None)
            if idx is None:
                graph.node.extend([div_node, floor_node, clip_node])
            else:
                graph.node.insert(idx + 1, div_node)
                graph.node.insert(idx + 2, floor_node)
                graph.node.insert(idx + 3, clip_node)

            for (consumer_node, inp_idx) in original_consumers:
                if consumer_node.name in {div_node.name, floor_node.name, clip_node.name}:
                    continue
                consumer_node.input[inp_idx] = clip_out

            for out in graph.output:
                if out.name == original_output:
                    out.name = clip_out

            inserted_count += 1

        if inserted_count and args.verbose:
            print(f"[SOFTWARE] Inserted div127/floor/clip sequences for {inserted_count} suffixed nodes")

    # ==================== 处理输出反量化 ====================
    original_outputs = []
    for output in graph.output:
        shape = []
        for dim in output.type.tensor_type.shape.dim:
            if dim.dim_param:
                shape.append(dim.dim_param)
            else:
                shape.append(dim.dim_value)
        original_outputs.append({
            "name": output.name,
            "type": output.type.tensor_type.elem_type,
            "shape": shape
        })

    gs_graph = gs.import_onnx(model)

    softmax_outputs_in_model = set()
    for out_info in original_outputs:
        if out_info["name"] in softmax_outputs:
            softmax_outputs_in_model.add(out_info["name"])

    # 为每个原始输出构建反量化层（软件模式下 softmax 输出将乘以127）
    for out_info in original_outputs:
        original_output_name = out_info["name"]
        output_tensor = None
        for tensor in gs_graph.tensors().values():
            if tensor.name == original_output_name and tensor in gs_graph.outputs:
                output_tensor = tensor
                break

        if output_tensor is None:
            print(f"Warning: Output {original_output_name} not found in graph outputs, skip processing")
            continue

        is_softmax_output = original_output_name in softmax_outputs_in_model
        if software_mode and is_softmax_output:
            dequant_scale = config.input_scale * 127
        else:
            dequant_scale = config.input_scale

        dequant_div_scale = gs.Constant(
            name=f"{original_output_name}_dequant_div_scale",
            values=np.array([dequant_scale], dtype=np.float32)
        )

        dequant_output_name = f"{original_output_name}_dequant_output"

        if args.verbose:
            if is_softmax_output and software_mode:
                print(f"Output '{original_output_name}' is softmax output (software mode), using dequant scale: {dequant_scale}")
            elif is_softmax_output and not software_mode:
                print(f"Output '{original_output_name}' is softmax output but running hardware-oriented mode: leaving softmax nodes intact (no LUT), dequant_scale={dequant_scale}")

        if any(isinstance(d, str) for d in out_info["shape"]):
            shape = [None if isinstance(d, str) else d for d in out_info["shape"]]
        else:
            shape = out_info["shape"]

        dequant_output_var = gs.Variable(
            name=dequant_output_name,
            dtype=onnx.TensorProto.FLOAT,
            shape=shape
        )

        dequant_node = gs.Node(
            op="Div",
            name=f"output_dequant_{original_output_name}",
            inputs=[output_tensor, dequant_div_scale],
            outputs=[dequant_output_var]
        )

        gs_graph.nodes.append(dequant_node)

        for i, out_tensor in enumerate(gs_graph.outputs):
            if out_tensor.name == original_output_name:
                gs_graph.outputs[i] = dequant_output_var
                break

    gs_graph.cleanup()
    model = gs.export_onnx(gs_graph)
    graph = model.graph

    # ============== 打印量化系数 ==============
    if args.verbose:
        print("\n===== 权重层量化系数报告 =====")
        print(f"总量化层数: {len(scale_values)}")
        print("详细缩放系数:")
        for name, scale in zip(layer_names, scale_values):
            print(f"  {name.ljust(30)}: {scale}x")
        print("\n量化系数数组:")
        print(f"scale_values = {scale_values}")

    # ==================== 清理未使用initializer ====================
    used_inputs = set()
    for node in graph.node:
        used_inputs.update(node.input)

    new_initializers = []
    for init in graph.initializer:
        if init.name in used_inputs or init.name in [i.name for i in graph.input]:
            new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)

    # force initializers float32
    def force_initializers_float32(graph: onnx.GraphProto):
        modified = []
        new_inits = []
        for init in graph.initializer:
            if init.data_type == TensorProto.FLOAT:
                new_inits.append(init)
                continue
            if init.data_type == TensorProto.DOUBLE:
                arr = numpy_helper.to_array(init).astype(np.float32)
                new_init = numpy_helper.from_array(arr, name=init.name)
                new_inits.append(new_init)
                modified.append(init.name)
                if args.verbose:
                    print(f"[dtype-fix] Converted initializer '{init.name}' DOUBLE -> FLOAT")
            else:
                new_inits.append(init)
        del graph.initializer[:]
        graph.initializer.extend(new_inits)
        return modified

    modified_inits = force_initializers_float32(graph)
    if modified_inits and args.verbose:
        print(f"[dtype-fix] Modified initializers to float32: {modified_inits}")

    # ================= 模型验证 =================
    try:
        onnx.checker.check_model(model)
    except Exception as e:
        print("Final check failed, running shape inference...")
        model = shape_inference.infer_shapes(model)
    if args.verbose:
        print("graph node count:", len(graph.node))

    if args.verbose:
        # 检查每个 Conv/Gemm/MatMul/Mul 是否至少存在 div 节 或 bias_add 链
        for n in graph.node:
            if n.op_type in ['Conv', 'Gemm', 'MatMul', 'Mul']:
                expected_div_name = f"{n.name}_div"
                expected_bias_add = f"{n.name}_bias_add"
                has_div = any(x.name == expected_div_name for x in graph.node)
                has_bias = any(x.name == expected_bias_add for x in graph.node)
                if not (has_div or has_bias):
                    print(f"[SANITY-WARN] Node {n.name} ({n.op_type}) has no '{expected_div_name}' or '{expected_bias_add}' chain found. (This may be OK if architecture intentionally differs.)")

    onnx.save(model, output_path)

    return scale_values

# replace_softmax_with_lut (used in software mode)
def insert_rowmaxsub_node(graph, inp: str, out: str) -> str:
    reduce_out = f"{out}_rowmax"
    sub_out = f"{out}_sub"
    reduce_node = helper.make_node(
        'ReduceMax',
        inputs=[inp],
        outputs=[reduce_out],
        name=f"{out}_reducemax",
        axes=[-1],
        keepdims=1
    )
    sub_node = helper.make_node(
        'Sub',
        inputs=[inp, reduce_out],
        outputs=[sub_out],
        name=f"{out}_sub"
    )
    graph.node.extend([reduce_node, sub_node])
    return sub_out

def replace_softmax_with_lut(graph: onnx.GraphProto) -> set:
    """
    使用预定义的 PREDEFINED_SOFTMAX_LUT（256 bytes）。
    返回被替换的 softmax 输出集合。
    """
    from onnx import helper
    softmax_outputs = set()
    for i, node in enumerate(list(graph.node)):
        if node.op_type != "Softmax":
            continue

        # 记录原始 softmax 输出名字
        softmax_outputs.add(node.output[0])

        inp = node.input[0]
        out = node.output[0]
        name = node.name or f"softmax_{i}"

        # 删除原始 Softmax 节点
        idx = list(graph.node).index(node)
        graph.node.pop(idx)

        # 使用预定义 LUT
        lut = PREDEFINED_SOFTMAX_LUT
        lut_name = f"{name}_softmax_lut"

        if not any(init.name == lut_name for init in graph.initializer):
            graph.initializer.append(
                helper.make_tensor(lut_name, onnx.TensorProto.INT8, [256], lut.tolist())
            )

        # 需要的一些常量 initializer
        min_t = helper.make_tensor(f"{name}_min", onnx.TensorProto.FLOAT, [1], [-255.0])
        max_t = helper.make_tensor(f"{name}_max", onnx.TensorProto.FLOAT, [1], [0.0])
        add_t = helper.make_tensor(f"{name}_add255_const", onnx.TensorProto.FLOAT, [1], [255.0])
        graph.initializer.extend([min_t, max_t, add_t])

        # 插入节点序列：ReduceMax -> Sub -> Clip -> Add(255) -> Cast -> Gather -> Cast-> out
        graph.node.insert(idx,
            helper.make_node("ReduceMax", [inp], [f"{name}_rowmax"],
                             name=f"{name}_reducemax", axes=[-1], keepdims=1))
        graph.node.insert(idx + 1,
            helper.make_node("Sub", [inp, f"{name}_rowmax"], [f"{name}_sub"],
                             name=f"{name}_sub"))
        graph.node.insert(idx + 2,
            helper.make_node("Clip", [f"{name}_sub", f"{name}_min", f"{name}_max"],
                             [f"{name}_clip"], name=f"{name}_clip"))
        graph.node.insert(idx + 3,
            helper.make_node("Add", [f"{name}_clip", f"{name}_add255_const"],
                             [f"{name}_add255_out"], name=f"{name}_add255"))
        graph.node.insert(idx + 4,
            helper.make_node("Cast", [f"{name}_add255_out"], [f"{name}_add255_int"],
                             name=f"{name}_cast", to=onnx.TensorProto.INT64))
        graph.node.insert(idx + 5,
            helper.make_node("Gather", [lut_name, f"{name}_add255_int"],
                             [f"{name}_lut_out"], name=f"{name}_lut"))
        graph.node.insert(idx + 6,
            helper.make_node("Cast", [f"{name}_lut_out"], [out],
                             name=f"{name}_cast_to_float", to=onnx.TensorProto.FLOAT))

    return softmax_outputs

# ---------------- CLI ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ONNX Model Quantization Tool (software/hardware softmax mode)")
    parser.add_argument("--input", required=True, help="Input ONNX model path")
    parser.add_argument("--output", required=True, help="Output directory for quantized model")
    parser.add_argument("--input_scale", type=int, default=16, help="Input scaling factor (must be power of 2)")
    parser.add_argument("--bias_mode", default="clip_first", choices=["add_first", "clip_first"])
    parser.add_argument("--weight_bits", type=int, default=8)
    parser.add_argument("--act_bits", type=int, default=8)
    parser.add_argument("--kl_thre", type=float, default=0.01)
    parser.add_argument("--kl_num_bins", type=int, default=2048)
    parser.add_argument("--kl_num_samples", type=int, default=10000)
    parser.add_argument("--kl_overflow", default=False, action="store_true")
    parser.add_argument("--software", action="store_true", default=False,
                        help="Software-oriented mode: replace Softmax with LUT and insert div127/floor/clip after nodes suffixed with _softmax")
    parser.add_argument("--verbose", action="store_true", help="Verbose prints for debugging")

    args = parser.parse_args()

    config = QuantConfig(
        input_scale=args.input_scale,
        bias_mode=args.bias_mode,
        weight_bits=args.weight_bits,
        act_bits=args.act_bits
    )

    os.makedirs(args.output, exist_ok=True)
    input_basename = os.path.basename(args.input)
    input_name = os.path.splitext(input_basename)[0]
    output_filename = f"{input_name}_I{args.input_scale}.onnx"
    output_path = os.path.join(args.output, output_filename)

    scale_values = process_onnx(args.input, output_path, config, software_mode=args.software)

    scale_txt_path = os.path.join(args.output, "scale_values.txt")
    with open(scale_txt_path, 'w') as f:
        scale_str = ', '.join(map(str, scale_values))
        f.write(scale_str)

    print(f"\nQuantized model saved to: {output_path}")
    print(f"Scale values saved to: {scale_txt_path}")
