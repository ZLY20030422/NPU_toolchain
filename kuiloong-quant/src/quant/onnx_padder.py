#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Padder: Pad MatMul/Gemm weight initializers to mult-of-8 with tail-aware behavior,
skip Conv, and ensure graph.node is topologically ordered (fix Slice insertion ordering).

This variant completely ignores Div and Clip when planning/propagating pads:
- Div/Clip are NOT considered ALLOWED tail ops
- Any consumer or propagation that would cross Div/Clip will be blocked (treated like Slice)
- Post-processing also skips inserting pads/slices for Div/Clip consumers
"""
import sys
import copy
import uuid
import argparse
from collections import deque, defaultdict
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto, shape_inference, utils

# ---------- utils ----------
def next_mult8(x: int) -> int:
    if x <= 0:
        return x
    if x % 8 == 0 and x >= 8:
        return x
    return ((max(8, x) + 7) // 8) * 8

def unique_name(base: str):
    return f"{base}_{uuid.uuid4().hex[:8]}"

def tensor_shape_from_value_info(vi):
    try:
        if vi is None or not vi.type.tensor_type.shape.dim:
            return None
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            if d.dim_value:
                dims.append(int(d.dim_value))
            else:
                return None
        return dims
    except Exception:
        return None

def build_value_info_map(model):
    m = {}
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.name:
            sh = tensor_shape_from_value_info(vi)
            if sh is not None:
                m[vi.name] = sh
    return m

def find_initializer(model, name):
    for init in model.graph.initializer:
        if init.name == name:
            return init
    return None

def add_initializer(model, tensor):
    for i, init in enumerate(model.graph.initializer):
        if init.name == tensor.name:
            model.graph.initializer[i] = tensor
            return
    model.graph.initializer.append(tensor)

def infer_shapes_safe(model):
    try:
        inferred = shape_inference.infer_shapes(model)
        return inferred
    except Exception as e:
        print("Warning: shape inference failed:", e)
        return model

def print_model_summary(model):
    print("=== model summary ===")
    print("Graph inputs:")
    for vi in model.graph.input:
        try:
            print(" ", vi.name, "type:", vi.type.WhichOneof("value"))
        except Exception:
            print(" ", vi.name, "type: <err>")
    print("Initializers:", [init.name for init in model.graph.initializer])
    print("Nodes:")
    for i, n in enumerate(model.graph.node):
        print(f"  [{i}] {n.name} op={n.op_type} inputs={list(n.input)} outputs={list(n.output)}")
    print("=====================")

# ---------- config ----------
# Remove Div and Clip from ALLOWED_OPS so padding does not propagate through them
ALLOWED_OPS = {"Add", "Floor"}
SENSITIVE_OPS = {"Softmax", "LogSoftmax", "Exp", "Log", "ReduceSum", "ReduceMean", "ArgMax", "ArgMin"}
# Explicitly skip these ops entirely for padding propagation/post-processing
SKIP_OPS = {"Div", "Clip"}

# ---------- helpers ----------
def is_conv_bias_shape(shape):
    """
    判断是否是 Conv-like bias 的形状（例如 1 x C x 1 x 1）。
    依据你的描述：严格判定为 rank==4 且 [0]==1 且 [2]==1 且 [3]==1。
    如需更宽松可以在这里扩展。
    """
    try:
        if shape is None:
            return False
        if len(shape) == 4 and shape[0] == 1 and shape[2] == 1 and shape[3] == 1:
            return True
    except Exception:
        pass
    return False

# ---------- cycle detection ----------
def detect_cycle_in_nodes(nodes):
    name_to_producer = {}
    for idx, n in enumerate(nodes):
        for out in n.output:
            name_to_producer[out] = idx
    adj = [[] for _ in nodes]
    for idx, n in enumerate(nodes):
        for inp in n.input:
            if inp in name_to_producer:
                p = name_to_producer[inp]
                adj[p].append(idx)
    visited = [0] * len(nodes); stack = []
    def dfs(u):
        visited[u] = 1; stack.append(u)
        for v in adj[u]:
            if visited[v] == 0:
                res = dfs(v)
                if res: return res
            elif visited[v] == 1:
                if v in stack:
                    i = stack.index(v)
                    return stack[i:] + [v]
                else:
                    return [v, u, v]
        stack.pop(); visited[u] = 2; return None
    for i in range(len(nodes)):
        if visited[i] == 0:
            cyc = dfs(i)
            if cyc:
                return True, cyc
    return False, None

# ---------- original shapes bookkeeping ----------
def record_original_shapes(model, verbose=False):
    inferred = infer_shapes_safe(model)
    val_map = build_value_info_map(inferred)
    for init in inferred.graph.initializer:
        try:
            arr = numpy_helper.to_array(init)
            val_map[init.name] = list(arr.shape)
        except Exception:
            pass
    if verbose:
        print("Recorded original shapes for", len(val_map), "tensors")
    return val_map

def clear_value_info_except_inputs(model, verbose=False):
    # 只删除 graph.value_info；不要修改 graph.output 的 shape（否则会导致 shape-infer 的 rank mismatch）
    if len(model.graph.value_info) > 0 and verbose:
        print(f"Clearing {len(model.graph.value_info)} graph.value_info entries...")
    del model.graph.value_info[:]
    # 不再清除 graph.output.shape dims

# ---------- pad planning (MatMul/Gemm) ----------
def pad_mat_plan(model, node, val_shape_map, original_shapes, verbose=False):
    """
    plan fields:
      - new_inits, new_nodes_before, modified_node, rewires, renames,
        need_slice, slice_node, runtime_pad_inserted, modified
    """
    plan = {"new_inits":[], "new_nodes_before":[], "modified_node":None, "rewires":[],
            "renames":[], "need_slice":False, "slice_node":None, "runtime_pad_inserted":False, "modified":False}

    def pad_numpy_array(arr, target_shape):
        pad_width=[]
        for i in range(arr.ndim):
            orig = arr.shape[i]; targ = target_shape[i]
            if targ < orig: raise ValueError("target smaller")
            pad_width.append((0, targ-orig))
        return np.pad(arr, pad_width, mode='constant', constant_values=0)

    # Only handle MatMul/Gemm (skip Conv entirely)
    if node.op_type not in ("MatMul", "Gemm"):
        return plan

    # get A/B
    if node.op_type == "MatMul":
        a_name = node.input[0] if len(node.input)>0 else None
        b_name = node.input[1] if len(node.input)>1 else None
    else:
        a_name = node.input[0] if len(node.input)>0 else None
        b_name = node.input[1] if len(node.input)>1 else None

    # Try val_shape_map, fallback to original_shapes, fallback to initializer shape
    a_shape = val_shape_map.get(a_name)
    if a_shape is None:
        a_shape = original_shapes.get(a_name)
    if a_shape is None:
        ai = find_initializer(model, a_name)
        if ai is not None:
            try:
                a_shape = list(numpy_helper.to_array(ai).shape)
            except Exception:
                a_shape = None

    b_shape = val_shape_map.get(b_name)
    if b_shape is None:
        b_shape = original_shapes.get(b_name)
    if b_shape is None:
        bi = find_initializer(model, b_name)
        if bi is not None:
            try:
                b_shape = list(numpy_helper.to_array(bi).shape)
            except Exception:
                b_shape = None

    if a_shape is None or b_shape is None:
        if verbose:
            print(f"  [WARN] cannot determine shapes for node {node.name} -> skip")
        return plan
    if len(a_shape)<2 or len(b_shape)<2:
        if verbose:
            print(f"  [WARN] rank<2 for node {node.name} -> skip")
        return plan

    a_r,a_c = a_shape[-2], a_shape[-1]
    b_r,b_c = b_shape[-2], b_shape[-1]
    targ_a_r,targ_a_c = next_mult8(a_r), next_mult8(a_c)
    targ_b_r,targ_b_c = next_mult8(b_r), next_mult8(b_c)

    if targ_a_r==a_r and targ_a_c==a_c and targ_b_r==b_r and targ_b_c==b_c:
        return plan

    plan["modified"] = True
    if verbose:
        print(f"  [PLAN] Node {node.name} ({node.op_type}): A {a_shape} -> ({targ_a_r},{targ_a_c}), B {b_shape} -> ({targ_b_r},{targ_b_c})")

    def pad_arr(arr, target_shape):
        pad_width=[]
        for i in range(arr.ndim):
            orig = arr.shape[i]; targ = target_shape[i]
            if targ < orig:
                raise ValueError("target smaller")
            pad_width.append((0, targ-orig))
        return np.pad(arr, pad_width, mode='constant', constant_values=0)

    # handle initializer padding for A, B (only initializers)
    new_a = a_name
    ai = find_initializer(model, a_name)
    if ai is not None and (targ_a_r!=a_r or targ_a_c!=a_c):
        arr = numpy_helper.to_array(ai)
        tgt = list(arr.shape); tgt[-2]=targ_a_r; tgt[-1]=targ_a_c
        new_arr = pad_arr(arr, tuple(tgt))
        new_name = unique_name(a_name + "_padded")
        plan["new_inits"].append(numpy_helper.from_array(new_arr, name=new_name))
        new_a = new_name
        if verbose:
            print(f"    will pad initializer A {a_name} -> {new_name} shape {new_arr.shape}")
    else:
        if ai is None and (targ_a_r!=a_r or targ_a_c!=a_c):
            if verbose:
                print(f"    A '{a_name}' is runtime and needs padding -> policy: DO NOT insert runtime Pad for A (skip)")

    new_b = b_name
    bi = find_initializer(model, b_name)
    if bi is not None and (targ_b_r!=b_r or targ_b_c!=b_c):
        arr = numpy_helper.to_array(bi)
        tgt = list(arr.shape); tgt[-2]=targ_b_r; tgt[-1]=targ_b_c
        new_arr = pad_arr(arr, tuple(tgt))
        new_name = unique_name(b_name + "_padded")
        plan["new_inits"].append(numpy_helper.from_array(new_arr, name=new_name))
        new_b = new_name
        if verbose:
            print(f"    will pad initializer B {b_name} -> {new_name} shape {new_arr.shape}")
    else:
        if bi is None and (targ_b_r!=b_r or targ_b_c!=b_c):
            if verbose:
                print(f"    B '{b_name}' is runtime and needs padding -> policy: DO NOT insert runtime Pad for B (skip)")

    # create modified node (with tmp output)
    new_node = copy.deepcopy(node)
    if len(new_node.input)>=1: new_node.input[0]=new_a
    if len(new_node.input)>=2: new_node.input[1]=new_b
    orig_out = node.output[0] if len(node.output)>0 else None
    if orig_out is None:
        if verbose:
            print("    [WARN] node has no output -> skip")
        return plan
    tmp_out = unique_name(orig_out + "_expanded")
    new_node.output[0] = tmp_out
    plan["modified_node"] = new_node

    # build consumer map
    consumers = {}
    for idx, n in enumerate(model.graph.node):
        for ii, inp in enumerate(n.input):
            consumers.setdefault(inp, []).append((n, ii, idx))

    # Find tail-chains starting from consumers of orig_out
    tail_chains = []
    if orig_out in consumers:
        for (cn, ii, idxn) in consumers[orig_out]:
            # treat Slice and SKIP_OPS as blockers
            if cn.op_type == "Slice":
                continue
            if cn.op_type in SKIP_OPS:
                if verbose:
                    print(f"    skip consumer {cn.name} (SKIP_OP) for orig_out {orig_out}")
                continue
            if cn.op_type in ALLOWED_OPS:
                chain = []
                cur_node = cn; cur_idx = idxn
                chain.append((cur_node, cur_idx))
                while True:
                    if len(cur_node.output)==0:
                        break
                    cur_out = cur_node.output[0]
                    found=False
                    for j in range(cur_idx+1, len(model.graph.node)):
                        cand = model.graph.node[j]
                        # stop propagation through SKIP_OPS or Slice
                        if cand.op_type in SKIP_OPS:
                            continue
                        if any(inp == cur_out for inp in cand.input) and cand.op_type in ALLOWED_OPS:
                            chain.append((cand, j))
                            cur_node = cand; cur_idx = j; found=True
                            break
                    if not found:
                        break
                tail_chains.append(chain)

    if verbose:
        print(f"    Found {len(tail_chains)} tail chains starting from consumers of '{orig_out}'")

    # handle independent consumers
    for (cn, inp_idx, cn_idx) in consumers.get(orig_out, []):
        in_tail = False
        for chain in tail_chains:
            if chain and chain[0][0].name == cn.name:
                in_tail = True
                break
        if in_tail:
            continue

        # Completely ignore Div and Clip consumers (do not attempt to pad through them)
        if cn.op_type in SKIP_OPS:
            if verbose:
                print(f"    skip consumer {cn.name} (SKIP_OP) for orig_out {orig_out}")
            continue

        if cn.op_type == "Slice":
            if verbose:
                print(f"    skip consumer {cn.name} (Slice) for orig_out {orig_out}")
            continue

        if cn.op_type == "Add":
            for ii, iname in enumerate(list(cn.input)):
                if iname != orig_out:
                    other_name = iname
                    other_shape = val_shape_map.get(other_name)
                    if other_shape is None:
                        other_shape = original_shapes.get(other_name)
                    if other_shape is None:
                        bi = find_initializer(model, other_name)
                        if bi is not None:
                            try:
                                other_shape = list(numpy_helper.to_array(bi).shape)
                            except Exception:
                                other_shape = None
                    if other_shape is None:
                        if verbose:
                            print(f"    [WARN] cannot determine shape for consumer {cn.name} other input {other_name}; skipping pad attempt")
                        continue

                    # If other_shape looks like conv bias (e.g., 1 x C x 1 x 1), skip padding
                    if is_conv_bias_shape(other_shape):
                        if verbose:
                            print(f"    detected conv-bias shape for {other_name} -> skip pad (leave as conv bias)")
                        continue

                    if other_shape[-1] != targ_b_c:
                        if find_initializer(model, other_name) is not None:
                            arr = numpy_helper.to_array(find_initializer(model, other_name))
                            tgt = list(arr.shape); tgt[-1] = targ_b_c
                            new_arr = pad_numpy_array(arr, tuple(tgt))
                            new_name = unique_name(other_name + "_padded")
                            plan["new_inits"].append(numpy_helper.from_array(new_arr, name=new_name))
                            plan["rewires"].append((cn.name, ii, other_name, new_name))
                            if verbose:
                                print(f"    will pad consumer initializer {other_name} -> {new_name} for node {cn.name}")
                        else:
                            pads = [0] * (len(other_shape) * 2)
                            pads[len(other_shape) - 1] = targ_b_c - other_shape[-1]
                            pads_name = unique_name(other_name + "_pads")
                            pads_init = helper.make_tensor(pads_name, TensorProto.INT64, dims=(len(pads),),
                                                           vals=np.array(pads, dtype=np.int64))
                            plan["new_inits"].append(pads_init)
                            pad_val_name = unique_name(other_name + "_pad_val")
                            pad_val_init = helper.make_tensor(pad_val_name, TensorProto.FLOAT, dims=(), vals=[0.0])
                            plan["new_inits"].append(pad_val_init)
                            pad_out_name = unique_name(other_name + "_padded")
                            pad_node = helper.make_node("Pad", inputs=[other_name, pads_name, pad_val_name],
                                                        outputs=[pad_out_name],
                                                        name=unique_name("Pad_for_" + other_name))
                            plan["new_nodes_before"].append(pad_node)
                            plan["rewires"].append((cn.name, ii, other_name, pad_out_name))
                            plan["runtime_pad_inserted"] = True
                            if verbose:
                                print(f"    will insert runtime Pad for consumer {cn.name} input {other_name} -> {pad_out_name}")

        else:
            if cn.op_type in SENSITIVE_OPS:
                if not plan.get("need_slice", False):
                    starts = [0, 0]
                    ends = [a_r, b_c]
                    out_shape = None
                    if orig_out in val_shape_map:
                        out_shape = val_shape_map[orig_out]
                    else:
                        out_shape = original_shapes.get(orig_out)
                    if out_shape is None:
                        rank = max(len(a_shape), len(b_shape))
                        out_shape = [None] * rank
                        out_shape[-2] = a_r; out_shape[-1] = b_c
                    axes = [len(out_shape) - 2, len(out_shape) - 1]
                    sname = unique_name(orig_out + "_slice_starts")
                    ename = unique_name(orig_out + "_slice_ends")
                    aname = unique_name(orig_out + "_slice_axes")
                    sinit = helper.make_tensor(sname, TensorProto.INT64, dims=(len(starts),),
                                               vals=np.array(starts, dtype=np.int64))
                    einit = helper.make_tensor(ename, TensorProto.INT64, dims=(len(ends),),
                                               vals=np.array(ends, dtype=np.int64))
                    ainit = helper.make_tensor(aname, TensorProto.INT64, dims=(len(axes),),
                                               vals=np.array(axes, dtype=np.int64))
                    plan["new_inits"].extend([sinit, einit, ainit])
                    slice_node = helper.make_node("Slice", inputs=[tmp_out, sname, ename, aname], outputs=[orig_out],
                                                  name=unique_name("Slice_back_" + orig_out))
                    plan["slice_node"] = slice_node
                    plan["need_slice"] = True
                    if verbose:
                        print(f"    consumer {cn.name} is sensitive -> plan slice after modified node to restore {orig_out}")

    # process tail_chains
    plan_slice_needed = False
    for chain in tail_chains:
        first_node, first_idx = chain[0]
        last_node, last_idx = chain[-1]
        for ii, inp in enumerate(first_node.input):
            if inp == orig_out:
                plan["rewires"].append((first_node.name, ii, inp, tmp_out))
                if verbose:
                    print(f"    plan rewire: {first_node.name}.input[{ii}] {inp} -> {tmp_out}")

        if first_node.op_type == "Add":
            bias_idx = None
            for ii, inp in enumerate(first_node.input):
                if inp != orig_out:
                    bias_idx = ii; break
            if bias_idx is not None:
                bias_name = first_node.input[bias_idx]
                bi_init = find_initializer(model, bias_name)
                if bi_init is not None:
                    arr = numpy_helper.to_array(bi_init)
                    # If arr looks like conv-bias (1xC x1x1), skip padding
                    if is_conv_bias_shape(list(arr.shape)):
                        if verbose:
                            print(f"      bias {bias_name} looks like conv-bias {list(arr.shape)} -> skip pad")
                    else:
                        if arr.ndim==0:
                            if verbose:
                                print(f"      bias {bias_name} scalar -> no pad")
                        else:
                            orig_bias_len = arr.shape[-1]
                            if targ_b_c == orig_bias_len:
                                if verbose:
                                    print(f"      bias {bias_name} already matches")
                            else:
                                tgt = list(arr.shape); tgt[-1]=targ_b_c
                                new_arr = pad_numpy_array(arr, tuple(tgt))
                                new_name = unique_name(bias_name + "_padded")
                                plan["new_inits"].append(numpy_helper.from_array(new_arr, name=new_name))
                                plan["rewires"].append((first_node.name, bias_idx, bias_name, new_name))
                                if verbose:
                                    print(f"      will pad bias init {bias_name} -> {new_name} shape {new_arr.shape}")
                else:
                    bias_shape = original_shapes.get(bias_name)
                    if bias_shape is None:
                        for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
                            if vi.name == bias_name:
                                sh = tensor_shape_from_value_info(vi)
                                if sh is not None:
                                    bias_shape = sh; break
                    if bias_shape is None:
                        if verbose:
                            print(f"      [WARN] cannot determine runtime bias {bias_name} shape; skipping runtime pad")
                    else:
                        # If bias_shape looks like conv-bias (1xC x1x1), skip runtime pad
                        if is_conv_bias_shape(bias_shape):
                            if verbose:
                                print(f"      bias {bias_name} runtime shape {bias_shape} looks like conv-bias -> skip runtime pad")
                        else:
                            pads = [0] * (len(bias_shape)*2)
                            pads[len(bias_shape)-1] = targ_b_c - bias_shape[-1]
                            pads_name = unique_name(bias_name + "_pads")
                            sinit = helper.make_tensor(pads_name, TensorProto.INT64, dims=(len(pads),), vals=np.array(pads, dtype=np.int64))
                            plan["new_inits"].append(sinit)
                            pad_val_name = unique_name(bias_name + "_pad_val")
                            pad_val_init = helper.make_tensor(pad_val_name, TensorProto.FLOAT, dims=(), vals=[0.0])
                            plan["new_inits"].append(pad_val_init)
                            pad_out = unique_name(bias_name + "_padded")
                            pad_node = helper.make_node("Pad", inputs=[bias_name, pads_name, pad_val_name], outputs=[pad_out], name=unique_name("Pad_for_"+bias_name))
                            plan["new_nodes_before"].append(pad_node)
                            plan["rewires"].append((first_node.name, bias_idx, bias_name, pad_out))
                            plan["runtime_pad_inserted"]=True
                            if verbose:
                                print(f"      will insert runtime Pad for bias {bias_name} -> {pad_out}")

        if len(last_node.output)>0:
            last_orig_out = last_node.output[0]
            tmp_last_out = unique_name(last_orig_out + "_expanded")
            plan["renames"].append((last_node.name, last_orig_out, tmp_last_out))
            if verbose:
                print(f"    plan rename: {last_node.name} output {last_orig_out} -> {tmp_last_out}")
            starts=[0,0]; ends=[a_r, b_c]
            out_shape = None
            if orig_out in val_shape_map:
                out_shape = val_shape_map[orig_out]
            else:
                out_shape = original_shapes.get(orig_out)
            if out_shape is None:
                rank = max(len(a_shape), len(b_shape))
                out_shape = [None]*rank
                out_shape[-2]=a_r; out_shape[-1]=b_c
            axes=[len(out_shape)-2, len(out_shape)-1]
            sname = unique_name(last_orig_out + "_slice_starts")
            ename = unique_name(last_orig_out + "_slice_ends")
            aname = unique_name(last_orig_out + "_slice_axes")
            sinit = helper.make_tensor(sname, TensorProto.INT64, dims=(len(starts),), vals=np.array(starts, dtype=np.int64))
            einit = helper.make_tensor(ename, TensorProto.INT64, dims=(len(ends),), vals=np.array(ends, dtype=np.int64))
            ainit = helper.make_tensor(aname, TensorProto.INT64, dims=(len(axes),), vals=np.array(axes, dtype=np.int64))
            plan["new_inits"].extend([sinit, einit, ainit])
            slice_node = helper.make_node("Slice", inputs=[tmp_last_out, sname, ename, aname], outputs=[last_orig_out], name=unique_name("Slice_back_"+last_orig_out))
            plan["slice_node"] = slice_node
            plan["need_slice"] = True
            plan_slice_needed = True
        else:
            if verbose:
                print("    [WARN] last tail node has no outputs; cannot plan rename/slice")

    # BFS sensitive detection for no-tail case (kept)
    if len(tail_chains)==0:
        consumers_map = {}
        for n in model.graph.node:
            for ii, inp in enumerate(n.input):
                consumers_map.setdefault(inp, []).append(n)
        visited=set(); q=deque([orig_out]); sens=False
        while q:
            cur = q.popleft()
            if cur in visited: continue
            visited.add(cur)
            for cn in consumers_map.get(cur, []):
                # treat SKIP_OPS as blockers for propagation
                if cn.op_type == "Slice":
                    continue
                if cn.op_type in SKIP_OPS:
                    if verbose:
                        print(f"    BFS: stop propagation at {cn.name} (SKIP_OP)")
                    continue
                if cn.op_type in SENSITIVE_OPS:
                    if verbose:
                        print(f"    found sensitive consumer {cn.name} consuming {cur}")
                    sens=True; q.clear(); break
                for out in cn.output:
                    if out and out not in visited: q.append(out)
        if sens or plan["runtime_pad_inserted"]:
            starts=[0,0]; ends=[a_r, b_c]
            out_shape = None
            if orig_out in val_shape_map:
                out_shape = val_shape_map[orig_out]
            else:
                out_shape = original_shapes.get(orig_out)
            if out_shape is None:
                rank = max(len(a_shape), len(b_shape))
                out_shape = [None]*rank
                out_shape[-2]=a_r; out_shape[-1]=b_c
            axes=[len(out_shape)-2, len(out_shape)-1]
            sname = unique_name(orig_out + "_slice_starts"); ename = unique_name(orig_out + "_slice_ends"); aname = unique_name(orig_out + "_slice_axes")
            sinit = helper.make_tensor(sname, TensorProto.INT64, dims=(len(starts),), vals=np.array(starts, dtype=np.int64))
            einit = helper.make_tensor(ename, TensorProto.INT64, dims=(len(ends),), vals=np.array(ends, dtype=np.int64))
            ainit = helper.make_tensor(aname, TensorProto.INT64, dims=(len(axes),), vals=np.array(axes, dtype=np.int64))
            plan["new_inits"].extend([sinit, einit, ainit])
            slice_node = helper.make_node("Slice", inputs=[tmp_out, sname, ename, aname], outputs=[orig_out], name=unique_name("Slice_back_" + orig_out))
            plan["slice_node"] = slice_node; plan["need_slice"] = True
            plan_slice_needed = True
            if verbose:
                print(f"    plan: will insert Slice immediately after modified node to restore {orig_out}")
        else:
            if verbose:
                print("    plan: no tail chains and no sensitive consumer reachable -> no slice needed")

    return plan

# ---------- apply plan with cycle check AND topo-sort ----------
def apply_plan_with_cycle_check(model, original_nodes, node_index, plan, verbose=False):
    """
    Build tentative nodes (with new_nodes_before + modified_node + optional slice_node),
    apply renames/rewires to the tentative list, then topo-sort the tentative node list
    (Kahn). If topo-sort fails (cycle/missing producer), return original_nodes and False.
    """
    tent = [copy.deepcopy(n) for n in original_nodes]

    # build new_segment (deepcopy)
    new_segment = []
    for n in plan["new_nodes_before"]:
        new_segment.append(copy.deepcopy(n))
    if plan["modified_node"] is not None:
        new_segment.append(copy.deepcopy(plan["modified_node"]))
    if plan["need_slice"] and plan["slice_node"] is not None:
        new_segment.append(copy.deepcopy(plan["slice_node"]))

    # insert new_segment at node_index (replace original node at node_index as the plan expects)
    tent = tent[:node_index] + new_segment + tent[node_index+1:]

    # Apply renames (outputs)
    for (nname, old_out, new_out) in plan.get("renames", []):
        found = False
        for tn in tent:
            if tn.name == nname:
                for oi, o in enumerate(tn.output):
                    if o == old_out:
                        tn.output[oi] = new_out
                        found = True
        if not found and verbose:
            print(f"    [SIM-WARN] rename target node {nname} not found in tentative nodes (rename {old_out}->{new_out})")

    # Apply rewires (inputs)
    for (cname, input_idx, old_inp, new_inp) in plan.get("rewires", []):
        found = False
        for tn in tent:
            if tn.name == cname:
                if input_idx < len(tn.input) and tn.input[input_idx] == old_inp:
                    tn.input[input_idx] = new_inp
                    found = True
                else:
                    replaced = False
                    for ii, val in enumerate(tn.input):
                        if val == old_inp:
                            tn.input[ii] = new_inp
                            replaced = True
                            if verbose:
                                print(f"    [SIM] fallback rewiring {cname}.input[{ii}] {old_inp} -> {new_inp}")
                    if replaced:
                        found = True
        if not found and verbose:
            print(f"    [SIM-WARN] rewire target {cname} not found or input mismatch (rewire {old_inp}->{new_inp})")

    # Build mapping: output_name -> producer_node_index (in tent list)
    name_to_producer = {}
    for idx, n in enumerate(tent):
        for out in n.output:
            name_to_producer[out] = idx

    # Build adjacency and indegree based solely on dependencies among tent nodes
    adjacency = defaultdict(list)
    indegree = [0] * len(tent)
    for idx, n in enumerate(tent):
        for inp in n.input:
            if inp in name_to_producer:
                p = name_to_producer[inp]
                adjacency[p].append(idx)
                indegree[idx] += 1

    # Kahn's algorithm
    q = deque([i for i, d in enumerate(indegree) if d == 0])
    sorted_nodes = []
    while q:
        u = q.popleft()
        sorted_nodes.append(tent[u])
        for v in adjacency.get(u, []):
            indegree[v] -= 1
            if indegree[v] == 0:
                q.append(v)

    if len(sorted_nodes) != len(tent):
        # cannot topo-sort -> cycle or missing producer within tentative set
        info = "CYCLE_DETECTED\n"
        info += "Tentative node ordering cannot be topologically sorted (cycle or missing producer).\n"
        info += "Tentative nodes (idx:name, op):\n"
        for i, n in enumerate(tent):
            info += f"  [{i}] {n.name} op={n.op_type} inputs={list(n.input)} outputs={list(n.output)}\n"
        if verbose:
            print("  [SIM] Topo-sort failed for tentative nodes. Returning original nodes.")
        return original_nodes, False, info
    else:
        return sorted_nodes, True, "NO_CYCLE"

# ---------- post-process mismatches ----------
def post_process_shape_mismatches(model, original_shapes, verbose=False):
    inf = infer_shapes_safe(model)
    new_val_map = build_value_info_map(inf)
    for init in model.graph.initializer:
        try:
            arr = numpy_helper.to_array(init)
            new_val_map[init.name] = list(arr.shape)
        except Exception:
            pass

    consumers = defaultdict(list)
    for idx, n in enumerate(model.graph.node):
        for ii, inp in enumerate(n.input):
            consumers[inp].append((n, ii))

    insert_before = defaultdict(list)

    for prov_name, new_shape in list(new_val_map.items()):
        orig_shape = original_shapes.get(prov_name)
        if orig_shape is None or new_shape == orig_shape:
            continue
        if verbose:
            print(f"Post-process: provider '{prov_name}' changed shape: orig={orig_shape} new={new_shape}")

        for (cn, inp_idx) in consumers.get(prov_name, []):
            # skip Div/Clip entirely
            if cn.op_type in SKIP_OPS:
                if verbose:
                    print(f"  skip post-process for consumer {cn.name} (SKIP_OP={cn.op_type})")
                continue
            if cn.op_type in SENSITIVE_OPS:
                if orig_shape is None:
                    continue
                starts = [0] * len(orig_shape)
                ends = list(orig_shape)
                axes = list(range(len(orig_shape)))
                sname = unique_name(cn.name + "_prov_slice_starts")
                ename = unique_name(cn.name + "_prov_slice_ends")
                aname = unique_name(cn.name + "_prov_slice_axes")
                sinit = helper.make_tensor(sname, TensorProto.INT64, dims=(len(starts),), vals=np.array(starts, dtype=np.int64))
                einit = helper.make_tensor(ename, TensorProto.INT64, dims=(len(ends),), vals=np.array(ends, dtype=np.int64))
                ainit = helper.make_tensor(aname, TensorProto.INT64, dims=(len(axes),), vals=np.array(axes, dtype=np.int64))
                slice_out = unique_name(prov_name + "_to_origshape")
                slice_node = helper.make_node("Slice", inputs=[prov_name, sname, ename, aname], outputs=[slice_out], name=unique_name("Slice_restore_"+prov_name))
                insert_before[cn.name].append((sinit, einit, ainit, slice_node))
                cn.input[inp_idx] = slice_out
                if verbose:
                    print(f"  inserted Slice before consumer {cn.name} to restore {prov_name} -> {slice_out}")
            else:
                last_dim = new_shape[-1] if len(new_shape)>0 else None
                for ii, other in enumerate(list(cn.input)):
                    if other == prov_name:
                        continue
                    other_shape = original_shapes.get(other) or new_val_map.get(other)
                    if other_shape is None:
                        bi = find_initializer(model, other)
                        if bi is not None:
                            try:
                                other_shape = list(numpy_helper.to_array(bi).shape)
                            except Exception:
                                other_shape = None
                    if other_shape is None:
                        if verbose:
                            print(f"  cannot determine shape for other input {other} of {cn.name}; skipping")
                        continue
                    # If other looks like conv-bias, skip padding
                    if is_conv_bias_shape(other_shape):
                        if verbose:
                            print(f"  other {other} looks like conv-bias {other_shape} -> skip post-pad")
                        continue
                    if last_dim is None or other_shape[-1] == last_dim:
                        continue
                    bi = find_initializer(model, other)
                    if bi is not None:
                        arr = numpy_helper.to_array(bi)
                        pad_width = []
                        for idim in range(arr.ndim):
                            if idim == arr.ndim - 1:
                                pad_width.append((0, last_dim - arr.shape[-1]))
                            else:
                                pad_width.append((0,0))
                        new_arr = np.pad(arr, pad_width, mode='constant', constant_values=0)
                        new_name = unique_name(other + "_padded_post")
                        new_init = numpy_helper.from_array(new_arr, name=new_name)
                        add_initializer(model, new_init)
                        cn.input[ii] = new_name
                        if verbose:
                            print(f"  padded initializer {other} -> {new_name} for consumer {cn.name}")
                    else:
                        pads = [0] * (len(other_shape) * 2)
                        pads[len(other_shape) - 1] = last_dim - other_shape[-1]
                        pads_name = unique_name(other + "_pads_post")
                        pads_init = helper.make_tensor(pads_name, TensorProto.INT64, dims=(len(pads),), vals=np.array(pads, dtype=np.int64))
                        pad_val_name = unique_name(other + "_pad_val_post")
                        pad_val_init = helper.make_tensor(pad_val_name, TensorProto.FLOAT, dims=(), vals=[0.0])
                        pad_out = unique_name(other + "_padded_post")
                        pad_node = helper.make_node("Pad", inputs=[other, pads_name, pad_val_name], outputs=[pad_out], name=unique_name("Pad_for_post_" + other))
                        insert_before[cn.name].append((pads_init, pad_val_init, None, pad_node))
                        cn.input[ii] = pad_out
                        if verbose:
                            print(f"  inserted runtime Pad for {other} -> {pad_out} before {cn.name}")

    if not insert_before:
        if verbose:
            print("Post-process: no insertions needed")
        return model

    for lst in insert_before.values():
        for item in item[:3] if False else lst:  # ensure compatibility when item shorter
            for t in item[:3]:
                if t is None:
                    continue
                if isinstance(t, onnx.TensorProto):
                    add_initializer(model, t)

    new_nodes = []
    for n in model.graph.node:
        if n.name in insert_before:
            for (sinit, einit, ainit, helper_node) in insert_before[n.name]:
                new_nodes.append(helper_node)
        new_nodes.append(n)
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    return model

# ---------- topo violation checker (debug helper) ----------
def check_topo_violations(model, verbose=False):
    name_to_index = {}
    for i, n in enumerate(model.graph.node):
        for o in n.output:
            name_to_index[o] = i
    for i, n in enumerate(model.graph.node):
        for inp in n.input:
            # ignore graph inputs / initializers
            if any(inp == gi.name for gi in model.graph.input):
                continue
            if any(init.name == inp for init in model.graph.initializer):
                continue
            if inp in name_to_index and name_to_index[inp] > i:
                if verbose:
                    print("Topo violation:", n.name, "uses", inp, "produced later at node index", name_to_index[inp])
                return False
    return True

def list_non_tensor_value_infos(model):
    bad=[]
    for kind, lst in (("input", model.graph.input),
                      ("value_info", model.graph.value_info),
                      ("output", model.graph.output)):
        for vi in lst:
            try:
                cls = vi.type.WhichOneof("value")
            except Exception:
                cls = "<err>"
            if cls != "tensor_type":
                bad.append((kind, vi.name, cls))
    return bad

# ---------- main processing ----------
def process_model(input_path, output_path, verbose=False):
    model = onnx.load(input_path)
    if verbose:
        print("Loaded model; summary before changes:")
        print_model_summary(model)

    original_shapes = record_original_shapes(model, verbose=verbose)

    clear_value_info_except_inputs(model, verbose=verbose)

    inferred = infer_shapes_safe(model)
    val_shape_map = build_value_info_map(inferred)
    for init in model.graph.initializer:
        try:
            arr = numpy_helper.to_array(init)
            val_shape_map[init.name] = list(arr.shape)
        except Exception:
            pass

    original_nodes = list(model.graph.node)
    new_node_list = []
    any_mod = False
    rename_records = []

    idx = 0
    while idx < len(original_nodes):
        node = original_nodes[idx]
        # Only process MatMul/Gemm (skip Conv)
        if node.op_type in ("MatMul", "Gemm"):
            if verbose:
                print(f"--- checking node [{idx}] {node.name} op={node.op_type} ---")
            plan = pad_mat_plan(model, node, val_shape_map, original_shapes, verbose=verbose)
            if not plan["modified"]:
                if verbose:
                    print("  no modification planned for this node.")
                new_node_list.append(node)
                idx += 1
                continue

            for new_init in plan["new_inits"]:
                if verbose:
                    print(f"Adding initializer: {new_init.name} (dims={list(new_init.dims)})")
                add_initializer(model, new_init)
                try:
                    arr = numpy_helper.to_array(new_init)
                    val_shape_map[new_init.name] = list(arr.shape)
                except Exception:
                    pass

            combined = new_node_list + original_nodes[idx:]
            node_index_in_combined = len(new_node_list)
            tent_nodes, applied, info = apply_plan_with_cycle_check(model, combined, node_index_in_combined, plan, verbose=verbose)
            if verbose:
                print("Simulation result:", applied, info.splitlines()[0])
            if not applied:
                if verbose:
                    print("  Cycle detected applying plan for node", node.name)
                    print(info)
                new_node_list.append(node)
                idx += 1
                continue
            else:
                any_mod = True
                seg_len = len(plan["new_nodes_before"]) + 1 + (1 if plan["need_slice"] else 0)
                new_prefix_len = node_index_in_combined + seg_len
                # tent_nodes is already topologically sorted list of nodes (the whole combined list)
                new_node_list = tent_nodes[:new_prefix_len]
                original_nodes = tent_nodes
                for (nname, old_out, new_out) in plan.get("renames", []):
                    # Determine if we need slice restoration for this renamed output
                    # Use plan["need_slice"] to decide per-plan; store rename record for sanitizer
                    rename_records.append((old_out, new_out, bool(plan["need_slice"])))
                    if verbose:
                        print(f"Recorded rename: {old_out} -> {new_out}, need_slice={bool(plan['need_slice'])}")
                idx = new_prefix_len
                if verbose:
                    print(f"  Applied plan for {node.name}, advanced idx to {idx}")
                continue
        else:
            new_node_list.append(node)
            idx += 1

    if any_mod:
        if verbose:
            print("Committing modifications into graph.node ...")
        del model.graph.node[:]
        model.graph.node.extend(new_node_list)

        rename_map = {}
        slice_targets = set()
        for (old, new, need_slice) in rename_records:
            rename_map[old] = new
            if need_slice:
                slice_targets.add(old)

        if verbose:
            print("Sanitizer: processing rename_records ...")
            for old, new, need_slice in rename_records:
                print(f"  rename record: {old} -> {new}, need_slice={need_slice}")

        def sanitize_value_infos(m):
            for vi_list in (m.graph.input, m.graph.value_info, m.graph.output):
                for vi in list(vi_list):
                    if vi.name in rename_map and vi.name not in slice_targets:
                        newname = rename_map[vi.name]
                        if verbose:
                            print(f"Sanitizer: renaming value_info '{vi.name}' -> '{newname}'")
                        vi.name = newname

            valid_names = set()
            for vi in m.graph.input: valid_names.add(vi.name)
            for init in m.graph.initializer: valid_names.add(init.name)
            for n in m.graph.node:
                for o in n.output:
                    valid_names.add(o)
            for o in m.graph.output:
                valid_names.add(o.name)
            to_remove = []
            for vi in list(m.graph.value_info):
                if vi.name not in valid_names:
                    to_remove.append(vi)
            for vi in to_remove:
                if verbose:
                    print(f"Sanitizer: removing orphan value_info '{vi.name}'")
                m.graph.value_info.remove(vi)

        sanitize_value_infos(model)

        if verbose:
            print("Running shape inference on sanitized model...")
        model = infer_shapes_safe(model)

        if verbose:
            print_model_summary(model)

        if verbose:
            print("Post-processing shape mismatches to ensure downstream consistency...")
        model = post_process_shape_mismatches(model, original_shapes, verbose=verbose)

        if verbose:
            print("Final shape inference after post-processing...")
        model = infer_shapes_safe(model)

        if verbose:
            print_model_summary(model)

        bad = []
        for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
            try:
                cls = vi.type.WhichOneof("value")
                if cls != 'tensor_type':
                    bad.append((cls, vi.name))
            except Exception:
                bad.append(("malformed", vi.name))
        if bad:
            print("Sanitizer: found non-tensor/malformed value_info entries (names shown). These can crash ORT shape infer:")
            for cls, name in bad:
                print("  ", cls, name)
            print("If you want, I can remove them automatically in a follow-up run.")

        # Final topo check (debug)
        if not check_topo_violations(model, verbose=verbose):
            print("Warning: Topology violations remain after polish_model(). You may need to inspect the graph.")
        onnx.save(model, output_path)
        print("Saved modified model to", output_path)
    else:
        dbg_out = output_path.replace(".onnx", "_debug_nochange.onnx")
        onnx.save(model, dbg_out)
        print("No modifications applied (or all rolled back). Saved debug copy to", dbg_out)

    bad = list_non_tensor_value_infos(model)
    print("Non-tensor value_infos:", bad)

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser(description="Pad MatMul/Gemm weight initializers to mult-of-8 with tail-aware behavior (skip Conv) and ensure topo order")
    parser.add_argument("-i", "--input", required=True, help="input ONNX file")
    parser.add_argument("-o", "--output", required=True, help="output ONNX file")
    parser.add_argument("--verbose", action="store_true", help="verbose debug output")
    args = parser.parse_args()

    print("Padder running")
    process_model(args.input, args.output, verbose=args.verbose)


if __name__ == "__main__":
    main()
