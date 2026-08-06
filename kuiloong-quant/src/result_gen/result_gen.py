# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# result_gen.py
# Merged and adjusted per-user requests including compare feature and compare-only mode.
#  - If --compare_input_file is provided WITHOUT --input, script will *only* run comparison
#    (requires --out_dir to locate txt/hex).
#  - If --input is provided, full export flow runs (and optionally comparison after).
#  - TXT export: one-value-per-line
#  - TOML postprocess writes per-file <file>_width keys; activation/weight/bias widths are computed
#    locally for padding decisions but not written as separate activation_width/weight_width/bias_width.
# """
# from __future__ import annotations
# import argparse
# import os
# import re
# import sys
# import tempfile
# import shutil
# import csv
# from collections import OrderedDict, Counter, defaultdict
# from typing import List, Dict, Optional, Tuple
# import math
# from functools import reduce
# from operator import mul

# # third-party
# try:
#     import onnx
#     from onnx import helper, TensorProto, numpy_helper
# except Exception:
#     # onnx optional when only doing compare-only mode, but import error should be raised if user attempts export flow
#     onnx = None
#     helper = None
#     TensorProto = None
#     numpy_helper = None

# try:
#     import numpy as np
# except Exception:
#     print("ERROR: please install numpy (pip install numpy)")
#     raise

# HAS_ONNXRUNTIME = True
# try:
#     import onnxruntime as ort
# except Exception:
#     HAS_ONNXRUNTIME = False

# try:
#     import toml
# except Exception:
#     print("ERROR: please install toml (pip install toml)")
#     raise

# # -------------------------
# # Small utilities
# # -------------------------
# def ensure_dir(d: str):
#     if not os.path.exists(d):
#         os.makedirs(d, exist_ok=True)

# def safe_name(s: str) -> str:
#     return re.sub(r'[^0-9A-Za-z_.\-]+', '_', s)

# def sanitize(name: str) -> str:
#     return re.sub(r'[\\/*?:"<>|]', "_", name)

# def product(iterable):
#     if not iterable:
#         return 1
#     return reduce(mul, iterable, 1)

# # -------------------------
# # IO helpers (TXT writing revised: one value per line)
# # -------------------------
# def write_array_to_txt(arr: np.ndarray, out_path: str, numeric_format='float', endianness='little'):
#     """
#     Write one value per line.
#     numeric_format: 'float' or 'int'
#     """
#     arr_flat = np.ravel(arr)
#     fmt_int = (numeric_format == 'int')
#     with open(out_path, "w", encoding='utf-8') as f:
#         if fmt_int:
#             for v in arr_flat:
#                 f.write(f"{int(np.round(v))}\n")
#         else:
#             for v in arr_flat:
#                 # full precision
#                 f.write(repr(float(v)) + "\n")

# # -------------------------
# # Primary id & grouping logic (same as before)
# # -------------------------
# def primary_identifier_for_node(node, idx_counter: Dict[str,int], default_prefix="node"):
#     if getattr(node, "name", None):
#         return node.name
#     outs = list(getattr(node, "output", []))
#     if len(outs) > 0 and outs[0]:
#         return outs[0]
#     op = getattr(node, "op_type", "Op")
#     cnt = idx_counter.get(op, 0) + 1
#     idx_counter[op] = cnt
#     return f"{default_prefix}_{op}_{cnt}"

# def build_primary_map(model: "onnx.ModelProto") -> Tuple[OrderedDict, Dict[str, "onnx.NodeProto"]]:
#     primary_map = OrderedDict()
#     first_map = {}
#     idx_counter = {}
#     for n in model.graph.node:
#         pid = primary_identifier_for_node(n, idx_counter)
#         if pid not in primary_map:
#             primary_map[pid] = []
#         primary_map[pid].append(n)
#         if pid not in first_map:
#             first_map[pid] = n
#     return primary_map, first_map

# def find_root_parent_name(name: str, primary_keys_set: set):
#     if not name:
#         return name
#     parts = name.split('_')
#     for i in range(len(parts)-1, 0, -1):
#         cand = '_'.join(parts[:i])
#         if cand in primary_keys_set and cand != name:
#             return cand
#     m = re.match(r"(?i)(.+_softmax_\d+)_.*", name)
#     if m:
#         return m.group(1)
#     return name

# def build_parent_groups(model: "onnx.ModelProto") -> OrderedDict:
#     primary_map, first_map = build_primary_map(model)
#     keys = list(primary_map.keys())
#     keyset = set(keys)
#     groups = OrderedDict()
#     for k in keys:
#         groups[k] = {'parent_node': first_map.get(k, None), 'members': [], 'op_types': Counter()}
#     for pid in keys:
#         root = find_root_parent_name(pid, keyset)
#         if root not in groups:
#             groups[root] = {'parent_node': None, 'members': [], 'op_types': Counter()}
#         for n in primary_map[pid]:
#             groups[root]['members'].append((pid, n))
#             groups[root]['op_types'][n.op_type] += 1
#     for k in list(groups.keys()):
#         if len(groups[k]['members']) == 0:
#             del groups[k]
#     return groups

# def build_name_producer_map(model: "onnx.ModelProto") -> Dict[str, "onnx.NodeProto"]:
#     producer = {}
#     for n in model.graph.node:
#         for out in getattr(n, "output", []):
#             if out and out not in producer:
#                 producer[out] = n
#     return producer

# def build_consumers_map(model: "onnx.ModelProto") -> Dict[str, List["onnx.NodeProto"]]:
#     consumers = defaultdict(list)
#     for n in model.graph.node:
#         for inp in getattr(n, "input", []):
#             if inp:
#                 consumers[inp].append(n)
#     return consumers

# def build_initializer_map(model: "onnx.ModelProto") -> Dict[str, "onnx.TensorProto"]:
#     return {init.name: init for init in model.graph.initializer}

# def classify_initializers_for_node(node: "onnx.NodeProto", init_map: Dict[str, "onnx.TensorProto"]):
#     weights = []
#     biases = []
#     others = []
#     for in_name in getattr(node, "input", []):
#         if not in_name or in_name not in init_map:
#             continue
#         t = init_map[in_name]
#         lname = in_name.lower()
#         shape = list(t.dims) if t.dims else []
#         nd = len(shape)
#         if 'bias' in lname or nd == 1:
#             biases.append(in_name)
#         elif 'weight' in lname or nd > 1:
#             weights.append(in_name)
#         else:
#             if nd == 1:
#                 biases.append(in_name)
#             else:
#                 weights.append(in_name)
#     return weights, biases, others

# def add_tensor_outputs_to_model(model: "onnx.ModelProto", tensor_names: List[str]) -> "onnx.ModelProto":
#     m = onnx.ModelProto()
#     m.CopyFrom(model)
#     existing = set([o.name for o in m.graph.output])
#     known_vi = {vi.name: vi for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
#     for t in tensor_names:
#         if not t or t in existing:
#             continue
#         if t in known_vi:
#             m.graph.output.extend([known_vi[t]])
#             existing.add(t)
#             continue
#         found_init = None
#         for init in m.graph.initializer:
#             if init.name == t:
#                 found_init = init
#                 break
#         if found_init:
#             vi = helper.make_tensor_value_info(t, found_init.data_type, list(found_init.dims))
#             m.graph.output.extend([vi])
#             existing.add(t)
#             continue
#         vi = helper.make_tensor_value_info(t, TensorProto.FLOAT, None)
#         m.graph.output.extend([vi])
#         existing.add(t)
#     return m

# def build_input_feed(model: "onnx.ModelProto", fix_input: Optional[str], input_shape: Optional[List[int]], verbose=False):
#     init_names = {init.name for init in model.graph.initializer}
#     inputs = [vi for vi in model.graph.input if vi.name not in init_names]
#     feed = {}
#     if fix_input:
#         if not os.path.exists(fix_input):
#             raise FileNotFoundError(f"--fix_input path not found: {fix_input}")
#         if fix_input.endswith(".npy"):
#             arr = np.load(fix_input)
#             if len(inputs) == 0:
#                 raise ValueError("Model has no runtime inputs but --fix_input provided")
#             feed[inputs[0].name] = arr
#             if verbose:
#                 print(f"[INFO] Loaded .npy for input {inputs[0].name} shape={arr.shape}")
#             return feed
#         if fix_input.endswith(".npz"):
#             data = np.load(fix_input)
#             for k in data.files:
#                 feed[k] = data[k]
#             if verbose:
#                 print(f"[INFO] Loaded .npz inputs: {list(feed.keys())}")
#             return feed
#         txt = open(fix_input, "r", encoding='utf-8').read().strip().split()
#         nums = [float(x) for x in txt]
#         if len(inputs) == 0:
#             raise ValueError("No model inputs to map text file")
#         vi = inputs[0]
#         shape = None
#         try:
#             dims = vi.type.tensor_type.shape.dim
#             shape = [int(d.dim_value) if (d.dim_value is not None and d.dim_value != 0) else -1 for d in dims]
#         except Exception:
#             shape = None
#         if not shape and input_shape:
#             shape = input_shape
#         if not shape:
#             raise ValueError("Cannot determine input shape; provide --input_shape")
#         size = int(np.prod([s if s>0 else 1 for s in shape]))
#         if len(nums) < size:
#             raise ValueError(f"text file has {len(nums)} numbers but need {size}")
#         arr = np.array(nums[:size], dtype=np.float32).reshape([s if s>0 else 1 for s in shape])
#         feed[vi.name] = arr
#         if verbose:
#             print(f"[INFO] Loaded text input mapped to {vi.name} shape={arr.shape}")
#         return feed
#     for i, vi in enumerate(inputs):
#         shape = None
#         try:
#             dims = vi.type.tensor_type.shape.dim
#             shape = [int(d.dim_value) if (d.dim_value is not None and d.dim_value != 0) else -1 for d in dims]
#         except Exception:
#             shape = None
#         if shape:
#             final = []
#             for d in shape:
#                 if d <= 0:
#                     if input_shape and len(input_shape) == len(shape):
#                         final.append(input_shape[len(final)])
#                     else:
#                         final.append(1)
#                 else:
#                     final.append(d)
#         else:
#             if input_shape:
#                 final = input_shape
#             else:
#                 final = [1,3,224,224] if i == 0 else [1,1]
#         arr = np.random.rand(*final).astype(np.float32)
#         feed[vi.name] = arr
#         if verbose:
#             print(f"[INFO] Generated random input for {vi.name} shape={arr.shape}")
    
#     return feed

# # -------------------------
# # Softmax helpers
# # -------------------------
# def extract_clip_params(node: "onnx.NodeProto", init_map: Dict[str, "onnx.TensorProto"]):
#     minv = None
#     maxv = None
#     for i, iname in enumerate(getattr(node, "input", [])):
#         if not iname:
#             continue
#         if iname in init_map:
#             arr = numpy_helper.to_array(init_map[iname])
#             try:
#                 val = float(np.ravel(arr)[0])
#             except Exception:
#                 val = None
#             if i == 1:
#                 minv = val
#             elif i == 2:
#                 maxv = val
#     for attr in getattr(node, "attribute", []):
#         if attr.name == "min":
#             try:
#                 minv = float(attr.f)
#             except Exception:
#                 pass
#         if attr.name == "max":
#             try:
#                 maxv = float(attr.f)
#             except Exception:
#                 pass
#     return minv, maxv

# def extract_gather_table(node: "onnx.NodeProto", init_map: Dict[str, "onnx.TensorProto"]):
#     inputs = getattr(node, "input", [])
#     if len(inputs) >= 1 and inputs[0] in init_map:
#         return numpy_helper.to_array(init_map[inputs[0]])
#     for iname in inputs:
#         if iname in init_map:
#             return numpy_helper.to_array(init_map[iname])
#     return None

# # -------------------------
# # TOML + TXT->HEX helpers (from earlier versions)
# # -------------------------
# NUM_RE = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')

# def read_numbers_from_txt(path):
#     try:
#         text = open(path, 'r', encoding='utf-8').read()
#     except Exception:
#         return []
#     nums = NUM_RE.findall(text)
#     res = []
#     for s in nums:
#         try:
#             v = float(s)
#         except:
#             continue
#         res.append(v)
#     return res

# def is_all_int_like(numbers):
#     for v in numbers:
#         if abs(v - round(v)) > 1e-9:
#             return False
#     return True

# def decide_width_from_numbers(numbers):
#     if not numbers:
#         return "int8"
#     for v in numbers:
#         if v < -128 or v > 127:
#             return "int16"
#     return "int8"

# def pad_shape_4(shape: List[int]) -> List[int]:
#     s = list(shape)
#     while len(s) < 4:
#         s.insert(0, 0)
#     if len(s) > 4:
#         s = s[-4:]
#     return s

# def compact_nonzero(seq: List[int]) -> List[int]:
#     return [x for x in seq if x != 0]

# def pad_and_write_nums_preserving_layout(txt_path: str, orig_shape4: List[int], new_shape4: List[int], verbose: bool=False) -> int:
#     nums = read_numbers_from_txt(txt_path)
#     if nums is None:
#         return 0
#     fmt_int = is_all_int_like(nums) or len(nums) == 0

#     orig_nonzero = [d for d in orig_shape4 if d > 0]
#     if not orig_nonzero:
#         old_total = len(nums)
#         new_nonzero = [d for d in new_shape4 if d > 0]
#         new_total = product(new_nonzero) if new_nonzero else old_total
#         missing = int(max(0, new_total - old_total))
#         if missing > 0:
#             with open(txt_path, 'a', encoding='utf-8') as f:
#                 if fmt_int:
#                     for _ in range(missing):
#                         f.write("0\n")
#                 else:
#                     for _ in range(missing):
#                         f.write("0.000000\n")
#         return missing

#     new_nonzero = [d for d in new_shape4 if d > 0]
#     if len(orig_nonzero) != len(new_nonzero):
#         old_total = len(nums)
#         new_total = product(new_nonzero) if new_nonzero else old_total
#         missing = int(max(0, new_total - old_total))
#         if missing > 0:
#             with open(txt_path, 'a', encoding='utf-8') as f:
#                 if fmt_int:
#                     for _ in range(missing):
#                         f.write("0\n")
#                 else:
#                     for _ in range(missing):
#                         f.write("0.000000\n")
#         return missing

#     old_total = product(orig_nonzero)
#     new_total = product(new_nonzero)
#     pad_count = int(max(0, new_total - old_total))
#     if pad_count == 0:
#         return 0

#     try:
#         arr = np.array(nums, dtype=np.float64)
#         if arr.size != old_total:
#             if arr.size < old_total:
#                 arr = np.concatenate([arr, np.zeros(old_total - arr.size, dtype=arr.dtype)])
#             else:
#                 arr = arr[:old_total]
#         arr = arr.reshape(tuple(orig_nonzero))
#         newarr = np.zeros(tuple(new_nonzero), dtype=arr.dtype)
#         slices = tuple(slice(0, d) for d in orig_nonzero)
#         newarr[slices] = arr
#         fmt = '%d' if fmt_int else '%.6f'
#         try:
#             np.savetxt(txt_path, newarr.flatten(), fmt=fmt)
#         except Exception:
#             with open(txt_path, 'w', encoding='utf-8') as f:
#                 if fmt_int:
#                     for v in newarr.flatten():
#                         f.write(f"{int(round(v))}\n")
#                 else:
#                     for v in newarr.flatten():
#                         f.write(f"{float(v):.6f}\n")
#         if verbose:
#             print(f"[PAD MULTI] {txt_path}: old_shape={orig_nonzero} new_shape={new_nonzero} pad_count={pad_count}")
#         return pad_count
#     except Exception as e:
#         if verbose:
#             print(f"[PAD FAIL] cannot reshape/pad preserving layout for {txt_path}: {e}. Falling back to append zeros.")
#         with open(txt_path, 'a', encoding='utf-8') as f:
#             if fmt_int:
#                 for _ in range(pad_count):
#                     f.write("0\n")
#             else:
#                 for _ in range(pad_count):
#                     f.write("0.000000\n")
#         return pad_count

# def pad_to_multiple_of(x, m):
#     if m <= 0:
#         return x
#     return ((x + m - 1) // m) * m

# # Strict find: only filenames that start with exact prefix + '_' or equal prefix
# def find_txts_for_prefix(dirpath, prefix):
#     fl = []
#     re_pat = re.compile(r'^' + re.escape(prefix) + r'(?:_|$)')
#     for fn in os.listdir(dirpath):
#         full = os.path.join(dirpath, fn)
#         if not os.path.isfile(full):
#             continue
#         low = fn.lower()
#         if not low.endswith('.txt'):
#             continue
#         name_no_ext = os.path.splitext(fn)[0]
#         if re_pat.match(name_no_ext):
#             fl.append(name_no_ext)
#     return sorted(fl)

# # -------------------------
# # file sorting key (user-specified rule)
# # -------------------------
# def get_file_sort_key(name_no_ext: str, base: str):
#     """
#     严格按用户规则：
#     - 以 '_' 分割
#     - 从右向左找
#     - 找到第一个纯数字 token 即为组序号 seq（如果没有数字则 seq=999999）
#     - 按 kind ordering: input < weight < param/bias < output < others
#     - 支持 input1/input2, param1, output2 等子索引
#     """
#     tokens = name_no_ext.split('_')

#     # ---------- 1. 解析 seq（node 序号） ----------
#     seq = 999999
#     for t in reversed(tokens):
#         if t.isdigit():
#             seq = int(t)
#             break

#     # ---------- 2. 文件类型优先级 ----------
#     # input < weight < param/bias < output < others
#     kind_order = 4
#     subidx = 0
#     lower = name_no_ext.lower()

#     # input / inputN
#     m = re.search(r'_input(\d*)$', lower)
#     if m:
#         kind_order = 0
#         subidx = int(m.group(1)) if m.group(1).isdigit() else 0
#         return (seq, kind_order, subidx, name_no_ext)

#     # weight / weightN
#     m = re.search(r'_weight(\d*)$', lower)
#     if m:
#         kind_order = 1
#         subidx = int(m.group(1)) if m.group(1).isdigit() else 0
#         return (seq, kind_order, subidx, name_no_ext)

#     # param / paramN / bias
#     m = re.search(r'_(param|bias)(\d*)$', lower)
#     if m:
#         kind_order = 2
#         subidx = int(m.group(2)) if m.group(2).isdigit() else 0
#         return (seq, kind_order, subidx, name_no_ext)

#     # output / outputN
#     m = re.search(r'_output(\d*)$', lower)
#     if m:
#         kind_order = 3
#         subidx = int(m.group(1)) if m.group(1).isdigit() else 0
#         return (seq, kind_order, subidx, name_no_ext)

#     # fallback
#     return (seq, kind_order, subidx, name_no_ext)

# # -------------------------
# # update_toml_file_postprocess (keeps per-file _width, local widths not written)
# # -------------------------
# def update_toml_file_postprocess(toml_path, output_dir, endianness, data_layout, verbose=False):
#     """
#     Postprocess TOML:
#       - Strictly collect txt files with prefix == base and order them by seq/kind/subindex
#       - For each file compute per-file width and set <file>_width (written into TOML)
#       - Compute activation/weight/bias widths locally for padding decisions but DO NOT write them into TOML
#     """
#     try:
#         data = toml.load(toml_path)
#     except Exception as e:
#         if verbose: print(f"[WARN] cannot parse TOML {toml_path}: {e}")
#         return
#     qnp = None
#     if 'quant_node_profile' in data:
#         qnp = data['quant_node_profile']
#     else:
#         if 'name' in data and 'type' in data:
#             qnp = data
#         else:
#             for k, v in data.items():
#                 if isinstance(v, dict) and ('type' in v or 'name' in v):
#                     qnp = v
#                     break
#     if qnp is None:
#         if verbose: print(f"[WARN] TOML {toml_path} doesn't contain quant_node_profile; skipping.")
#         return

#     base = os.path.splitext(os.path.basename(toml_path))[0]
#     dirpath = os.path.dirname(toml_path)

#     file_list = find_txts_for_prefix(dirpath, base)
#     if verbose: print(f"[TOML] {base} raw matched {len(file_list)} txt files")

#     node_type = qnp.get('type', '')
#     node_type_low = str(node_type).lower() if node_type is not None else ''
#     if node_type_low in ('reducesum', 'reduce_sum', 'reduce-sum'):
#         desired = []
#         in_name = f"{base}_input"
#         out_name = f"{base}_output"
#         if in_name in file_list:
#             desired.append(in_name)
#         if out_name in file_list:
#             desired.append(out_name)
#         if desired:
#             removed = set(file_list) - set(desired)
#             if verbose and removed:
#                 print(f"[TOML REDUCESUM] Filtering file_list for {base}: removed auxiliary files -> {sorted(list(removed))}")
#             file_list = desired

#     try:
#         sorted_files = sorted(file_list, key=lambda fn: get_file_sort_key(fn, base))
#     except Exception as e:
#         if verbose:
#             print(f"[TOML SORT] sorting failed for base={base}: {e}; fallback to lexical")
#         sorted_files = sorted(file_list)

#     qnp['file_list'] = sorted_files
#     if verbose:
#         print(f"[TOML] {base} ordered file_list -> {sorted_files}")

#     # Compute per-file widths (these are authoritative and WILL be written into TOML as <file>_width)
#     for fn in sorted_files:
#         txt_path = os.path.join(dirpath, fn + '.txt')
#         if not os.path.exists(txt_path):
#             qnp[f"{fn}_width"] = "int8"
#             if verbose:
#                 print(f"[TOML WIDTH] {fn}: txt missing, default width int8")
#             continue
#         nums = read_numbers_from_txt(txt_path)
#         decided = decide_width_from_numbers(nums)
#         qnp[f"{fn}_width"] = decided
#         if verbose:
#             print(f"[TOML WIDTH] {fn}: decided {decided} (n_values={len(nums)})")

#     # ---- Compatibility local widths (compute but DO NOT write back into TOML) ----
#     # We'll compute activation/weight/bias widths and keep them in local variables
#     has_activation = any(s.endswith('_input') or s.endswith('_output') for s in sorted_files)
#     weight_files = [fn for fn in sorted_files if fn.endswith('_weight')]
#     bias_files = [fn for fn in sorted_files if fn.endswith('_bias') or fn.endswith('_param_0') or fn.endswith('_param_1')]

#     file_to_path = {fn: os.path.join(dirpath, fn + '.txt') for fn in sorted_files}

#     # activation width (local only)
#     a_width = None
#     if has_activation:
#         candidate = None
#         for pref in ('_input', '_output'):
#             for fn in sorted_files:
#                 if fn.endswith(pref):
#                     candidate = fn
#                     break
#             if candidate:
#                 break
#         if candidate:
#             nums = read_numbers_from_txt(file_to_path[candidate])
#             a_width = decide_width_from_numbers(nums)
#         else:
#             a_width = "int8"
#         if verbose: print(f"[LOCAL WIDTH] activation_width -> {a_width} (from {candidate})")

#     # weight width (local only)
#     w_width = None
#     if weight_files:
#         candidate = weight_files[0]
#         nums = read_numbers_from_txt(file_to_path[candidate])
#         w_width = decide_width_from_numbers(nums)
#         if verbose: print(f"[LOCAL WIDTH] weight_width -> {w_width} (from {candidate})")
#     else:
#         w_width = None

#     # bias width (local only)
#     b_width = None
#     if bias_files or node_type_low == 'add':
#         candidate = None
#         for fn in sorted_files:
#             if fn.endswith('_bias'):
#                 candidate = fn
#                 break
#         if candidate is None:
#             for suff in ('_param_1', '_param_0'):
#                 for fn in sorted_files:
#                     if fn.endswith(suff):
#                         candidate = fn
#                         break
#                 if candidate:
#                     break
#         if candidate:
#             nums = read_numbers_from_txt(file_to_path[candidate])
#             b_width = decide_width_from_numbers(nums)
#         else:
#             b_width = "int8"
#         if verbose: print(f"[LOCAL WIDTH] bias_width -> {b_width} (from {candidate})")
#     else:
#         b_width = None

#     # decide node_category for padding decisions (local only)
#     special_ops_w16 = {'relu', 'softmax', 'mul', 'concat', 'reduce_sum'}
#     is_single_add = (node_type_low == 'add' and isinstance(b_width, str) and b_width.lower() == 'int8')
#     if is_single_add:
#         node_category = 'single_add'
#     else:
#         node_category = node_type_low

#     # perform HW shape adjustments & pad txts if needed (note: adjust_shape_and_pad_txt_for_shape_key may be provided elsewhere)
#     changed_shapes = {}
#     for key in ('input_shape', 'output_shape', 'weight_shape', 'bias_shape'):
#         if key in qnp:
#             sh = qnp.get(key)
#             if isinstance(sh, (list, tuple)) and len(sh) >= 1:
#                 try:
#                     h_mult = 8
#                     w_mult = 8
#                     if node_category in special_ops_w16 or node_category == 'single_add':
#                         w_mult = 16
#                     # the user-provided function adjust_shape_and_pad_txt_for_shape_key is expected in the script
#                     if 'adjust_shape_and_pad_txt_for_shape_key' in globals():
#                         new_sh, pad_count = adjust_shape_and_pad_txt_for_shape_key(dirpath, base, key, qnp, sh, verbose=verbose, h_mult=h_mult, w_mult=w_mult)
#                         if pad_count > 0:
#                             qnp[key] = new_sh
#                             changed_shapes[key] = pad_count
#                 except Exception as e:
#                     if verbose:
#                         print(f"[HW PAD ERROR] key={key} toml={toml_path} error={e}")
#     if verbose and changed_shapes:
#         print(f"[HW PAD] {toml_path} changed shapes (H/W padded): {changed_shapes}")

#     # add data_layout and memory_endianness to tail and write TOML
#     # NOTE: do not write activation_width/weight_width/bias_width into TOML (they remain local only)
#     wrapper = {'quant_node_profile': qnp}
#     toml_out = toml.dumps(wrapper)
#     toml_out = re.sub(r'\[\s+', '[', toml_out)
#     toml_out = re.sub(r',\s*\]', ']', toml_out)
#     toml_out = re.sub(r'\{\s+', '{', toml_out)
#     toml_out = re.sub(r'\s+\}', '}', toml_out)
#     tail_lines = []
#     tail_lines.append(f'memory_endianness = "{endianness}"')
#     tail_lines.append(f'data_layout = "{data_layout}"')
#     content = toml_out.rstrip() + "\n" + "\n".join(tail_lines)
#     with open(toml_path, 'w', encoding='utf-8') as f:
#         f.write(content)
#     if verbose: print(f"[WRITE TOML] updated {toml_path}")

# # -------------------------
# # TXT->HEX helpers
# # -------------------------
# def int_from_str_round(s):
#     v = float(s)
#     return int(round(v))

# def to_bytes_big_endian(num, nbytes):
#     mask = (1 << (nbytes*8)) - 1
#     val = num & mask
#     res = []
#     for i in reversed(range(nbytes)):
#         b = (val >> (8*i)) & 0xFF
#         res.append(f"{b:02X}")
#     return res

# def _build_widths_map_from_tomls(source_dir: str, verbose: bool=False) -> Dict[str, str]:
#     widths: Dict[str, str] = {}
#     for fn in os.listdir(source_dir):
#         if not fn.lower().endswith('.toml'):
#             continue
#         toml_path = os.path.join(source_dir, fn)
#         try:
#             data = toml.load(toml_path)
#         except Exception as e:
#             if verbose:
#                 print(f"[WIDTHS] failed load toml {toml_path}: {e}")
#             continue
#         qnp = None
#         if 'quant_node_profile' in data:
#             qnp = data['quant_node_profile']
#         else:
#             if 'name' in data and 'type' in data:
#                 qnp = data
#             else:
#                 for k, v in data.items():
#                     if isinstance(v, dict) and ('type' in v or 'name' in v):
#                         qnp = v
#                         break
#         if not qnp:
#             continue
#         fl = qnp.get('file_list', []) or []
#         act_w = qnp.get('activation_width')
#         wt_w  = qnp.get('weight_width')
#         bias_w= qnp.get('bias_width')
#         node_type = qnp.get('type', '')
#         node_type_low = str(node_type).lower() if node_type is not None else ''
#         node_name_low = str(qnp.get('name', '')).lower() if qnp.get('name') is not None else ''
#         for fname in fl:
#             per_key = f"{fname}_width"
#             if per_key in qnp:
#                 widths[fname] = qnp[per_key]
#                 continue
#             if fname.endswith('_bias'):
#                 if isinstance(bias_w, str):
#                     widths[fname] = bias_w
#                 elif isinstance(bias_w, (int, float)):
#                     widths[fname] = 'int16' if int(bias_w) != 8 else 'int8'
#             elif fname.endswith('_weight'):
#                 if isinstance(wt_w, str):
#                     widths[fname] = wt_w
#                 elif isinstance(wt_w, (int, float)):
#                     widths[fname] = 'int16' if int(wt_w) != 8 else 'int8'
#             elif fname.endswith('_input') or fname.endswith('_output'):
#                 if isinstance(act_w, str):
#                     widths[fname] = act_w
#                 elif isinstance(act_w, (int, float)):
#                     widths[fname] = 'int16' if int(act_w) != 8 else 'int8'
#             else:
#                 if '_param_' in fname:
#                     if isinstance(bias_w, str):
#                         widths[fname] = bias_w
#                     elif isinstance(wt_w, str) and fname.endswith('_param_1') is False:
#                         widths[fname] = wt_w
#         if node_type_low == 'reducesum' or node_type_low == 'reduce_sum' or node_type_low == 'reduce-sum':
#             for fname in fl:
#                 if fname.endswith('_output'):
#                     widths[fname] = 'int16'
#                     if verbose:
#                         print(f"[WIDTH_OVERRIDE] ReduceSum '{qnp.get('name','')}' forcing {fname} -> int16")
#         if node_type_low == 'mul' and node_name_low.endswith('_softmax'):
#             for fname in fl:
#                 if fname.endswith('_output'):
#                     widths[fname] = 'int16'
#                     if verbose:
#                         print(f"[WIDTH_OVERRIDE] Mul(_softmax) '{qnp.get('name','')}' forcing {fname} -> int16")
#     if verbose:
#         print(f"[WIDTHS] built widths map for {len(widths)} files")
#     return widths

# def process_txt_to_hex(txt_path: str, hex_path: str, force_width: Optional[str]=None, verbose: bool=False):
#     if verbose: print(f"[HEX] {txt_path} -> {hex_path} (force_width={force_width})")
#     try:
#         with open(txt_path, 'r', encoding='utf-8') as f:
#             raw_lines = f.readlines()
#     except Exception as e:
#         print(f"[ERROR] cannot read {txt_path}: {e}")
#         return

#     current_bytes = []
#     bytes_used = 0
#     hex_lines = []

#     for lineno, line in enumerate(raw_lines, start=1):
#         s = line.strip()
#         if not s:
#             continue
#         try:
#             num = int_from_str_round(s)
#         except Exception:
#             if verbose:
#                 print(f"[HEX SKIP] non-number line {lineno}: '{s}'")
#             continue

#         if force_width == 'int16':
#             byte_len = 2
#         elif force_width == 'int8':
#             byte_len = 1
#         else:
#             if -128 <= num <= 127:
#                 byte_len = 1
#             else:
#                 byte_len = 2

#         if force_width == 'int8' and not (-128 <= num <= 127):
#             if verbose:
#                 print(f"[HEX WARN] value {num} out of int8 range for file {os.path.basename(txt_path)}; will mask to low8 (line {lineno})")

#         byte_hex_list = to_bytes_big_endian(num, byte_len)

#         if bytes_used + byte_len > 16:
#             pad_n = 16 - bytes_used
#             if pad_n > 0:
#                 current_bytes.extend(['00'] * pad_n)
#             hex_lines.append(''.join(current_bytes))
#             if verbose:
#                 print(f"[HEX FLUSH] flush line bytes_used={bytes_used} pad={pad_n} ({txt_path})")
#             current_bytes = []
#             bytes_used = 0

#         current_bytes.extend(byte_hex_list)
#         bytes_used += byte_len

#         if bytes_used == 16:
#             hex_lines.append(''.join(current_bytes))
#             current_bytes = []
#             bytes_used = 0

#     if bytes_used > 0:
#         pad_n = 16 - bytes_used
#         current_bytes.extend(['00'] * pad_n)
#         hex_lines.append(''.join(current_bytes))
#         if verbose:
#             print(f"[HEX FINAL] final pad {pad_n} bytes for {txt_path}")

#     try:
#         with open(hex_path, 'w', encoding='utf-8') as out:
#             out.write('\n'.join(hex_lines))
#     except Exception as e:
#         print(f"[ERROR] failed to write {hex_path}: {e}")
#         return
#     if verbose:
#         print(f"[HEX DONE] wrote {hex_path}, {len(hex_lines)} lines")

# def convert_all_txts_to_hex(source_dir: str, target_hex_dir: str, verbose: bool=False):
#     os.makedirs(target_hex_dir, exist_ok=True)
#     widths_map = _build_widths_map_from_tomls(source_dir, verbose=verbose)

#     def get_toml_node_info_for_base(base_name: str):
#         toml_path = os.path.join(source_dir, base_name + '.toml')
#         if not os.path.exists(toml_path):
#             return None, None
#         try:
#             data = toml.load(toml_path)
#         except Exception:
#             return None, None
#         qnp = None
#         if 'quant_node_profile' in data:
#             qnp = data['quant_node_profile']
#         else:
#             if 'name' in data and 'type' in data:
#                 qnp = data
#             else:
#                 for k, v in data.items():
#                     if isinstance(v, dict) and ('type' in v or 'name' in v):
#                         qnp = v
#                         break
#         if not qnp:
#             return None, None
#         ntype = qnp.get('type')
#         nname = qnp.get('name')
#         return (str(ntype).lower() if ntype is not None else None, str(nname).lower() if nname is not None else None)

#     for filename in sorted(os.listdir(source_dir)):
#         if not filename.lower().endswith('.txt'):
#             continue
#         lower = filename.lower()
#         if 'size' in lower or 'scales' in lower:
#             if verbose:
#                 print(f"[HEX SKIP] skip {filename}")
#             continue
#         txt_path = os.path.join(source_dir, filename)
#         hex_name = filename[:-4] + '.hex'
#         hex_path = os.path.join(target_hex_dir, hex_name)
#         base = os.path.splitext(filename)[0]

#         force_w = widths_map.get(base)

#         if base.lower().endswith('_output'):
#             node_type_from_toml, node_name_from_toml = get_toml_node_info_for_base(base)
#             if node_type_from_toml in ('reducesum', 'reduce_sum', 'reduce-sum'):
#                 force_w = 'int16'
#                 if verbose:
#                     print(f"[HEX FORCE] ReduceSum detected for {base}, forcing output -> int16")
#             elif node_type_from_toml == 'mul' and node_name_from_toml is not None and node_name_from_toml.endswith('_softmax'):
#                 force_w = 'int16'
#                 if verbose:
#                     print(f"[HEX FORCE] Mul(_softmax) detected for {base}, forcing output -> int16")

#         if widths_map.get(base) == 'int16':
#             base_low = base.lower()
#             looks_like_clip = ('clip' in base_low)
#             if looks_like_clip:
#                 nums = read_numbers_from_txt(txt_path)
#                 decided = decide_width_from_numbers(nums)
#                 if verbose:
#                     print(f"[HEX CLIP-RECHECK] widths_map said int16 for {base} but file looks like clip; data-based decision -> {decided}")
#                 force_w = decided
#             else:
#                 force_w = 'int16'
#                 if verbose:
#                     print(f"[HEX FINAL] widths_map forced int16 for {base}")

#         process_txt_to_hex(txt_path, hex_path, force_width=force_w, verbose=verbose)

#     if verbose:
#         print(f"[HEX ALL DONE] output dir: {target_hex_dir}")

# # -------------------------
# # comparison helpers
# # -------------------------
# def parse_hex_file_to_ints(hex_path: str, width: str, verbose: bool=False) -> List[int]:
#     """
#     Parse hex file (the format produced by this script: lines of concatenated hex bytes)
#     width: 'int8' or 'int16'
#     returns list of signed integers
#     """
#     if width not in ('int8', 'int16'):
#         raise ValueError("width must be 'int8' or 'int16'")
#     try:
#         with open(hex_path, 'r', encoding='utf-8') as f:
#             lines = [ln.strip() for ln in f.readlines() if ln.strip()]
#     except Exception as e:
#         if verbose:
#             print(f"[PARSE HEX] cannot read {hex_path}: {e}")
#         return []
#     bytes_seq = []
#     for ln in lines:
#         # each line is like 'AABBCCDDEE...'
#         s = re.sub(r'\s+', '', ln)
#         if len(s) % 2 != 0:
#             s = s[:-1]  # truncate odd nibble
#         for i in range(0, len(s), 2):
#             try:
#                 b = int(s[i:i+2], 16)
#             except Exception:
#                 b = 0
#             bytes_seq.append(b)
#     vals = []
#     if width == 'int8':
#         for b in bytes_seq:
#             if b >= 128:
#                 vals.append(b - 256)
#             else:
#                 vals.append(b)
#     else:  # int16 big-endian
#         if len(bytes_seq) % 2 != 0:
#             # drop last pad byte
#             bytes_seq = bytes_seq[:-1]
#         for i in range(0, len(bytes_seq), 2):
#             b1 = bytes_seq[i]
#             b2 = bytes_seq[i+1]
#             v = (b1 << 8) | b2
#             if v >= 32768:
#                 v -= 65536
#             vals.append(v)
#     if verbose:
#         print(f"[PARSE HEX] parsed {len(vals)} values from {hex_path} as {width}")
#     return vals

# def compare_number_lists(src: List[float], tgt: List[float], eps: float=1e-12):
#     """
#     Compare two numeric lists element-wise; return per-index rows and summary
#     rows: list of tuples (index, src_val, tgt_val, abs_diff, rel_pct)
#     summary: dict
#     """
#     n_src = len(src)
#     n_tgt = len(tgt)
#     n_comp = min(n_src, n_tgt)
#     rows = []
#     exact_equal = 0
#     abs_diffs = []
#     rels = []
#     for i in range(n_comp):
#         s = float(src[i])
#         t = float(tgt[i])
#         ad = abs(s - t)
#         abs_diffs.append(ad)
#         rel = (ad / (abs(t) + eps)) * 100.0
#         rels.append(rel)
#         if abs(s - t) == 0:
#             exact_equal += 1
#         rows.append((i, s, t, ad, rel))
#     mean_abs = float(np.mean(abs_diffs)) if abs_diffs else 0.0
#     mean_rel = float(np.mean(rels)) if rels else 0.0
#     pct_equal = (exact_equal / n_comp * 100.0) if n_comp > 0 else 0.0
#     summary = {'n_src': n_src, 'n_tgt': n_tgt, 'n_compared': n_comp, 'mean_abs_diff': mean_abs, 'mean_rel_pct': mean_rel, 'pct_exact_equal': pct_equal}
#     return rows, summary

# def write_compare_csv(out_csv_path: str, rows: List[Tuple], summary: Dict, verbose: bool=False):
#     with open(out_csv_path, 'w', newline='', encoding='utf-8') as csvf:
#         writer = csv.writer(csvf)
#         writer.writerow(['index','src_value','tgt_value','abs_diff','rel_diff_pct'])
#         for r in rows:
#             writer.writerow([r[0], r[1], r[2], r[3], r[4]])
#         writer.writerow([])
#         writer.writerow(['summary','value'])
#         for k,v in summary.items():
#             writer.writerow([k, v])
#     if verbose:
#         print(f"[COMPARE CSV] wrote {out_csv_path}")

# def do_compare(compare_input_file: str, compare_dir: Optional[str], out_dir: str, verbose: bool=False):
#     """
#     compare_input_file: local path to .txt or .hex
#     compare_dir: directory to find counterpart (default out_dir)
#     behavior:
#       - if compare_input_file endswith .txt: find counterpart at compare_dir/txt/<basename>.txt
#       - if compare_input_file endswith .hex: find counterpart txt at compare_dir/txt/<basename>.txt, use it to decide int8/int16 for parsing given hex; compare reconstructed ints to counterpart txt numbers
#     Output csv to out_dir/compare_<basename>.csv
#     """
#     if compare_dir is None:
#         compare_dir = out_dir
#     base = os.path.splitext(os.path.basename(compare_input_file))[0]
#     local_is_hex = compare_input_file.lower().endswith('.hex')
#     local_is_txt = compare_input_file.lower().endswith('.txt')
#     if not (local_is_hex or local_is_txt):
#         raise ValueError("compare_input_file must be .txt or .hex")

#     # find counterpart txt in compare_dir/txt/
#     counterpart_txt = os.path.join(compare_dir, 'txt', base + '.txt')
#     if not os.path.exists(counterpart_txt):
#         raise FileNotFoundError(f"Counterpart not found at {counterpart_txt}")

#     # read counterpart numbers
#     tgt_nums = read_numbers_from_txt(counterpart_txt)

#     if local_is_txt:
#         src_nums = read_numbers_from_txt(compare_input_file)
#     else:
#         # local is hex -> decide width by examining counterpart txt numeric range
#         decided = decide_width_from_numbers(tgt_nums)
#         if verbose:
#             print(f"[COMPARE] counterpart {counterpart_txt} decided width {decided} -> parsing provided hex accordingly")
#         src_nums = parse_hex_file_to_ints(compare_input_file, decided, verbose=verbose)

#     # convert to floats for comparison
#     srcf = [float(x) for x in src_nums]
#     tgtf = [float(x) for x in tgt_nums]

#     rows, summary = compare_number_lists(srcf, tgtf)
#     out_csv = os.path.join(out_dir, f"compare_{base}.csv")
#     write_compare_csv(out_csv, rows, summary, verbose=verbose)
#     return out_csv, summary

# # -------------------------
# # Main run (merge)
# # -------------------------
# def run(args):
#     # If user requested compare-only (provided compare_input_file but not input),
#     # skip ONNX/model loading and export logic; only run comparison.
#     if args.compare_input_file and not args.input:
#         # require out_dir to exist (user must provide directory where txt/hex live)
#         if not args.out_dir:
#             print("ERROR: --out_dir must be provided when using --compare_input_file without --input")
#             sys.exit(1)
#         if not os.path.exists(args.out_dir):
#             print(f"ERROR: out_dir does not exist: {args.out_dir}")
#             sys.exit(1)
#         try:
#             out_csv, summ = do_compare(args.compare_input_file, args.out_dir, args.out_dir, verbose=args.verbose)
#             print(f"[COMPARE DONE] CSV: {out_csv} summary: {summ}")
#             return
#         except Exception as e:
#             print(f"[COMPARE ERROR] {e}")
#             sys.exit(1)

#     # Otherwise proceed with full export flow (input must be provided)
#     if not args.input:
#         print("ERROR: --input is required for export mode (unless using --compare_input_file only).")
#         sys.exit(1)

#     print(f"[INFO] Loading ONNX model: {args.input}")
#     if onnx is None:
#         print("ERROR: onnx package not available; install onnx (pip install onnx) to run export mode.")
#         sys.exit(1)
#     model = onnx.load(args.input)

#     groups = build_parent_groups(model)
#     if args.list_types:
#         parent_op_counter = Counter()
#         sample_by_type = defaultdict(list)
#         for parent_name, info in groups.items():
#             parent_node = info['parent_node']
#             if parent_node is None and re.match(r"(?i).+_softmax_\d+$", parent_name):
#                 parent_op_effective = "Softmax"
#             else:
#                 parent_op_effective = parent_node.op_type if parent_node is not None else "(none)"
#             if str(parent_op_effective).lower() == 'cast':
#                 continue
#             parent_op_counter[parent_op_effective] += 1
#             sample_by_type[parent_op_effective].append(parent_name)
#         print("Node types present in model (parent-group op_type : count):")
#         for op, cnt in parent_op_counter.most_common():
#             print(f"  {op} : {cnt}")
#         print("\nSample parent-group names per type:")
#         for op, names in sample_by_type.items():
#             print(f"  {op} -> {names[:3]}")
#         return

#     if not args.types:
#         print("ERROR: must specify --types after --list_types")
#         sys.exit(1)
#     types_req = [t.strip().lower() for t in args.types.split(',') if t.strip()]
#     select_all = ('all' in types_req)

#     producer_map = build_name_producer_map(model)
#     consumer_map = build_consumers_map(model)
#     init_map = build_initializer_map(model)

#     selected_groups = OrderedDict()
#     for parent_name, info in groups.items():
#         parent_node = info['parent_node']
#         if parent_node is None and re.match(r"(?i).+_softmax_\d+$", parent_name):
#             parent_op_effective = "Softmax"
#         else:
#             parent_op_effective = parent_node.op_type if parent_node is not None else "(none)"
#         parent_op_low = str(parent_op_effective).lower()
#         if select_all:
#             selected_groups[parent_name] = info
#             continue
#         for tr in types_req:
#             if parent_op_low == tr or tr in parent_op_low or parent_op_low in tr:
#                 selected_groups[parent_name] = info
#                 break

#     if not selected_groups:
#         print("[WARN] No parent groups matched requested types. Exiting.")
#         sys.exit(0)

#     print(f"[INFO] Selected {len(selected_groups)} parent groups for export.")

#     all_requested_tensor_names = []
#     initializers_to_write = {}
#     export_plan = OrderedDict()

#     for parent_name, info in selected_groups.items():
#         members = info['members']
#         is_softmax = bool(re.match(r"(?i).+_softmax_\d+$", parent_name))
#         if not is_softmax:
#             entries = []
#             seq = 1
#             for pid, node in members:
#                 if pid == parent_name:
#                     w, b, oth = classify_initializers_for_node(node, init_map)
#                     non_init_inputs = [iname for iname in getattr(node, "input", []) if iname and iname not in init_map]
#                     outputs = [o for o in getattr(node, "output", []) if o]
#                     ent = {'primary_id': pid, 'node': node, 'seq': seq, 'is_head': True, 'weights': w, 'biases': b, 'other_inits': oth, 'non_init_inputs': non_init_inputs, 'outputs': outputs}
#                     entries.append(ent)
#                     seq += 1
#             for pid, node in members:
#                 if pid == parent_name:
#                     continue
#                 w,b,oth = classify_initializers_for_node(node, init_map)
#                 outputs = [o for o in getattr(node, "output", []) if o]
#                 ent = {'primary_id': pid, 'node': node, 'seq': seq, 'is_head': False, 'weights': w, 'biases': b, 'other_inits': oth, 'non_init_inputs': [], 'outputs': outputs}
#                 entries.append(ent)
#                 seq += 1
#             export_plan[parent_name] = {'type': 'generic', 'entries': entries}
#             for e in entries:
#                 if e['is_head']:
#                     for in_name in e['non_init_inputs']:
#                         if in_name and in_name not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(in_name)
#                 for o in e['outputs']:
#                     if o and o not in all_requested_tensor_names:
#                         all_requested_tensor_names.append(o)
#             for e in entries:
#                 for w in e['weights']:
#                     if w in init_map and w not in initializers_to_write:
#                         initializers_to_write[w] = numpy_helper.to_array(init_map[w])
#                 for b in e['biases']:
#                     if b in init_map and b not in initializers_to_write:
#                         initializers_to_write[b] = numpy_helper.to_array(init_map[b])
#         else:
#             op_map = defaultdict(list)
#             pid_map = defaultdict(list)
#             for pid,node in members:
#                 op_map[node.op_type.lower()].append(node)
#                 pid_map[node.op_type.lower()].append((pid,node))
#             entries = []
#             seq = 1
#             if 'reducemax' in pid_map:
#                 for pid,node in pid_map['reducemax']:
#                     outs = [o for o in getattr(node, "output", []) if o]
#                     ins = [i for i in getattr(node, "input", []) if i]
#                     entries.append({'opname':'ReduceMax','primary_id':pid,'node':node,'seq':seq,'inputs':ins,'outputs':outs,'params':[]})
#                     seq+=1
#                     for i in ins:
#                         if i and i not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(i)
#                     for o in outs:
#                         if o and o not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(o)
#             if 'sub' in pid_map:
#                 for pid,node in pid_map['sub']:
#                     ins = [i for i in getattr(node, "input", []) if i]
#                     outs = [o for o in getattr(node, "output", []) if o]
#                     entries.append({'opname':'Sub','primary_id':pid,'node':node,'seq':seq,'inputs':ins,'outputs':outs,'params':[]})
#                     seq+=1
#                     for i in ins:
#                         if i and i not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(i)
#                     for o in outs:
#                         if o and o not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(o)
#             if 'clip' in pid_map:
#                 for pid,node in pid_map['clip']:
#                     outs = [o for o in getattr(node, "output", []) if o]
#                     minv,maxv = extract_clip_params(node, init_map)
#                     params = []
#                     if minv is not None or maxv is not None:
#                         params.append(('clip_minmax',(minv,maxv)))
#                     entries.append({'opname':'Clip','primary_id':pid,'node':node,'seq':seq,'inputs':[],'outputs':outs,'params':params})
#                     seq+=1
#                     for o in outs:
#                         if o and o not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(o)
#             if 'add' in pid_map:
#                 for pid,node in pid_map['add']:
#                     outs = [o for o in getattr(node,"output",[]) if o]
#                     ws,bs,oth = classify_initializers_for_node(node, init_map)
#                     params = []
#                     for nm in ws+bs:
#                         if nm in init_map:
#                             params.append(('init',nm))
#                     entries.append({'opname':'Add','primary_id':pid,'node':node,'seq':seq,'inputs':[],'outputs':outs,'params':params})
#                     seq+=1
#                     for o in outs:
#                         if o and o not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(o)
#                     for tag,nm in params:
#                         if nm in init_map and nm not in initializers_to_write:
#                             initializers_to_write[nm] = numpy_helper.to_array(init_map[nm])
#             if 'gather' in pid_map:
#                 for pid,node in pid_map['gather']:
#                     outs = [o for o in getattr(node,"output",[]) if o]
#                     table = extract_gather_table(node, init_map)
#                     params=[]
#                     if table is not None:
#                         tab_name = None
#                         for iname in getattr(node,'input',[]):
#                             if iname in init_map:
#                                 tab_name = iname
#                                 break
#                         if tab_name:
#                             params.append(('init',tab_name))
#                             if tab_name not in initializers_to_write:
#                                 initializers_to_write[tab_name] = numpy_helper.to_array(init_map[tab_name])
#                         else:
#                             params.append(('table_array', table))
#                     entries.append({'opname':'Gather','primary_id':pid,'node':node,'seq':seq,'inputs':[],'outputs':outs,'params':params})
#                     seq+=1
#                     for o in outs:
#                         if o and o not in all_requested_tensor_names:
#                             all_requested_tensor_names.append(o)
#             export_plan[parent_name] = {'type':'softmax','entries':entries}

#     runtime_results = {}
#     tmpdir = None
#     sess = None
#     if len(all_requested_tensor_names) > 0:
#         if not HAS_ONNXRUNTIME:
#             print("ERROR: onnxruntime is required for extracting intermediate tensors. Install onnxruntime.")
#             sys.exit(1)
#         aug = add_tensor_outputs_to_model(model, all_requested_tensor_names)
#         tmpdir = tempfile.mkdtemp(prefix="resgen_v8_")
#         tmp_model_path = os.path.join(tmpdir, "aug.onnx")
#         onnx.save(aug, tmp_model_path)
#         so = ort.SessionOptions()
#         so.log_severity_level = 3
#         sess = ort.InferenceSession(tmp_model_path, sess_options=so)
#         feed = build_input_feed(model, args.fix_input, args.input_shape_list, verbose=args.verbose)
#         try:
#             results = sess.run(all_requested_tensor_names, feed)
#         except Exception as e:
#             shutil.rmtree(tmpdir, ignore_errors=True)
#             print("[ERROR] Inference failed:", e)
#             sys.exit(1)
#         for name, arr in zip(all_requested_tensor_names, results):
#             runtime_results[name] = np.array(arr)

#     out_dir = args.out_dir or "./onnx_export_out"
#     txt_dir = os.path.join(out_dir, 'txt')
#     hex_dir = os.path.join(out_dir, 'hex')
#     ensure_dir(txt_dir)
#     ensure_dir(hex_dir)

#     written_files = []
#     written_set = set()

#     # Write TXT files (one-per-line floats/ints)
#     for parent_name, plan in export_plan.items():
#         parent_safe = safe_name(parent_name)
#         if plan['type'] == 'generic':
#             for entry in plan['entries']:
#                 seq = entry['seq']
#                 if entry['is_head']:
#                     for ii, in_name in enumerate(entry['non_init_inputs']):
#                         if in_name in runtime_results:
#                             fname = f"{parent_safe}_{seq}_input{ii+1}.txt"
#                             fpath = os.path.join(txt_dir, fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[in_name], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (head input{ii+1})")
#                     for i,w in enumerate(entry['weights']):
#                         if w in initializers_to_write:
#                             fname = f"{parent_safe}_{seq}_weight{'' if i==0 else i+1}.txt"
#                             fpath = os.path.join(txt_dir, fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(initializers_to_write[w], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (head weight)")
#                     for i,b in enumerate(entry['biases']):
#                         if b in initializers_to_write:
#                             fname = f"{parent_safe}_{seq}_bias{'' if i==0 else i+1}.txt"
#                             fpath = os.path.join(txt_dir, fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(initializers_to_write[b], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (head bias)")
#                     for oi,outn in enumerate(entry['outputs']):
#                         if outn in runtime_results:
#                             out_suffix = "output" if len(entry['outputs'])==1 else f"output{oi+1}"
#                             fname = f"{parent_safe}_{seq}_{out_suffix}.txt"
#                             fpath = os.path.join(txt_dir, fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (head output)")
#                 else:
#                     tail = entry['primary_id'][len(parent_name):].lstrip('_') if entry['primary_id'].startswith(parent_name) else entry['primary_id']
#                     tail_safe = safe_name(tail) if tail else "member"
#                     for i,w in enumerate(entry['weights']):
#                         if w in initializers_to_write:
#                             fname = f"{parent_safe}_{tail_safe}_{entry['seq']}_weight.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(initializers_to_write[w], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (member weight)")
#                     for i,b in enumerate(entry['biases']):
#                         if b in initializers_to_write:
#                             fname = f"{parent_safe}_{tail_safe}_{entry['seq']}_bias.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(initializers_to_write[b], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (member bias)")
#                     for oi,outn in enumerate(entry['outputs']):
#                         if outn in runtime_results:
#                             out_suffix = "output" if len(entry['outputs'])==1 else f"output{oi+1}"
#                             fname = f"{parent_safe}_{tail_safe}_{entry['seq']}_{out_suffix}.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (member output)")
#         else:
#             for ent in plan['entries']:
#                 opname = ent['opname']
#                 seq = ent['seq']
#                 pid = ent['primary_id']
#                 op_safe = opname
#                 if opname == 'ReduceMax':
#                     for ii,in_name in enumerate(ent['inputs']):
#                         if in_name in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_input{ii+1}.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[in_name], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (ReduceMax input{ii+1})")
#                     for oi,outn in enumerate(ent['outputs']):
#                         if outn in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_output{'' if len(ent['outputs'])==1 else oi+1}.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (ReduceMax output)")
#                 elif opname == 'Sub':
#                     for ii,in_name in enumerate(ent['inputs']):
#                         if in_name in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_input{ii+1}.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[in_name], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Sub input{ii+1})")
#                     for oi,outn in enumerate(ent['outputs']):
#                         if outn in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Sub output)")
#                 elif opname == 'Clip':
#                     for pidx,p in enumerate(ent['params']):
#                         tag, val = p
#                         if tag == 'clip_minmax':
#                             fname = f"{parent_safe}_{op_safe}_{seq}_param.txt"
#                             fpath = os.path.join(txt_dir, fname)
#                             if fpath not in written_set:
#                                 minv, maxv = val
#                                 with open(fpath,"w", encoding='utf-8') as ff:
#                                     ff.write("" if minv is None else repr(float(minv))); ff.write("\n")
#                                     ff.write("" if maxv is None else repr(float(maxv))); ff.write("\n")
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Clip param)")
#                     for oi,outn in enumerate(ent['outputs']):
#                         if outn in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Clip output)")
#                 elif opname == 'Add':
#                     pidx = 1
#                     for p in ent['params']:
#                         if p[0] == 'init':
#                             nm = p[1]
#                             if nm in init_map:
#                                 arr = numpy_helper.to_array(init_map[nm])
#                                 fname = f"{parent_safe}_{op_safe}_{seq}_param{'' if pidx==1 else pidx}.txt"
#                                 fpath = os.path.join(txt_dir,fname)
#                                 if fpath not in written_set:
#                                     write_array_to_txt(arr, fpath, numeric_format=args.numeric_format)
#                                     written_files.append(fpath); written_set.add(fpath)
#                                     if args.verbose: print(f"[WROTE] {fpath} (Add param)")
#                                 pidx += 1
#                     for oi,outn in enumerate(ent['outputs']):
#                         if outn in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Add output)")
#                 elif opname == 'Gather':
#                     pidx = 1
#                     for p in ent['params']:
#                         if p[0] == 'init':
#                             nm = p[1]
#                             if nm in init_map:
#                                 arr = numpy_helper.to_array(init_map[nm])
#                                 fname = f"{parent_safe}_{op_safe}_{seq}_param{'' if pidx==1 else pidx}.txt"
#                                 fpath = os.path.join(txt_dir,fname)
#                                 if fpath not in written_set:
#                                     write_array_to_txt(arr, fpath, numeric_format=args.numeric_format)
#                                     written_files.append(fpath); written_set.add(fpath)
#                                     if args.verbose: print(f"[WROTE] {fpath} (Gather param)")
#                                 pidx += 1
#                         elif p[0] == 'table_array':
#                             arr = p[1]
#                             fname = f"{parent_safe}_{op_safe}_{seq}_param{'' if pidx==1 else pidx}.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(arr, fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Gather param-array)")
#                                 pidx += 1
#                     for oi,outn in enumerate(ent['outputs']):
#                         if outn in runtime_results:
#                             fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
#                             fpath = os.path.join(txt_dir,fname)
#                             if fpath not in written_set:
#                                 write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
#                                 written_files.append(fpath); written_set.add(fpath)
#                                 if args.verbose: print(f"[WROTE] {fpath} (Gather output)")

#     if tmpdir:
#         shutil.rmtree(tmpdir, ignore_errors=True)

#     # Write initial TOMLs (sanitize filenames)
#     for parent_name, info in selected_groups.items():
#         parent_node = info['parent_node']
#         if parent_node is None and re.match(r"(?i).+_softmax_\d+$", parent_name):
#             parent_op_effective = "Softmax"
#         else:
#             parent_op_effective = parent_node.op_type if parent_node is not None else "Unknown"
#         toml_qnp = {'name': parent_name, 'type': parent_op_effective}
#         wrapper = {'quant_node_profile': toml_qnp}
#         toml_out = toml.dumps(wrapper)
#         toml_out = re.sub(r'\[\s+', '[', toml_out)
#         toml_out = re.sub(r',\s*\]', ']', toml_out)
#         toml_out = re.sub(r'\{\s+', '{', toml_out)
#         toml_out = re.sub(r'\s+\}', '}', toml_out)
#         toml_path = os.path.join(txt_dir, f"{sanitize(parent_name)}.toml")
#         with open(toml_path, 'w', encoding='utf-8') as f:
#             f.write(toml_out)
#         if args.verbose:
#             print(f"[WROTE] initial TOML -> {toml_path}")

#     # Postprocess TOMLs
#     temp_out = txt_dir + "_posttmp"
#     if os.path.exists(temp_out):
#         shutil.rmtree(temp_out)
#     os.makedirs(temp_out, exist_ok=True)
#     if args.verbose: print(f"[POST] copying files to temp dir (remove leading _ if any): {temp_out}")
#     # copy and strip leading underscores
#     for root, dirs, files in os.walk(txt_dir):
#         rel_root = os.path.relpath(root, txt_dir)
#         dst_subdir = os.path.join(temp_out, '' if rel_root == '.' else rel_root)
#         os.makedirs(dst_subdir, exist_ok=True)
#         for fn in files:
#             src_path = os.path.join(root, fn)
#             new_name = fn[1:] if fn.startswith('_') else fn
#             dst_path = os.path.join(dst_subdir, new_name)
#             shutil.copy2(src_path, dst_path)
#     for fn in os.listdir(temp_out):
#         fpath = os.path.join(temp_out, fn)
#         if not os.path.isfile(fpath): continue
#         if fn.lower().endswith('.toml'):
#             if args.verbose: print(f"[POST] processing TOML {fpath}")
#             try:
#                 update_toml_file_postprocess(fpath, temp_out, args.endianness, args.data_layout, verbose=args.verbose)
#             except Exception as e:
#                 print(f"[ERROR] failed to update {fpath}: {e}")

#     # overwrite txt_dir with processed files
#     if args.verbose: print(f"[POST] writing processed files back to {txt_dir}")
#     for root, dirs, files in os.walk(txt_dir):
#         for fn in files:
#             try:
#                 os.remove(os.path.join(root, fn))
#             except Exception:
#                 pass
#     for root, dirs, files in os.walk(temp_out):
#         rel_root = os.path.relpath(root, temp_out)
#         dst_subdir = os.path.join(txt_dir, '' if rel_root == '.' else rel_root)
#         os.makedirs(dst_subdir, exist_ok=True)
#         for fn in files:
#             shutil.copy2(os.path.join(root, fn), os.path.join(dst_subdir, fn))
#     try:
#         shutil.rmtree(temp_out)
#     except Exception:
#         pass

#     # Copy TOMLs to hex_dir and convert txt->hex
#     for fn in sorted(os.listdir(txt_dir)):
#         if fn.lower().endswith('.toml'):
#             try:
#                 shutil.copy2(os.path.join(txt_dir, fn), os.path.join(hex_dir, fn))
#             except Exception as e:
#                 if args.verbose:
#                     print(f"[HEX COPY TOML] failed to copy {fn}: {e}")
#     if args.verbose:
#         print(f"[HEX] converting TXT -> HEX from {txt_dir} into {hex_dir}")
#     convert_all_txts_to_hex(txt_dir, hex_dir, verbose=args.verbose)

#     # If compare requested, run compare now (after generation)
#     if args.compare_input_file:
#         try:
#             cmp_dir = args.out_dir
#             out_csv, summ = do_compare(args.compare_input_file, cmp_dir, args.out_dir, verbose=args.verbose)
#             print(f"[COMPARE DONE] CSV: {out_csv} summary: {summ}")
#         except Exception as e:
#             print(f"[COMPARE ERROR] {e}")

#     print(f"[DONE] wrote {len(written_files)} txt files to {os.path.abspath(txt_dir)} and hex to {os.path.abspath(hex_dir)}")
#     if args.verbose:
#         for p in written_files:
#             print("  ", p)

# # -------------------------
# # CLI
# # -------------------------
# def parse_args():
#     p = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
#     p.add_argument("--input", "-i", required=False, help="Input ONNX model path (omit if only using --compare_input_file to compare existing outputs)")
#     p.add_argument("--out_dir", "-o", default="./onnx_export_out", help="Output directory (will contain 'txt' and 'hex') or root for compare-only mode")
#     p.add_argument("--list_types", action="store_true", help="Only list parent-group-level types and exit")
#     p.add_argument("--types", type=str, help="Comma-separated list of parent op types to export (e.g. Gemm,Conv,Softmax) or 'all'")
#     p.add_argument("--fix_input", type=str, help="Path to .npy/.npz/.txt to use as model input(s)")
#     p.add_argument("--input_shape", type=str, help="Fallback input shape for first input, e.g. '1,3,224,224'")
#     p.add_argument("--numeric_format", choices=["float","int"], default="float", help="Write TXT numeric format (one value per line). Default float.")
#     p.add_argument("--data_layout", choices=["NCHW","NHWC"], default="NCHW", help="Data layout to record in TOML (affects downstream layout expectations).")
#     p.add_argument("--endianness", choices=["little","big"], default="little", help="Memory endianness written into TOML")
#     p.add_argument("--verbose", action="store_true")
#     p.add_argument("--compare_input_file", type=str, help="Local txt or hex file to compare against files under --out_dir (txt/ subdir). If provided without --input, script runs compare-only mode (requires --out_dir).")
#     args = p.parse_args()
#     if args.input_shape:
#         try:
#             args.input_shape_list = [int(x) for x in args.input_shape.split(",") if x.strip()]
#         except Exception:
#             print("ERROR: --input_shape must be comma-separated ints, e.g. 1,3,224,224")
#             sys.exit(1)
#     else:
#         args.input_shape_list = None
#     args.out_dir = os.path.abspath(args.out_dir)
#     return args

# if __name__ == "__main__":
#     args = parse_args()
#     run(args)




#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
result_gen.py
Merged and adjusted per-user requests including compare feature and compare-only mode.
 - If --compare_input_file is provided WITHOUT --input, script will *only* run comparison
   (requires --out_dir to locate txt/hex).
 - If --input is provided, full export flow runs (and optionally comparison after).
 - TXT export: one-value-per-line
 - TOML postprocess writes per-file <file>_width keys; activation/weight/bias widths are computed
   locally for padding decisions but not written as separate activation_width/weight_width/bias_width.
"""
from __future__ import annotations
import argparse
import os
import re
import sys
import tempfile
import shutil
import csv
from collections import OrderedDict, Counter, defaultdict
from typing import List, Dict, Optional, Tuple
import math
from functools import reduce
from operator import mul

# third-party
try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except Exception:
    # onnx optional when only doing compare-only mode, but import error should be raised if user attempts export flow
    onnx = None
    helper = None
    TensorProto = None
    numpy_helper = None

try:
    import numpy as np
except Exception:
    print("ERROR: please install numpy (pip install numpy)")
    raise

HAS_ONNXRUNTIME = True
try:
    import onnxruntime as ort
except Exception:
    HAS_ONNXRUNTIME = False

try:
    import toml
except Exception:
    print("ERROR: please install toml (pip install toml)")
    raise

# -------------------------
# Small utilities
# -------------------------
def ensure_dir(d: str):
    if not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def safe_name(s: str) -> str:
    return re.sub(r'[^0-9A-Za-z_.\-]+', '_', s)

def sanitize(name: str) -> str:
    return re.sub(r'[\\/*?:"<>|]', "_", name)

def product(iterable):
    if not iterable:
        return 1
    return reduce(mul, iterable, 1)

# -------------------------
# IO helpers (TXT writing revised: one value per line)
# -------------------------
def write_array_to_txt(arr: np.ndarray, out_path: str, numeric_format='float', endianness='little'):
    """
    Write one value per line.
    numeric_format: 'float' or 'int'
    """
    arr_flat = np.ravel(arr)
    fmt_int = (numeric_format == 'int')
    with open(out_path, "w", encoding='utf-8') as f:
        if fmt_int:
            for v in arr_flat:
                f.write(f"{int(np.round(v))}\n")
        else:
            for v in arr_flat:
                # full precision
                f.write(repr(float(v)) + "\n")

# -------------------------
# Primary id & grouping logic (same as before)
# -------------------------
def primary_identifier_for_node(node, idx_counter: Dict[str,int], default_prefix="node"):
    if getattr(node, "name", None):
        return node.name
    outs = list(getattr(node, "output", []))
    if len(outs) > 0 and outs[0]:
        return outs[0]
    op = getattr(node, "op_type", "Op")
    cnt = idx_counter.get(op, 0) + 1
    idx_counter[op] = cnt
    return f"{default_prefix}_{op}_{cnt}"

def build_primary_map(model: "onnx.ModelProto") -> Tuple[OrderedDict, Dict[str, "onnx.NodeProto"]]:
    primary_map = OrderedDict()
    first_map = {}
    idx_counter = {}
    for n in model.graph.node:
        pid = primary_identifier_for_node(n, idx_counter)
        if pid not in primary_map:
            primary_map[pid] = []
        primary_map[pid].append(n)
        if pid not in first_map:
            first_map[pid] = n
    return primary_map, first_map

def find_root_parent_name(name: str, primary_keys_set: set):
    if not name:
        return name
    parts = name.split('_')
    for i in range(len(parts)-1, 0, -1):
        cand = '_'.join(parts[:i])
        if cand in primary_keys_set and cand != name:
            return cand
    m = re.match(r"(?i)(.+_softmax_\d+)_.*", name)
    if m:
        return m.group(1)
    return name

def build_parent_groups(model: "onnx.ModelProto") -> OrderedDict:
    primary_map, first_map = build_primary_map(model)
    keys = list(primary_map.keys())
    keyset = set(keys)
    groups = OrderedDict()
    for k in keys:
        groups[k] = {'parent_node': first_map.get(k, None), 'members': [], 'op_types': Counter()}
    for pid in keys:
        root = find_root_parent_name(pid, keyset)
        if root not in groups:
            groups[root] = {'parent_node': None, 'members': [], 'op_types': Counter()}
        for n in primary_map[pid]:
            groups[root]['members'].append((pid, n))
            groups[root]['op_types'][n.op_type] += 1
    for k in list(groups.keys()):
        if len(groups[k]['members']) == 0:
            del groups[k]
    return groups

def build_name_producer_map(model: "onnx.ModelProto") -> Dict[str, "onnx.NodeProto"]:
    producer = {}
    for n in model.graph.node:
        for out in getattr(n, "output", []):
            if out and out not in producer:
                producer[out] = n
    return producer

def build_consumers_map(model: "onnx.ModelProto") -> Dict[str, List["onnx.NodeProto"]]:
    consumers = defaultdict(list)
    for n in model.graph.node:
        for inp in getattr(n, "input", []):
            if inp:
                consumers[inp].append(n)
    return consumers

def build_initializer_map(model: "onnx.ModelProto") -> Dict[str, "onnx.TensorProto"]:
    return {init.name: init for init in model.graph.initializer}

def classify_initializers_for_node(node: "onnx.NodeProto", init_map: Dict[str, "onnx.TensorProto"]):
    weights = []
    biases = []
    others = []
    for in_name in getattr(node, "input", []):
        if not in_name or in_name not in init_map:
            continue
        t = init_map[in_name]
        lname = in_name.lower()
        shape = list(t.dims) if t.dims else []
        nd = len(shape)
        if 'bias' in lname or nd == 1:
            biases.append(in_name)
        elif 'weight' in lname or nd > 1:
            weights.append(in_name)
        else:
            if nd == 1:
                biases.append(in_name)
            else:
                weights.append(in_name)
    return weights, biases, others

def add_tensor_outputs_to_model(model: "onnx.ModelProto", tensor_names: List[str]) -> "onnx.ModelProto":
    m = onnx.ModelProto()
    m.CopyFrom(model)
    existing = set([o.name for o in m.graph.output])
    known_vi = {vi.name: vi for vi in list(m.graph.value_info) + list(m.graph.input) + list(m.graph.output)}
    for t in tensor_names:
        if not t or t in existing:
            continue
        if t in known_vi:
            m.graph.output.extend([known_vi[t]])
            existing.add(t)
            continue
        found_init = None
        for init in m.graph.initializer:
            if init.name == t:
                found_init = init
                break
        if found_init:
            vi = helper.make_tensor_value_info(t, found_init.data_type, list(found_init.dims))
            m.graph.output.extend([vi])
            existing.add(t)
            continue
        vi = helper.make_tensor_value_info(t, TensorProto.FLOAT, None)
        m.graph.output.extend([vi])
        existing.add(t)
    return m

def build_input_feed(model: "onnx.ModelProto", fix_input: Optional[str], input_shape: Optional[List[int]], verbose=False):
    init_names = {init.name for init in model.graph.initializer}
    inputs = [vi for vi in model.graph.input if vi.name not in init_names]
    feed = {}
    if fix_input:
        if not os.path.exists(fix_input):
            raise FileNotFoundError(f"--fix_input path not found: {fix_input}")
        if fix_input.endswith(".npy"):
            arr = np.load(fix_input)
            if len(inputs) == 0:
                raise ValueError("Model has no runtime inputs but --fix_input provided")
            feed[inputs[0].name] = arr
            if verbose:
                print(f"[INFO] Loaded .npy for input {inputs[0].name} shape={arr.shape}")
            return feed
        if fix_input.endswith(".npz"):
            data = np.load(fix_input)
            for k in data.files:
                feed[k] = data[k]
            if verbose:
                print(f"[INFO] Loaded .npz inputs: {list(feed.keys())}")
            return feed
        txt = open(fix_input, "r", encoding='utf-8').read().strip().split()
        nums = [float(x) for x in txt]
        if len(inputs) == 0:
            raise ValueError("No model inputs to map text file")
        vi = inputs[0]
        shape = None
        try:
            dims = vi.type.tensor_type.shape.dim
            shape = [int(d.dim_value) if (d.dim_value is not None and d.dim_value != 0) else -1 for d in dims]
        except Exception:
            shape = None
        if not shape and input_shape:
            shape = input_shape
        if not shape:
            raise ValueError("Cannot determine input shape; provide --input_shape")
        size = int(np.prod([s if s>0 else 1 for s in shape]))
        if len(nums) < size:
            raise ValueError(f"text file has {len(nums)} numbers but need {size}")
        arr = np.array(nums[:size], dtype=np.float32).reshape([s if s>0 else 1 for s in shape])
        feed[vi.name] = arr
        if verbose:
            print(f"[INFO] Loaded text input mapped to {vi.name} shape={arr.shape}")
        return feed
    for i, vi in enumerate(inputs):
        shape = None
        try:
            dims = vi.type.tensor_type.shape.dim
            shape = [int(d.dim_value) if (d.dim_value is not None and d.dim_value != 0) else -1 for d in dims]
        except Exception:
            shape = None
        if shape:
            final = []
            for d in shape:
                if d <= 0:
                    if input_shape and len(input_shape) == len(shape):
                        final.append(input_shape[len(final)])
                    else:
                        final.append(1)
                else:
                    final.append(d)
        else:
            if input_shape:
                final = input_shape
            else:
                final = [1,3,224,224] if i == 0 else [1,1]
        arr = np.random.rand(*final).astype(np.float32)
        feed[vi.name] = arr
        if verbose:
            print(f"[INFO] Generated random input for {vi.name} shape={arr.shape}")
    
    return feed


def save_generated_inputs_to_txt(model: "onnx.ModelProto", feed: Dict[str, np.ndarray], save_input_path: str, numeric_format: str = "float", verbose: bool = False):
    """
    Persist generated runtime inputs to txt files in the same one-value-per-line format
    that build_input_feed() can later read back with --fix_input.

    Rules:
      - If there is exactly one runtime input, save to the exact path provided.
      - If there are multiple runtime inputs, save as <base>_input1.txt, <base>_input2.txt, ...
        where <base> comes from the provided path (or directory basename if a directory is given).
    """
    init_names = {init.name for init in model.graph.initializer}
    inputs = [vi for vi in model.graph.input if vi.name not in init_names]
    if not inputs:
        raise ValueError("Model has no runtime inputs to save")

    save_input_path = os.path.abspath(save_input_path)
    save_dir = os.path.dirname(save_input_path) or "."

    ensure_dir(save_dir)

    if len(inputs) == 1:
        vi = inputs[0]
        if vi.name not in feed:
            raise KeyError(f"Generated feed missing input tensor: {vi.name}")
        write_array_to_txt(feed[vi.name], save_input_path, numeric_format=numeric_format)
        if verbose:
            print(f"[SAVE INPUT] wrote {save_input_path} for {vi.name} shape={feed[vi.name].shape}")
        return [save_input_path]

    saved_paths = []
    # For multiple runtime inputs, save as input1.txt, input2.txt, ... in the same directory.
    for idx, vi in enumerate(inputs, start=1):
        if vi.name not in feed:
            raise KeyError(f"Generated feed missing input tensor: {vi.name}")
        out_path = os.path.join(save_dir, f"input{idx}.txt")
        write_array_to_txt(feed[vi.name], out_path, numeric_format=numeric_format)
        saved_paths.append(out_path)
        if verbose:
            print(f"[SAVE INPUT] wrote {out_path} for {vi.name} shape={feed[vi.name].shape}")
    return saved_paths

# -------------------------
# Softmax helpers
# -------------------------
def extract_clip_params(node: "onnx.NodeProto", init_map: Dict[str, "onnx.TensorProto"]):
    minv = None
    maxv = None
    for i, iname in enumerate(getattr(node, "input", [])):
        if not iname:
            continue
        if iname in init_map:
            arr = numpy_helper.to_array(init_map[iname])
            try:
                val = float(np.ravel(arr)[0])
            except Exception:
                val = None
            if i == 1:
                minv = val
            elif i == 2:
                maxv = val
    for attr in getattr(node, "attribute", []):
        if attr.name == "min":
            try:
                minv = float(attr.f)
            except Exception:
                pass
        if attr.name == "max":
            try:
                maxv = float(attr.f)
            except Exception:
                pass
    return minv, maxv

def extract_gather_table(node: "onnx.NodeProto", init_map: Dict[str, "onnx.TensorProto"]):
    inputs = getattr(node, "input", [])
    if len(inputs) >= 1 and inputs[0] in init_map:
        return numpy_helper.to_array(init_map[inputs[0]])
    for iname in inputs:
        if iname in init_map:
            return numpy_helper.to_array(init_map[iname])
    return None

# -------------------------
# TOML + TXT->HEX helpers (from earlier versions)
# -------------------------
NUM_RE = re.compile(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?')

def read_numbers_from_txt(path):
    try:
        text = open(path, 'r', encoding='utf-8').read()
    except Exception:
        return []
    nums = NUM_RE.findall(text)
    res = []
    for s in nums:
        try:
            v = float(s)
        except:
            continue
        res.append(v)
    return res

def is_all_int_like(numbers):
    for v in numbers:
        if abs(v - round(v)) > 1e-9:
            return False
    return True

def decide_width_from_numbers(numbers):
    if not numbers:
        return "int8"
    for v in numbers:
        if v < -128 or v > 127:
            return "int16"
    return "int8"

def pad_shape_4(shape: List[int]) -> List[int]:
    s = list(shape)
    while len(s) < 4:
        s.insert(0, 0)
    if len(s) > 4:
        s = s[-4:]
    return s

def compact_nonzero(seq: List[int]) -> List[int]:
    return [x for x in seq if x != 0]

def pad_and_write_nums_preserving_layout(txt_path: str, orig_shape4: List[int], new_shape4: List[int], verbose: bool=False) -> int:
    nums = read_numbers_from_txt(txt_path)
    if nums is None:
        return 0
    fmt_int = is_all_int_like(nums) or len(nums) == 0

    orig_nonzero = [d for d in orig_shape4 if d > 0]
    if not orig_nonzero:
        old_total = len(nums)
        new_nonzero = [d for d in new_shape4 if d > 0]
        new_total = product(new_nonzero) if new_nonzero else old_total
        missing = int(max(0, new_total - old_total))
        if missing > 0:
            with open(txt_path, 'a', encoding='utf-8') as f:
                if fmt_int:
                    for _ in range(missing):
                        f.write("0\n")
                else:
                    for _ in range(missing):
                        f.write("0.000000\n")
        return missing

    new_nonzero = [d for d in new_shape4 if d > 0]
    if len(orig_nonzero) != len(new_nonzero):
        old_total = len(nums)
        new_total = product(new_nonzero) if new_nonzero else old_total
        missing = int(max(0, new_total - old_total))
        if missing > 0:
            with open(txt_path, 'a', encoding='utf-8') as f:
                if fmt_int:
                    for _ in range(missing):
                        f.write("0\n")
                else:
                    for _ in range(missing):
                        f.write("0.000000\n")
        return missing

    old_total = product(orig_nonzero)
    new_total = product(new_nonzero)
    pad_count = int(max(0, new_total - old_total))
    if pad_count == 0:
        return 0

    try:
        arr = np.array(nums, dtype=np.float64)
        if arr.size != old_total:
            if arr.size < old_total:
                arr = np.concatenate([arr, np.zeros(old_total - arr.size, dtype=arr.dtype)])
            else:
                arr = arr[:old_total]
        arr = arr.reshape(tuple(orig_nonzero))
        newarr = np.zeros(tuple(new_nonzero), dtype=arr.dtype)
        slices = tuple(slice(0, d) for d in orig_nonzero)
        newarr[slices] = arr
        fmt = '%d' if fmt_int else '%.6f'
        try:
            np.savetxt(txt_path, newarr.flatten(), fmt=fmt)
        except Exception:
            with open(txt_path, 'w', encoding='utf-8') as f:
                if fmt_int:
                    for v in newarr.flatten():
                        f.write(f"{int(round(v))}\n")
                else:
                    for v in newarr.flatten():
                        f.write(f"{float(v):.6f}\n")
        if verbose:
            print(f"[PAD MULTI] {txt_path}: old_shape={orig_nonzero} new_shape={new_nonzero} pad_count={pad_count}")
        return pad_count
    except Exception as e:
        if verbose:
            print(f"[PAD FAIL] cannot reshape/pad preserving layout for {txt_path}: {e}. Falling back to append zeros.")
        with open(txt_path, 'a', encoding='utf-8') as f:
            if fmt_int:
                for _ in range(pad_count):
                    f.write("0\n")
            else:
                for _ in range(pad_count):
                    f.write("0.000000\n")
        return pad_count

def pad_to_multiple_of(x, m):
    if m <= 0:
        return x
    return ((x + m - 1) // m) * m

# Strict find: only filenames that start with exact prefix + '_' or equal prefix
def find_txts_for_prefix(dirpath, prefix):
    fl = []
    re_pat = re.compile(r'^' + re.escape(prefix) + r'(?:_|$)')
    for fn in os.listdir(dirpath):
        full = os.path.join(dirpath, fn)
        if not os.path.isfile(full):
            continue
        low = fn.lower()
        if not low.endswith('.txt'):
            continue
        name_no_ext = os.path.splitext(fn)[0]
        if re_pat.match(name_no_ext):
            fl.append(name_no_ext)
    return sorted(fl)

# -------------------------
# file sorting key (user-specified rule)
# -------------------------
def get_file_sort_key(name_no_ext: str, base: str):
    """
    涓ユ牸鎸夌敤鎴疯鍒欙細
    - 浠?'_' 鍒嗗壊
    - 浠庡彸鍚戝乏鎵?    - 鎵惧埌绗竴涓函鏁板瓧 token 鍗充负缁勫簭鍙?seq锛堝鏋滄病鏈夋暟瀛楀垯 seq=999999锛?    - 鎸?kind ordering: input < weight < param/bias < output < others
    - 鏀寔 input1/input2, param1, output2 绛夊瓙绱㈠紩
    """
    tokens = name_no_ext.split('_')

    # ---------- 1. 瑙ｆ瀽 seq锛坣ode 搴忓彿锛?----------
    seq = 999999
    for t in reversed(tokens):
        if t.isdigit():
            seq = int(t)
            break

    # ---------- 2. 鏂囦欢绫诲瀷浼樺厛绾?----------
    # input < weight < param/bias < output < others
    kind_order = 4
    subidx = 0
    lower = name_no_ext.lower()

    # input / inputN
    m = re.search(r'_input(\d*)$', lower)
    if m:
        kind_order = 0
        subidx = int(m.group(1)) if m.group(1).isdigit() else 0
        return (seq, kind_order, subidx, name_no_ext)

    # weight / weightN
    m = re.search(r'_weight(\d*)$', lower)
    if m:
        kind_order = 1
        subidx = int(m.group(1)) if m.group(1).isdigit() else 0
        return (seq, kind_order, subidx, name_no_ext)

    # param / paramN / bias
    m = re.search(r'_(param|bias)(\d*)$', lower)
    if m:
        kind_order = 2
        subidx = int(m.group(2)) if m.group(2).isdigit() else 0
        return (seq, kind_order, subidx, name_no_ext)

    # output / outputN
    m = re.search(r'_output(\d*)$', lower)
    if m:
        kind_order = 3
        subidx = int(m.group(1)) if m.group(1).isdigit() else 0
        return (seq, kind_order, subidx, name_no_ext)

    # fallback
    return (seq, kind_order, subidx, name_no_ext)

# -------------------------
# update_toml_file_postprocess (keeps per-file _width, local widths not written)
# -------------------------
def update_toml_file_postprocess(toml_path, output_dir, endianness, data_layout, verbose=False):
    """
    Postprocess TOML:
      - Strictly collect txt files with prefix == base and order them by seq/kind/subindex
      - For each file compute per-file width and set <file>_width (written into TOML)
      - Compute activation/weight/bias widths locally for padding decisions but DO NOT write them into TOML
    """
    try:
        data = toml.load(toml_path)
    except Exception as e:
        if verbose: print(f"[WARN] cannot parse TOML {toml_path}: {e}")
        return
    qnp = None
    if 'quant_node_profile' in data:
        qnp = data['quant_node_profile']
    else:
        if 'name' in data and 'type' in data:
            qnp = data
        else:
            for k, v in data.items():
                if isinstance(v, dict) and ('type' in v or 'name' in v):
                    qnp = v
                    break
    if qnp is None:
        if verbose: print(f"[WARN] TOML {toml_path} doesn't contain quant_node_profile; skipping.")
        return

    base = os.path.splitext(os.path.basename(toml_path))[0]
    dirpath = os.path.dirname(toml_path)

    file_list = find_txts_for_prefix(dirpath, base)
    if verbose: print(f"[TOML] {base} raw matched {len(file_list)} txt files")

    node_type = qnp.get('type', '')
    node_type_low = str(node_type).lower() if node_type is not None else ''
    if node_type_low in ('reducesum', 'reduce_sum', 'reduce-sum'):
        desired = []
        in_name = f"{base}_input"
        out_name = f"{base}_output"
        if in_name in file_list:
            desired.append(in_name)
        if out_name in file_list:
            desired.append(out_name)
        if desired:
            removed = set(file_list) - set(desired)
            if verbose and removed:
                print(f"[TOML REDUCESUM] Filtering file_list for {base}: removed auxiliary files -> {sorted(list(removed))}")
            file_list = desired

    try:
        sorted_files = sorted(file_list, key=lambda fn: get_file_sort_key(fn, base))
    except Exception as e:
        if verbose:
            print(f"[TOML SORT] sorting failed for base={base}: {e}; fallback to lexical")
        sorted_files = sorted(file_list)

    qnp['file_list'] = sorted_files
    if verbose:
        print(f"[TOML] {base} ordered file_list -> {sorted_files}")

    # Compute per-file widths (these are authoritative and WILL be written into TOML as <file>_width)
    for fn in sorted_files:
        txt_path = os.path.join(dirpath, fn + '.txt')
        if not os.path.exists(txt_path):
            qnp[f"{fn}_width"] = "int8"
            if verbose:
                print(f"[TOML WIDTH] {fn}: txt missing, default width int8")
            continue
        nums = read_numbers_from_txt(txt_path)
        decided = decide_width_from_numbers(nums)
        qnp[f"{fn}_width"] = decided
        if verbose:
            print(f"[TOML WIDTH] {fn}: decided {decided} (n_values={len(nums)})")

    # ---- Compatibility local widths (compute but DO NOT write back into TOML) ----
    # We'll compute activation/weight/bias widths and keep them in local variables
    has_activation = any(s.endswith('_input') or s.endswith('_output') for s in sorted_files)
    weight_files = [fn for fn in sorted_files if fn.endswith('_weight')]
    bias_files = [fn for fn in sorted_files if fn.endswith('_bias') or fn.endswith('_param_0') or fn.endswith('_param_1')]

    file_to_path = {fn: os.path.join(dirpath, fn + '.txt') for fn in sorted_files}

    # activation width (local only)
    a_width = None
    if has_activation:
        candidate = None
        for pref in ('_input', '_output'):
            for fn in sorted_files:
                if fn.endswith(pref):
                    candidate = fn
                    break
            if candidate:
                break
        if candidate:
            nums = read_numbers_from_txt(file_to_path[candidate])
            a_width = decide_width_from_numbers(nums)
        else:
            a_width = "int8"
        if verbose: print(f"[LOCAL WIDTH] activation_width -> {a_width} (from {candidate})")

    # weight width (local only)
    w_width = None
    if weight_files:
        candidate = weight_files[0]
        nums = read_numbers_from_txt(file_to_path[candidate])
        w_width = decide_width_from_numbers(nums)
        if verbose: print(f"[LOCAL WIDTH] weight_width -> {w_width} (from {candidate})")
    else:
        w_width = None

    # bias width (local only)
    b_width = None
    if bias_files or node_type_low == 'add':
        candidate = None
        for fn in sorted_files:
            if fn.endswith('_bias'):
                candidate = fn
                break
        if candidate is None:
            for suff in ('_param_1', '_param_0'):
                for fn in sorted_files:
                    if fn.endswith(suff):
                        candidate = fn
                        break
                if candidate:
                    break
        if candidate:
            nums = read_numbers_from_txt(file_to_path[candidate])
            b_width = decide_width_from_numbers(nums)
        else:
            b_width = "int8"
        if verbose: print(f"[LOCAL WIDTH] bias_width -> {b_width} (from {candidate})")
    else:
        b_width = None

    # decide node_category for padding decisions (local only)
    special_ops_w16 = {'relu', 'softmax', 'mul', 'concat', 'reduce_sum'}
    is_single_add = (node_type_low == 'add' and isinstance(b_width, str) and b_width.lower() == 'int8')
    if is_single_add:
        node_category = 'single_add'
    else:
        node_category = node_type_low

    # perform HW shape adjustments & pad txts if needed (note: adjust_shape_and_pad_txt_for_shape_key may be provided elsewhere)
    changed_shapes = {}
    for key in ('input_shape', 'output_shape', 'weight_shape', 'bias_shape'):
        if key in qnp:
            sh = qnp.get(key)
            if isinstance(sh, (list, tuple)) and len(sh) >= 1:
                try:
                    h_mult = 8
                    w_mult = 8
                    if node_category in special_ops_w16 or node_category == 'single_add':
                        w_mult = 16
                    # the user-provided function adjust_shape_and_pad_txt_for_shape_key is expected in the script
                    if 'adjust_shape_and_pad_txt_for_shape_key' in globals():
                        new_sh, pad_count = adjust_shape_and_pad_txt_for_shape_key(dirpath, base, key, qnp, sh, verbose=verbose, h_mult=h_mult, w_mult=w_mult)
                        if pad_count > 0:
                            qnp[key] = new_sh
                            changed_shapes[key] = pad_count
                except Exception as e:
                    if verbose:
                        print(f"[HW PAD ERROR] key={key} toml={toml_path} error={e}")
    if verbose and changed_shapes:
        print(f"[HW PAD] {toml_path} changed shapes (H/W padded): {changed_shapes}")

    # add data_layout and memory_endianness to tail and write TOML
    # NOTE: do not write activation_width/weight_width/bias_width into TOML (they remain local only)
    wrapper = {'quant_node_profile': qnp}
    toml_out = toml.dumps(wrapper)
    toml_out = re.sub(r'\[\s+', '[', toml_out)
    toml_out = re.sub(r',\s*\]', ']', toml_out)
    toml_out = re.sub(r'\{\s+', '{', toml_out)
    toml_out = re.sub(r'\s+\}', '}', toml_out)
    tail_lines = []
    tail_lines.append(f'memory_endianness = "{endianness}"')
    tail_lines.append(f'data_layout = "{data_layout}"')
    content = toml_out.rstrip() + "\n" + "\n".join(tail_lines)
    with open(toml_path, 'w', encoding='utf-8') as f:
        f.write(content)
    if verbose: print(f"[WRITE TOML] updated {toml_path}")

# -------------------------
# TXT->HEX helpers
# -------------------------
def int_from_str_round(s):
    v = float(s)
    return int(round(v))

def to_bytes_big_endian(num, nbytes):
    mask = (1 << (nbytes*8)) - 1
    val = num & mask
    res = []
    for i in reversed(range(nbytes)):
        b = (val >> (8*i)) & 0xFF
        res.append(f"{b:02X}")
    return res

def _build_widths_map_from_tomls(source_dir: str, verbose: bool=False) -> Dict[str, str]:
    widths: Dict[str, str] = {}
    for fn in os.listdir(source_dir):
        if not fn.lower().endswith('.toml'):
            continue
        toml_path = os.path.join(source_dir, fn)
        try:
            data = toml.load(toml_path)
        except Exception as e:
            if verbose:
                print(f"[WIDTHS] failed load toml {toml_path}: {e}")
            continue
        qnp = None
        if 'quant_node_profile' in data:
            qnp = data['quant_node_profile']
        else:
            if 'name' in data and 'type' in data:
                qnp = data
            else:
                for k, v in data.items():
                    if isinstance(v, dict) and ('type' in v or 'name' in v):
                        qnp = v
                        break
        if not qnp:
            continue
        fl = qnp.get('file_list', []) or []
        act_w = qnp.get('activation_width')
        wt_w  = qnp.get('weight_width')
        bias_w= qnp.get('bias_width')
        node_type = qnp.get('type', '')
        node_type_low = str(node_type).lower() if node_type is not None else ''
        node_name_low = str(qnp.get('name', '')).lower() if qnp.get('name') is not None else ''
        for fname in fl:
            per_key = f"{fname}_width"
            if per_key in qnp:
                widths[fname] = qnp[per_key]
                continue
            if fname.endswith('_bias'):
                if isinstance(bias_w, str):
                    widths[fname] = bias_w
                elif isinstance(bias_w, (int, float)):
                    widths[fname] = 'int16' if int(bias_w) != 8 else 'int8'
            elif fname.endswith('_weight'):
                if isinstance(wt_w, str):
                    widths[fname] = wt_w
                elif isinstance(wt_w, (int, float)):
                    widths[fname] = 'int16' if int(wt_w) != 8 else 'int8'
            elif fname.endswith('_input') or fname.endswith('_output'):
                if isinstance(act_w, str):
                    widths[fname] = act_w
                elif isinstance(act_w, (int, float)):
                    widths[fname] = 'int16' if int(act_w) != 8 else 'int8'
            else:
                if '_param_' in fname:
                    if isinstance(bias_w, str):
                        widths[fname] = bias_w
                    elif isinstance(wt_w, str) and fname.endswith('_param_1') is False:
                        widths[fname] = wt_w
        if node_type_low == 'reducesum' or node_type_low == 'reduce_sum' or node_type_low == 'reduce-sum':
            for fname in fl:
                if fname.endswith('_output'):
                    widths[fname] = 'int16'
                    if verbose:
                        print(f"[WIDTH_OVERRIDE] ReduceSum '{qnp.get('name','')}' forcing {fname} -> int16")
        if node_type_low == 'mul' and node_name_low.endswith('_softmax'):
            for fname in fl:
                if fname.endswith('_output'):
                    widths[fname] = 'int16'
                    if verbose:
                        print(f"[WIDTH_OVERRIDE] Mul(_softmax) '{qnp.get('name','')}' forcing {fname} -> int16")
    if verbose:
        print(f"[WIDTHS] built widths map for {len(widths)} files")
    return widths

def process_txt_to_hex(txt_path: str, hex_path: str, force_width: Optional[str]=None, verbose: bool=False):
    if verbose: print(f"[HEX] {txt_path} -> {hex_path} (force_width={force_width})")
    try:
        with open(txt_path, 'r', encoding='utf-8') as f:
            raw_lines = f.readlines()
    except Exception as e:
        print(f"[ERROR] cannot read {txt_path}: {e}")
        return

    current_bytes = []
    bytes_used = 0
    hex_lines = []

    for lineno, line in enumerate(raw_lines, start=1):
        s = line.strip()
        if not s:
            continue
        try:
            num = int_from_str_round(s)
        except Exception:
            if verbose:
                print(f"[HEX SKIP] non-number line {lineno}: '{s}'")
            continue

        if force_width == 'int16':
            byte_len = 2
        elif force_width == 'int8':
            byte_len = 1
        else:
            if -128 <= num <= 127:
                byte_len = 1
            else:
                byte_len = 2

        if force_width == 'int8' and not (-128 <= num <= 127):
            if verbose:
                print(f"[HEX WARN] value {num} out of int8 range for file {os.path.basename(txt_path)}; will mask to low8 (line {lineno})")

        byte_hex_list = to_bytes_big_endian(num, byte_len)

        if bytes_used + byte_len > 16:
            pad_n = 16 - bytes_used
            if pad_n > 0:
                current_bytes.extend(['00'] * pad_n)
            hex_lines.append(''.join(current_bytes))
            if verbose:
                print(f"[HEX FLUSH] flush line bytes_used={bytes_used} pad={pad_n} ({txt_path})")
            current_bytes = []
            bytes_used = 0

        current_bytes.extend(byte_hex_list)
        bytes_used += byte_len

        if bytes_used == 16:
            hex_lines.append(''.join(current_bytes))
            current_bytes = []
            bytes_used = 0

    if bytes_used > 0:
        pad_n = 16 - bytes_used
        current_bytes.extend(['00'] * pad_n)
        hex_lines.append(''.join(current_bytes))
        if verbose:
            print(f"[HEX FINAL] final pad {pad_n} bytes for {txt_path}")

    try:
        with open(hex_path, 'w', encoding='utf-8') as out:
            out.write('\n'.join(hex_lines))
    except Exception as e:
        print(f"[ERROR] failed to write {hex_path}: {e}")
        return
    if verbose:
        print(f"[HEX DONE] wrote {hex_path}, {len(hex_lines)} lines")

def convert_all_txts_to_hex(source_dir: str, target_hex_dir: str, verbose: bool=False):
    os.makedirs(target_hex_dir, exist_ok=True)
    widths_map = _build_widths_map_from_tomls(source_dir, verbose=verbose)

    def get_toml_node_info_for_base(base_name: str):
        toml_path = os.path.join(source_dir, base_name + '.toml')
        if not os.path.exists(toml_path):
            return None, None
        try:
            data = toml.load(toml_path)
        except Exception:
            return None, None
        qnp = None
        if 'quant_node_profile' in data:
            qnp = data['quant_node_profile']
        else:
            if 'name' in data and 'type' in data:
                qnp = data
            else:
                for k, v in data.items():
                    if isinstance(v, dict) and ('type' in v or 'name' in v):
                        qnp = v
                        break
        if not qnp:
            return None, None
        ntype = qnp.get('type')
        nname = qnp.get('name')
        return (str(ntype).lower() if ntype is not None else None, str(nname).lower() if nname is not None else None)

    for filename in sorted(os.listdir(source_dir)):
        if not filename.lower().endswith('.txt'):
            continue
        lower = filename.lower()
        if 'size' in lower or 'scales' in lower:
            if verbose:
                print(f"[HEX SKIP] skip {filename}")
            continue
        txt_path = os.path.join(source_dir, filename)
        hex_name = filename[:-4] + '.hex'
        hex_path = os.path.join(target_hex_dir, hex_name)
        base = os.path.splitext(filename)[0]

        force_w = widths_map.get(base)

        if base.lower().endswith('_output'):
            node_type_from_toml, node_name_from_toml = get_toml_node_info_for_base(base)
            if node_type_from_toml in ('reducesum', 'reduce_sum', 'reduce-sum'):
                force_w = 'int16'
                if verbose:
                    print(f"[HEX FORCE] ReduceSum detected for {base}, forcing output -> int16")
            elif node_type_from_toml == 'mul' and node_name_from_toml is not None and node_name_from_toml.endswith('_softmax'):
                force_w = 'int16'
                if verbose:
                    print(f"[HEX FORCE] Mul(_softmax) detected for {base}, forcing output -> int16")

        if widths_map.get(base) == 'int16':
            base_low = base.lower()
            looks_like_clip = ('clip' in base_low)
            if looks_like_clip:
                nums = read_numbers_from_txt(txt_path)
                decided = decide_width_from_numbers(nums)
                if verbose:
                    print(f"[HEX CLIP-RECHECK] widths_map said int16 for {base} but file looks like clip; data-based decision -> {decided}")
                force_w = decided
            else:
                force_w = 'int16'
                if verbose:
                    print(f"[HEX FINAL] widths_map forced int16 for {base}")

        process_txt_to_hex(txt_path, hex_path, force_width=force_w, verbose=verbose)

    if verbose:
        print(f"[HEX ALL DONE] output dir: {target_hex_dir}")

# -------------------------
# comparison helpers
# -------------------------
def parse_hex_file_to_ints(hex_path: str, width: str, verbose: bool=False) -> List[int]:
    """
    Parse hex file (the format produced by this script: lines of concatenated hex bytes)
    width: 'int8' or 'int16'
    returns list of signed integers
    """
    if width not in ('int8', 'int16'):
        raise ValueError("width must be 'int8' or 'int16'")
    try:
        with open(hex_path, 'r', encoding='utf-8') as f:
            lines = [ln.strip() for ln in f.readlines() if ln.strip()]
    except Exception as e:
        if verbose:
            print(f"[PARSE HEX] cannot read {hex_path}: {e}")
        return []
    bytes_seq = []
    for ln in lines:
        # each line is like 'AABBCCDDEE...'
        s = re.sub(r'\s+', '', ln)
        if len(s) % 2 != 0:
            s = s[:-1]  # truncate odd nibble
        for i in range(0, len(s), 2):
            try:
                b = int(s[i:i+2], 16)
            except Exception:
                b = 0
            bytes_seq.append(b)
    vals = []
    if width == 'int8':
        for b in bytes_seq:
            if b >= 128:
                vals.append(b - 256)
            else:
                vals.append(b)
    else:  # int16 big-endian
        if len(bytes_seq) % 2 != 0:
            # drop last pad byte
            bytes_seq = bytes_seq[:-1]
        for i in range(0, len(bytes_seq), 2):
            b1 = bytes_seq[i]
            b2 = bytes_seq[i+1]
            v = (b1 << 8) | b2
            if v >= 32768:
                v -= 65536
            vals.append(v)
    if verbose:
        print(f"[PARSE HEX] parsed {len(vals)} values from {hex_path} as {width}")
    return vals

def compare_number_lists(src: List[float], tgt: List[float], eps: float=1e-12):
    """
    Compare two numeric lists element-wise; return per-index rows and summary
    rows: list of tuples (index, src_val, tgt_val, abs_diff, rel_pct)
    summary: dict
    """
    n_src = len(src)
    n_tgt = len(tgt)
    n_comp = min(n_src, n_tgt)
    rows = []
    exact_equal = 0
    abs_diffs = []
    rels = []
    for i in range(n_comp):
        s = float(src[i])
        t = float(tgt[i])
        ad = abs(s - t)
        abs_diffs.append(ad)
        rel = (ad / (abs(t) + eps)) * 100.0
        rels.append(rel)
        if abs(s - t) == 0:
            exact_equal += 1
        rows.append((i, s, t, ad, rel))
    mean_abs = float(np.mean(abs_diffs)) if abs_diffs else 0.0
    mean_rel = float(np.mean(rels)) if rels else 0.0
    pct_equal = (exact_equal / n_comp * 100.0) if n_comp > 0 else 0.0
    summary = {'n_src': n_src, 'n_tgt': n_tgt, 'n_compared': n_comp, 'mean_abs_diff': mean_abs, 'mean_rel_pct': mean_rel, 'pct_exact_equal': pct_equal}
    return rows, summary

def write_compare_csv(out_csv_path: str, rows: List[Tuple], summary: Dict, verbose: bool=False):
    with open(out_csv_path, 'w', newline='', encoding='utf-8') as csvf:
        writer = csv.writer(csvf)
        writer.writerow(['index','src_value','tgt_value','abs_diff','rel_diff_pct'])
        for r in rows:
            writer.writerow([r[0], r[1], r[2], r[3], r[4]])
        writer.writerow([])
        writer.writerow(['summary','value'])
        for k,v in summary.items():
            writer.writerow([k, v])
    if verbose:
        print(f"[COMPARE CSV] wrote {out_csv_path}")

def do_compare(compare_input_file: str, compare_dir: Optional[str], out_dir: str, verbose: bool=False):
    """
    compare_input_file: local path to .txt or .hex
    compare_dir: directory to find counterpart (default out_dir)
    behavior:
      - if compare_input_file endswith .txt: find counterpart at compare_dir/txt/<basename>.txt
      - if compare_input_file endswith .hex: find counterpart txt at compare_dir/txt/<basename>.txt, use it to decide int8/int16 for parsing given hex; compare reconstructed ints to counterpart txt numbers
    Output csv to out_dir/compare_<basename>.csv
    """
    if compare_dir is None:
        compare_dir = out_dir
    base = os.path.splitext(os.path.basename(compare_input_file))[0]
    local_is_hex = compare_input_file.lower().endswith('.hex')
    local_is_txt = compare_input_file.lower().endswith('.txt')
    if not (local_is_hex or local_is_txt):
        raise ValueError("compare_input_file must be .txt or .hex")

    # find counterpart txt in compare_dir/txt/
    counterpart_txt = os.path.join(compare_dir, 'txt', base + '.txt')
    if not os.path.exists(counterpart_txt):
        raise FileNotFoundError(f"Counterpart not found at {counterpart_txt}")

    # read counterpart numbers
    tgt_nums = read_numbers_from_txt(counterpart_txt)

    if local_is_txt:
        src_nums = read_numbers_from_txt(compare_input_file)
    else:
        # local is hex -> decide width by examining counterpart txt numeric range
        decided = decide_width_from_numbers(tgt_nums)
        if verbose:
            print(f"[COMPARE] counterpart {counterpart_txt} decided width {decided} -> parsing provided hex accordingly")
        src_nums = parse_hex_file_to_ints(compare_input_file, decided, verbose=verbose)

    # convert to floats for comparison
    srcf = [float(x) for x in src_nums]
    tgtf = [float(x) for x in tgt_nums]

    rows, summary = compare_number_lists(srcf, tgtf)
    out_csv = os.path.join(out_dir, f"compare_{base}.csv")
    write_compare_csv(out_csv, rows, summary, verbose=verbose)
    return out_csv, summary

# -------------------------
# Main run (merge)
# -------------------------
def run(args):
    # If user requested compare-only (provided compare_input_file but not input),
    # skip ONNX/model loading and export logic; only run comparison.
    if args.compare_input_file and not args.input:
        # require out_dir to exist (user must provide directory where txt/hex live)
        if not args.out_dir:
            print("ERROR: --out_dir must be provided when using --compare_input_file without --input")
            sys.exit(1)
        if not os.path.exists(args.out_dir):
            print(f"ERROR: out_dir does not exist: {args.out_dir}")
            sys.exit(1)
        try:
            out_csv, summ = do_compare(args.compare_input_file, args.out_dir, args.out_dir, verbose=args.verbose)
            print(f"[COMPARE DONE] CSV: {out_csv} summary: {summ}")
            return
        except Exception as e:
            print(f"[COMPARE ERROR] {e}")
            sys.exit(1)

    # Otherwise proceed with full export flow (input must be provided)
    if not args.input:
        print("ERROR: --input is required for export mode (unless using --compare_input_file only).")
        sys.exit(1)

    print(f"[INFO] Loading ONNX model: {args.input}")
    if onnx is None:
        print("ERROR: onnx package not available; install onnx (pip install onnx) to run export mode.")
        sys.exit(1)
    model = onnx.load(args.input)

    groups = build_parent_groups(model)
    if args.list_types:
        parent_op_counter = Counter()
        sample_by_type = defaultdict(list)
        for parent_name, info in groups.items():
            parent_node = info['parent_node']
            if parent_node is None and re.match(r"(?i).+_softmax_\d+$", parent_name):
                parent_op_effective = "Softmax"
            else:
                parent_op_effective = parent_node.op_type if parent_node is not None else "(none)"
            if str(parent_op_effective).lower() == 'cast':
                continue
            parent_op_counter[parent_op_effective] += 1
            sample_by_type[parent_op_effective].append(parent_name)
        print("Node types present in model (parent-group op_type : count):")
        for op, cnt in parent_op_counter.most_common():
            print(f"  {op} : {cnt}")
        print("\nSample parent-group names per type:")
        for op, names in sample_by_type.items():
            print(f"  {op} -> {names[:3]}")
        return

    if not args.types:
        print("ERROR: must specify --types after --list_types")
        sys.exit(1)
    types_req = [t.strip().lower() for t in args.types.split(',') if t.strip()]
    select_all = ('all' in types_req)

    producer_map = build_name_producer_map(model)
    consumer_map = build_consumers_map(model)
    init_map = build_initializer_map(model)

    selected_groups = OrderedDict()
    for parent_name, info in groups.items():
        parent_node = info['parent_node']
        if parent_node is None and re.match(r"(?i).+_softmax_\d+$", parent_name):
            parent_op_effective = "Softmax"
        else:
            parent_op_effective = parent_node.op_type if parent_node is not None else "(none)"
        parent_op_low = str(parent_op_effective).lower()
        if select_all:
            selected_groups[parent_name] = info
            continue
        for tr in types_req:
            if parent_op_low == tr or tr in parent_op_low or parent_op_low in tr:
                selected_groups[parent_name] = info
                break

    if not selected_groups:
        print("[WARN] No parent groups matched requested types. Exiting.")
        sys.exit(0)

    print(f"[INFO] Selected {len(selected_groups)} parent groups for export.")

    all_requested_tensor_names = []
    initializers_to_write = {}
    export_plan = OrderedDict()

    for parent_name, info in selected_groups.items():
        members = info['members']
        is_softmax = bool(re.match(r"(?i).+_softmax_\d+$", parent_name))
        if not is_softmax:
            entries = []
            seq = 1
            for pid, node in members:
                if pid == parent_name:
                    w, b, oth = classify_initializers_for_node(node, init_map)
                    non_init_inputs = [iname for iname in getattr(node, "input", []) if iname and iname not in init_map]
                    outputs = [o for o in getattr(node, "output", []) if o]
                    ent = {'primary_id': pid, 'node': node, 'seq': seq, 'is_head': True, 'weights': w, 'biases': b, 'other_inits': oth, 'non_init_inputs': non_init_inputs, 'outputs': outputs}
                    entries.append(ent)
                    seq += 1
            for pid, node in members:
                if pid == parent_name:
                    continue
                w,b,oth = classify_initializers_for_node(node, init_map)
                outputs = [o for o in getattr(node, "output", []) if o]
                ent = {'primary_id': pid, 'node': node, 'seq': seq, 'is_head': False, 'weights': w, 'biases': b, 'other_inits': oth, 'non_init_inputs': [], 'outputs': outputs}
                entries.append(ent)
                seq += 1
            export_plan[parent_name] = {'type': 'generic', 'entries': entries}
            for e in entries:
                if e['is_head']:
                    for in_name in e['non_init_inputs']:
                        if in_name and in_name not in all_requested_tensor_names:
                            all_requested_tensor_names.append(in_name)
                for o in e['outputs']:
                    if o and o not in all_requested_tensor_names:
                        all_requested_tensor_names.append(o)
            for e in entries:
                for w in e['weights']:
                    if w in init_map and w not in initializers_to_write:
                        initializers_to_write[w] = numpy_helper.to_array(init_map[w])
                for b in e['biases']:
                    if b in init_map and b not in initializers_to_write:
                        initializers_to_write[b] = numpy_helper.to_array(init_map[b])
        else:
            op_map = defaultdict(list)
            pid_map = defaultdict(list)
            for pid,node in members:
                op_map[node.op_type.lower()].append(node)
                pid_map[node.op_type.lower()].append((pid,node))
            entries = []
            seq = 1
            if 'reducemax' in pid_map:
                for pid,node in pid_map['reducemax']:
                    outs = [o for o in getattr(node, "output", []) if o]
                    ins = [i for i in getattr(node, "input", []) if i]
                    entries.append({'opname':'ReduceMax','primary_id':pid,'node':node,'seq':seq,'inputs':ins,'outputs':outs,'params':[]})
                    seq+=1
                    for i in ins:
                        if i and i not in all_requested_tensor_names:
                            all_requested_tensor_names.append(i)
                    for o in outs:
                        if o and o not in all_requested_tensor_names:
                            all_requested_tensor_names.append(o)
            if 'sub' in pid_map:
                for pid,node in pid_map['sub']:
                    ins = [i for i in getattr(node, "input", []) if i]
                    outs = [o for o in getattr(node, "output", []) if o]
                    entries.append({'opname':'Sub','primary_id':pid,'node':node,'seq':seq,'inputs':ins,'outputs':outs,'params':[]})
                    seq+=1
                    for i in ins:
                        if i and i not in all_requested_tensor_names:
                            all_requested_tensor_names.append(i)
                    for o in outs:
                        if o and o not in all_requested_tensor_names:
                            all_requested_tensor_names.append(o)
            if 'clip' in pid_map:
                for pid,node in pid_map['clip']:
                    outs = [o for o in getattr(node, "output", []) if o]
                    minv,maxv = extract_clip_params(node, init_map)
                    params = []
                    if minv is not None or maxv is not None:
                        params.append(('clip_minmax',(minv,maxv)))
                    entries.append({'opname':'Clip','primary_id':pid,'node':node,'seq':seq,'inputs':[],'outputs':outs,'params':params})
                    seq+=1
                    for o in outs:
                        if o and o not in all_requested_tensor_names:
                            all_requested_tensor_names.append(o)
            if 'add' in pid_map:
                for pid,node in pid_map['add']:
                    outs = [o for o in getattr(node,"output",[]) if o]
                    ws,bs,oth = classify_initializers_for_node(node, init_map)
                    params = []
                    for nm in ws+bs:
                        if nm in init_map:
                            params.append(('init',nm))
                    entries.append({'opname':'Add','primary_id':pid,'node':node,'seq':seq,'inputs':[],'outputs':outs,'params':params})
                    seq+=1
                    for o in outs:
                        if o and o not in all_requested_tensor_names:
                            all_requested_tensor_names.append(o)
                    for tag,nm in params:
                        if nm in init_map and nm not in initializers_to_write:
                            initializers_to_write[nm] = numpy_helper.to_array(init_map[nm])
            if 'gather' in pid_map:
                for pid,node in pid_map['gather']:
                    outs = [o for o in getattr(node,"output",[]) if o]
                    table = extract_gather_table(node, init_map)
                    params=[]
                    if table is not None:
                        tab_name = None
                        for iname in getattr(node,'input',[]):
                            if iname in init_map:
                                tab_name = iname
                                break
                        if tab_name:
                            params.append(('init',tab_name))
                            if tab_name not in initializers_to_write:
                                initializers_to_write[tab_name] = numpy_helper.to_array(init_map[tab_name])
                        else:
                            params.append(('table_array', table))
                    entries.append({'opname':'Gather','primary_id':pid,'node':node,'seq':seq,'inputs':[],'outputs':outs,'params':params})
                    seq+=1
                    for o in outs:
                        if o and o not in all_requested_tensor_names:
                            all_requested_tensor_names.append(o)
            export_plan[parent_name] = {'type':'softmax','entries':entries}

    runtime_results = {}
    tmpdir = None
    sess = None
    if len(all_requested_tensor_names) > 0:
        if not HAS_ONNXRUNTIME:
            print("ERROR: onnxruntime is required for extracting intermediate tensors. Install onnxruntime.")
            sys.exit(1)
        aug = add_tensor_outputs_to_model(model, all_requested_tensor_names)
        tmpdir = tempfile.mkdtemp(prefix="resgen_v8_")
        tmp_model_path = os.path.join(tmpdir, "aug.onnx")
        onnx.save(aug, tmp_model_path)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        sess = ort.InferenceSession(tmp_model_path, sess_options=so)
        feed = build_input_feed(model, args.fix_input, args.input_shape_list, verbose=args.verbose)
        if args.save_input:
            try:
                save_generated_inputs_to_txt(model, feed, args.save_input, numeric_format=args.numeric_format, verbose=args.verbose)
            except Exception as e:
                shutil.rmtree(tmpdir, ignore_errors=True)
                print("[ERROR] Failed to save generated input(s):", e)
                sys.exit(1)
        try:
            results = sess.run(all_requested_tensor_names, feed)
        except Exception as e:
            shutil.rmtree(tmpdir, ignore_errors=True)
            print("[ERROR] Inference failed:", e)
            sys.exit(1)
        for name, arr in zip(all_requested_tensor_names, results):
            runtime_results[name] = np.array(arr)

    out_dir = args.out_dir or "./onnx_export_out"
    txt_dir = os.path.join(out_dir, 'txt')
    hex_dir = os.path.join(out_dir, 'hex')
    ensure_dir(txt_dir)
    ensure_dir(hex_dir)

    written_files = []
    written_set = set()

    # Write TXT files (one-per-line floats/ints)
    for parent_name, plan in export_plan.items():
        parent_safe = safe_name(parent_name)
        if plan['type'] == 'generic':
            for entry in plan['entries']:
                seq = entry['seq']
                if entry['is_head']:
                    for ii, in_name in enumerate(entry['non_init_inputs']):
                        if in_name in runtime_results:
                            fname = f"{parent_safe}_{seq}_input{ii+1}.txt"
                            fpath = os.path.join(txt_dir, fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[in_name], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (head input{ii+1})")
                    for i,w in enumerate(entry['weights']):
                        if w in initializers_to_write:
                            fname = f"{parent_safe}_{seq}_weight{'' if i==0 else i+1}.txt"
                            fpath = os.path.join(txt_dir, fname)
                            if fpath not in written_set:
                                write_array_to_txt(initializers_to_write[w], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (head weight)")
                    for i,b in enumerate(entry['biases']):
                        if b in initializers_to_write:
                            fname = f"{parent_safe}_{seq}_bias{'' if i==0 else i+1}.txt"
                            fpath = os.path.join(txt_dir, fname)
                            if fpath not in written_set:
                                write_array_to_txt(initializers_to_write[b], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (head bias)")
                    for oi,outn in enumerate(entry['outputs']):
                        if outn in runtime_results:
                            out_suffix = "output" if len(entry['outputs'])==1 else f"output{oi+1}"
                            fname = f"{parent_safe}_{seq}_{out_suffix}.txt"
                            fpath = os.path.join(txt_dir, fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (head output)")
                else:
                    tail = entry['primary_id'][len(parent_name):].lstrip('_') if entry['primary_id'].startswith(parent_name) else entry['primary_id']
                    tail_safe = safe_name(tail) if tail else "member"
                    for i,w in enumerate(entry['weights']):
                        if w in initializers_to_write:
                            fname = f"{parent_safe}_{tail_safe}_{entry['seq']}_weight.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(initializers_to_write[w], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (member weight)")
                    for i,b in enumerate(entry['biases']):
                        if b in initializers_to_write:
                            fname = f"{parent_safe}_{tail_safe}_{entry['seq']}_bias.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(initializers_to_write[b], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (member bias)")
                    for oi,outn in enumerate(entry['outputs']):
                        if outn in runtime_results:
                            out_suffix = "output" if len(entry['outputs'])==1 else f"output{oi+1}"
                            fname = f"{parent_safe}_{tail_safe}_{entry['seq']}_{out_suffix}.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (member output)")
        else:
            for ent in plan['entries']:
                opname = ent['opname']
                seq = ent['seq']
                pid = ent['primary_id']
                op_safe = opname
                if opname == 'ReduceMax':
                    for ii,in_name in enumerate(ent['inputs']):
                        if in_name in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_input{ii+1}.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[in_name], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (ReduceMax input{ii+1})")
                    for oi,outn in enumerate(ent['outputs']):
                        if outn in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_output{'' if len(ent['outputs'])==1 else oi+1}.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (ReduceMax output)")
                elif opname == 'Sub':
                    for ii,in_name in enumerate(ent['inputs']):
                        if in_name in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_input{ii+1}.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[in_name], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Sub input{ii+1})")
                    for oi,outn in enumerate(ent['outputs']):
                        if outn in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Sub output)")
                elif opname == 'Clip':
                    for pidx,p in enumerate(ent['params']):
                        tag, val = p
                        if tag == 'clip_minmax':
                            fname = f"{parent_safe}_{op_safe}_{seq}_param.txt"
                            fpath = os.path.join(txt_dir, fname)
                            if fpath not in written_set:
                                minv, maxv = val
                                with open(fpath,"w", encoding='utf-8') as ff:
                                    ff.write("" if minv is None else repr(float(minv))); ff.write("\n")
                                    ff.write("" if maxv is None else repr(float(maxv))); ff.write("\n")
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Clip param)")
                    for oi,outn in enumerate(ent['outputs']):
                        if outn in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Clip output)")
                elif opname == 'Add':
                    pidx = 1
                    for p in ent['params']:
                        if p[0] == 'init':
                            nm = p[1]
                            if nm in init_map:
                                arr = numpy_helper.to_array(init_map[nm])
                                fname = f"{parent_safe}_{op_safe}_{seq}_param{'' if pidx==1 else pidx}.txt"
                                fpath = os.path.join(txt_dir,fname)
                                if fpath not in written_set:
                                    write_array_to_txt(arr, fpath, numeric_format=args.numeric_format)
                                    written_files.append(fpath); written_set.add(fpath)
                                    if args.verbose: print(f"[WROTE] {fpath} (Add param)")
                                pidx += 1
                    for oi,outn in enumerate(ent['outputs']):
                        if outn in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Add output)")
                elif opname == 'Gather':
                    pidx = 1
                    for p in ent['params']:
                        if p[0] == 'init':
                            nm = p[1]
                            if nm in init_map:
                                arr = numpy_helper.to_array(init_map[nm])
                                fname = f"{parent_safe}_{op_safe}_{seq}_param{'' if pidx==1 else pidx}.txt"
                                fpath = os.path.join(txt_dir,fname)
                                if fpath not in written_set:
                                    write_array_to_txt(arr, fpath, numeric_format=args.numeric_format)
                                    written_files.append(fpath); written_set.add(fpath)
                                    if args.verbose: print(f"[WROTE] {fpath} (Gather param)")
                                pidx += 1
                        elif p[0] == 'table_array':
                            arr = p[1]
                            fname = f"{parent_safe}_{op_safe}_{seq}_param{'' if pidx==1 else pidx}.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(arr, fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Gather param-array)")
                                pidx += 1
                    for oi,outn in enumerate(ent['outputs']):
                        if outn in runtime_results:
                            fname = f"{parent_safe}_{op_safe}_{seq}_output.txt"
                            fpath = os.path.join(txt_dir,fname)
                            if fpath not in written_set:
                                write_array_to_txt(runtime_results[outn], fpath, numeric_format=args.numeric_format)
                                written_files.append(fpath); written_set.add(fpath)
                                if args.verbose: print(f"[WROTE] {fpath} (Gather output)")

    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)

    # Write initial TOMLs (sanitize filenames)
    for parent_name, info in selected_groups.items():
        parent_node = info['parent_node']
        if parent_node is None and re.match(r"(?i).+_softmax_\d+$", parent_name):
            parent_op_effective = "Softmax"
        else:
            parent_op_effective = parent_node.op_type if parent_node is not None else "Unknown"
        toml_qnp = {'name': parent_name, 'type': parent_op_effective}
        wrapper = {'quant_node_profile': toml_qnp}
        toml_out = toml.dumps(wrapper)
        toml_out = re.sub(r'\[\s+', '[', toml_out)
        toml_out = re.sub(r',\s*\]', ']', toml_out)
        toml_out = re.sub(r'\{\s+', '{', toml_out)
        toml_out = re.sub(r'\s+\}', '}', toml_out)
        toml_path = os.path.join(txt_dir, f"{sanitize(parent_name)}.toml")
        with open(toml_path, 'w', encoding='utf-8') as f:
            f.write(toml_out)
        if args.verbose:
            print(f"[WROTE] initial TOML -> {toml_path}")

    # Postprocess TOMLs
    temp_out = txt_dir + "_posttmp"
    if os.path.exists(temp_out):
        shutil.rmtree(temp_out)
    os.makedirs(temp_out, exist_ok=True)
    if args.verbose: print(f"[POST] copying files to temp dir (remove leading _ if any): {temp_out}")
    # copy and strip leading underscores
    for root, dirs, files in os.walk(txt_dir):
        rel_root = os.path.relpath(root, txt_dir)
        dst_subdir = os.path.join(temp_out, '' if rel_root == '.' else rel_root)
        os.makedirs(dst_subdir, exist_ok=True)
        for fn in files:
            src_path = os.path.join(root, fn)
            new_name = fn[1:] if fn.startswith('_') else fn
            dst_path = os.path.join(dst_subdir, new_name)
            shutil.copy2(src_path, dst_path)
    for fn in os.listdir(temp_out):
        fpath = os.path.join(temp_out, fn)
        if not os.path.isfile(fpath): continue
        if fn.lower().endswith('.toml'):
            if args.verbose: print(f"[POST] processing TOML {fpath}")
            try:
                update_toml_file_postprocess(fpath, temp_out, args.endianness, args.data_layout, verbose=args.verbose)
            except Exception as e:
                print(f"[ERROR] failed to update {fpath}: {e}")

    # overwrite txt_dir with processed files
    if args.verbose: print(f"[POST] writing processed files back to {txt_dir}")
    for root, dirs, files in os.walk(txt_dir):
        for fn in files:
            try:
                os.remove(os.path.join(root, fn))
            except Exception:
                pass
    for root, dirs, files in os.walk(temp_out):
        rel_root = os.path.relpath(root, temp_out)
        dst_subdir = os.path.join(txt_dir, '' if rel_root == '.' else rel_root)
        os.makedirs(dst_subdir, exist_ok=True)
        for fn in files:
            shutil.copy2(os.path.join(root, fn), os.path.join(dst_subdir, fn))
    try:
        shutil.rmtree(temp_out)
    except Exception:
        pass

    # Copy TOMLs to hex_dir and convert txt->hex
    for fn in sorted(os.listdir(txt_dir)):
        if fn.lower().endswith('.toml'):
            try:
                shutil.copy2(os.path.join(txt_dir, fn), os.path.join(hex_dir, fn))
            except Exception as e:
                if args.verbose:
                    print(f"[HEX COPY TOML] failed to copy {fn}: {e}")
    if args.verbose:
        print(f"[HEX] converting TXT -> HEX from {txt_dir} into {hex_dir}")
    convert_all_txts_to_hex(txt_dir, hex_dir, verbose=args.verbose)

    # If compare requested, run compare now (after generation)
    if args.compare_input_file:
        try:
            cmp_dir = args.out_dir
            out_csv, summ = do_compare(args.compare_input_file, cmp_dir, args.out_dir, verbose=args.verbose)
            print(f"[COMPARE DONE] CSV: {out_csv} summary: {summ}")
        except Exception as e:
            print(f"[COMPARE ERROR] {e}")

    print(f"[DONE] wrote {len(written_files)} txt files to {os.path.abspath(txt_dir)} and hex to {os.path.abspath(hex_dir)}")
    if args.verbose:
        for p in written_files:
            print("  ", p)

# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--input", "-i", required=False, help="Input ONNX model path (omit if only using --compare_input_file to compare existing outputs)")
    p.add_argument("--out_dir", "-o", default="./onnx_export_out", help="Output directory (will contain 'txt' and 'hex') or root for compare-only mode")
    p.add_argument("--list_types", action="store_true", help="Only list parent-group-level types and exit")
    p.add_argument("--types", type=str, help="Comma-separated list of parent op types to export (e.g. Gemm,Conv,Softmax) or 'all'")
    p.add_argument("--fix_input", type=str, help="Path to .npy/.npz/.txt to use as model input(s)")
    p.add_argument("--save_input", type=str, help="Save generated runtime input(s) to txt. Only valid when --fix_input is not set.")
    p.add_argument("--input_shape", type=str, help="Fallback input shape for first input, e.g. '1,3,224,224'")
    p.add_argument("--numeric_format", choices=["float","int"], default="float", help="Write TXT numeric format (one value per line). Default float.")
    p.add_argument("--data_layout", choices=["NCHW","NHWC"], default="NCHW", help="Data layout to record in TOML (affects downstream layout expectations).")
    p.add_argument("--endianness", choices=["little","big"], default="little", help="Memory endianness written into TOML")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--compare_input_file", type=str, help="Local txt or hex file to compare against files under --out_dir (txt/ subdir). If provided without --input, script runs compare-only mode (requires --out_dir).")
    args = p.parse_args()
    if args.input_shape:
        try:
            args.input_shape_list = [int(x) for x in args.input_shape.split(",") if x.strip()]
        except Exception:
            print("ERROR: --input_shape must be comma-separated ints, e.g. 1,3,224,224")
            sys.exit(1)
    else:
        args.input_shape_list = None
    if args.save_input and args.fix_input:
        print("ERROR: --save_input can only be used when --fix_input is not specified")
        sys.exit(1)
    args.out_dir = os.path.abspath(args.out_dir)
    if args.save_input:
        args.save_input = os.path.abspath(args.save_input)
    return args

if __name__ == "__main__":
    args = parse_args()
    run(args)
