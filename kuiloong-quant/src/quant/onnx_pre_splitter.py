# # #!/usr/bin/env python3
# # """
# # onnx_preproc_iter_split_full_with_matmul.py

# # Iterative preprocessor that:
# #  - measures single-node peak for all single-output nodes,
# #  - for Conv/Gemm/MatMul nodes that exceed limits (ELF and HEAP), tries div_scale=2,4,8,... up to max_div_scale
# #    by exporting a single slice (part) candidate (no concat) and measuring it,
# #  - additionally: for Relu nodes whose HEAP exceeds limit, tries pre-splitting the activation into parts
# #    (insert Split -> multiple Relu -> Concat) and measures single-part heap only,
# #  - records chosen div_scale per-node, then performs in-place replacements for all recorded nodes,
# #  - optionally saves all candidate ONNX files to <out_dir>/split_candidates_temp/ for inspection (controlled by --export_temp).
# # """
# # import argparse
# # import copy
# # import os
# # import re
# # import tempfile
# # import onnx
# # from onnx import helper, numpy_helper, TensorProto
# # import numpy as np

# # # try import your peak mem helper
# # try:
# #     from onnx_peak_mem_cal import peak_total_from_onnx
# # except Exception:
# #     peak_total_from_onnx = None

# # def safe_name(s: str) -> str:
# #     if not s:
# #         return "empty"
# #     return re.sub(r'[^0-9A-Za-z_.-]', '_', s)

# # def vprint(verbose, *a, **k):
# #     if verbose:
# #         print(*a, **k)

# # # -------------------- peak wrapper --------------------
# # def _measure_peak_bytes(candidate_path, **kwargs):
# #     """
# #     Returns (elf_bytes, heap_bytes) measured for candidate_path using peak_total_from_onnx.

# #     Expects peak_total_from_onnx to return a dict. Extracts:
# #       elf_bytes = res['elf']['elf_total_bytes']
# #       heap_bytes = res['heap']['heap_peak_scaled']

# #     Fallback: if both above are zero, tries raw_heap = res['heap']['raw_heap_bytes'] and returns (elf_bytes, raw_heap).
# #     Raises on unexpected return or missing fields.
# #     """
# #     if peak_total_from_onnx is None:
# #         raise RuntimeError("peak_total_from_onnx not available (onnx_peak_mem_cal import failed).")
# #     res = peak_total_from_onnx(candidate_path, **kwargs)
# #     if isinstance(res, dict):
# #         elf_bytes = int(res.get('elf', {}).get('elf_total_bytes', 0))
# #         heap_bytes = int(res.get('heap', {}).get('heap_peak_scaled', 0))

# #         if elf_bytes > 0 or heap_bytes > 0:
# #             return elf_bytes, heap_bytes

# #         raw_heap = int(res.get('heap', {}).get('raw_heap_bytes', 0))
# #         if raw_heap > 0:
# #             return elf_bytes, raw_heap

# #         raise ValueError("peak_total_from_onnx returned dict without usable fields (elf/heap/raw_heap)")
# #     raise TypeError(f"unexpected return type from peak_total_from_onnx: {type(res)}")

# # # -------------------- utils --------------------
# # def build_init_map(graph):
# #     return {init.name: init for init in graph.initializer}

# # def to_array(init):
# #     return numpy_helper.to_array(init)

# # def split_array_along_axis(arr, axis, parts):
# #     if arr.shape[axis] % parts != 0:
# #         raise ValueError(f"Cannot split axis {axis} of shape {arr.shape} into {parts} equal parts.")
# #     size = arr.shape[axis] // parts
# #     return [np.take(arr, indices=range(i*size, (i+1)*size), axis=axis) for i in range(parts)]

# # def remove_unused_initializers(graph, verbose=False):
# #     used = set()
# #     for node in graph.node:
# #         for inp in node.input:
# #             used.add(inp)
# #     for vi in graph.input:
# #         used.add(vi.name)
# #     new_inits = []
# #     removed = []
# #     for init in graph.initializer:
# #         if init.name in used:
# #             new_inits.append(init)
# #         else:
# #             removed.append(init.name)
# #     if removed and verbose:
# #         print("[clean] removed unused initializers:", removed)
# #     del graph.initializer[:]
# #     graph.initializer.extend(new_inits)

# # def name_is_used(graph, name):
# #     for node in graph.node:
# #         for inp in node.input:
# #             if inp == name:
# #                 return True
# #         for out in node.output:
# #             if out == name:
# #                 return True
# #     for vi in graph.input:
# #         if vi.name == name:
# #             return True
# #     for vi in graph.output:
# #         if vi.name == name:
# #             return True
# #     return False

# # def find_node_index_by_output(graph, out_name):
# #     for i, n in enumerate(graph.node):
# #         if out_name in list(n.output):
# #             return i
# #     return None

# # # -------------------- shape/value_info helpers --------------------
# # def get_vi_from_graph(name, graph):
# #     for vi in graph.input:
# #         if vi.name == name:
# #             return vi
# #     for vi in graph.output:
# #         if vi.name == name:
# #             return vi
# #     for vi in graph.value_info:
# #         if vi.name == name:
# #             return vi
# #     for init in graph.initializer:
# #         if init.name == name:
# #             return helper.make_tensor_value_info(name, init.data_type, list(init.dims) if init.dims else None)
# #     return None

# # def make_vi_from_graph(name, graph):
# #     vi = get_vi_from_graph(name, graph)
# #     if vi is None:
# #         return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
# #     if vi.type and vi.type.HasField("tensor_type"):
# #         t = vi.type.tensor_type
# #         elem_type = t.elem_type if t.elem_type else TensorProto.FLOAT
# #         shape = None
# #         if t.HasField("shape"):
# #             dims = []
# #             for d in t.shape.dim:
# #                 if d.HasField("dim_value"):
# #                     dims.append(int(d.dim_value))
# #                 else:
# #                     dims.append(None)
# #             shape = dims
# #         return helper.make_tensor_value_info(name, elem_type, shape)
# #     else:
# #         return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)

# # # -------------------- export single-node candidate --------------------
# # def export_single_node_candidate(model, node_idx, out_path, shape_overrides=None, verbose=False):
# #     """
# #     Export a minimal ONNX containing only the single node at node_idx,
# #     with graph.input/value_info taken from original graph where possible,
# #     and with only initializers used by that node.

# #     shape_overrides: dict mapping input_name -> new_shape_list (use to simulate a part)
# #     """
# #     graph = model.graph
# #     nodes = list(graph.node)
# #     node = nodes[node_idx]
# #     chosen = [node]

# #     internal = set()
# #     for n in chosen:
# #         internal.update(n.input)
# #         internal.update(n.output)
# #     initializers = [t for t in graph.initializer if t.name in internal]

# #     produced = set()
# #     for n in chosen:
# #         for out in n.output:
# #             produced.add(out)

# #     inputs = []
# #     seen = set()
# #     for n in chosen:
# #         for inp in n.input:
# #             if inp in produced:
# #                 continue
# #             if inp in seen:
# #                 continue
# #             seen.add(inp)
# #             vi = make_vi_from_graph(inp, graph)
# #             if shape_overrides and inp in shape_overrides:
# #                 # override shape if possible
# #                 new_shape = shape_overrides[inp]
# #                 vi = helper.make_tensor_value_info(inp, vi.type.tensor_type.elem_type if vi.type and vi.type.HasField("tensor_type") else TensorProto.FLOAT, new_shape)
# #             inputs.append(vi)

# #     final_outs = []
# #     for n in chosen:
# #         for out in n.output:
# #             final_outs.append(out)
# #     outputs = [make_vi_from_graph(name, graph) for name in final_outs]

# #     new_graph = helper.make_graph(
# #         nodes=chosen,
# #         name=(graph.name or "single_node") + f"_node{node_idx}",
# #         inputs=inputs,
# #         outputs=outputs,
# #         initializer=initializers
# #     )
# #     new_model = helper.make_model(new_graph, producer_name="single_node_candidate")
# #     onnx.save(new_model, out_path)
# #     if verbose:
# #         print(f"[export_single_node_candidate] wrote {out_path} (overrides={shape_overrides})")
# #     return True

# # # -------------------- export single-part candidate (only one slice, no concat) --------------------
# # def export_single_part_candidate(model, node_idx, op_type, div_scale, part_idx, out_candidate_path, verbose=False):
# #     """
# #     Export a candidate that contains only the single slice (part_idx) of node at node_idx.
# #     Only include the split initializer for that slice and necessary non-split initializers.
# #     Set graph.input/output/value_info using original graph where possible, and adjust output channel dim.
# #     """
# #     graph = model.graph
# #     nodes = list(graph.node)
# #     node = nodes[node_idx]
# #     if len(node.output) == 0:
# #         if verbose: print("[export_single_part_candidate] node has no outputs")
# #         return False
# #     orig_out = node.output[0]
# #     init_map = build_init_map(graph)

# #     new_node = copy.deepcopy(node)
# #     candidate_inits = []

# #     # handle Conv
# #     if op_type == "Conv":
# #         if len(node.input) < 2:
# #             if verbose: print("[export_single_part_candidate] Conv missing weight")
# #             return False
# #         W_name = node.input[1]
# #         if W_name not in init_map:
# #             if verbose: print(f"[export_single_part_candidate] weight {W_name} not initializer")
# #             return False
# #         W_arr = to_array(init_map[W_name])
# #         if W_arr.ndim not in (3,4):
# #             if verbose: print(f"[export_single_part_candidate] unexpected weight ndim {W_arr.ndim}")
# #             return False
# #         outC = W_arr.shape[0]
# #         if outC % div_scale != 0:
# #             if verbose: print(f"[export_single_part_candidate] outC {outC} not divisible by {div_scale}")
# #             return False
# #         W_part = split_array_along_axis(W_arr, axis=0, parts=div_scale)[part_idx]
# #         new_W_name = f"{W_name}_part{part_idx}_split{div_scale}"
# #         candidate_inits.append(numpy_helper.from_array(W_part.astype(W_arr.dtype), name=new_W_name))
# #         # replace weight input
# #         for i_in, nm in enumerate(new_node.input):
# #             if nm == W_name:
# #                 new_node.input[i_in] = new_W_name
# #         # bias if present
# #         bias_name = new_node.input[2] if len(new_node.input) >= 3 and new_node.input[2] else None
# #         if bias_name and bias_name in init_map:
# #             bias_arr = to_array(init_map[bias_name])
# #             bias_part = split_array_along_axis(bias_arr, axis=0, parts=div_scale)[part_idx]
# #             new_bias_name = f"{bias_name}_part{part_idx}_split{div_scale}"
# #             candidate_inits.append(numpy_helper.from_array(bias_part.astype(bias_arr.dtype), name=new_bias_name))
# #             for i_in, nm in enumerate(new_node.input):
# #                 if nm == bias_name:
# #                     new_node.input[i_in] = new_bias_name

# #     # handle Gemm
# #     elif op_type == "Gemm":
# #         if len(node.input) < 2:
# #             if verbose: print("[export_single_part_candidate] Gemm missing B")
# #             return False
# #         B_name = node.input[1]
# #         if B_name not in init_map:
# #             if verbose: print(f"[export_single_part_candidate] B {B_name} not initializer")
# #             return False
# #         B_arr = to_array(init_map[B_name])
# #         gemm_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
# #         transB = int(gemm_attrs.get('transB', 0))
# #         split_axis = 1 if transB == 0 else 0
# #         M = B_arr.shape[split_axis]
# #         if M % div_scale != 0:
# #             if verbose: print(f"[export_single_part_candidate] Gemm M {M} not divisible by {div_scale}")
# #             return False
# #         B_part = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)[part_idx]
# #         new_B_name = f"{B_name}_part{part_idx}_split{div_scale}"
# #         candidate_inits.append(numpy_helper.from_array(B_part.astype(B_arr.dtype), name=new_B_name))
# #         for i_in, nm in enumerate(new_node.input):
# #             if nm == B_name:
# #                 new_node.input[i_in] = new_B_name

# #     # handle MatMul (similar to Gemm but without attributes/bias)
# #     elif op_type == "MatMul":
# #         if len(node.input) < 2:
# #             if verbose: print("[export_single_part_candidate] MatMul missing B")
# #             return False
# #         B_name = node.input[1]
# #         if B_name not in init_map:
# #             if verbose: print(f"[export_single_part_candidate] B {B_name} not initializer")
# #             return False
# #         B_arr = to_array(init_map[B_name])
# #         if B_arr.ndim != 2:
# #             if verbose: print(f"[export_single_part_candidate] unexpected MatMul B ndim {B_arr.ndim}")
# #             return False
# #         # Try axis=1 first (most common: B.shape = (K, N), split N)
# #         split_axis = None
# #         if B_arr.shape[1] % div_scale == 0:
# #             split_axis = 1
# #         elif B_arr.shape[0] % div_scale == 0:
# #             split_axis = 0
# #         else:
# #             if verbose: print(f"[export_single_part_candidate] MatMul B shape {B_arr.shape} not divisible by {div_scale} on any axis")
# #             return False
# #         M = B_arr.shape[split_axis]
# #         if M % div_scale != 0:
# #             if verbose: print(f"[export_single_part_candidate] MatMul M {M} not divisible by {div_scale}")
# #             return False
# #         B_part = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)[part_idx]
# #         new_B_name = f"{B_name}_part{part_idx}_split{div_scale}"
# #         candidate_inits.append(numpy_helper.from_array(B_part.astype(B_arr.dtype), name=new_B_name))
# #         for i_in, nm in enumerate(new_node.input):
# #             if nm == B_name:
# #                 new_node.input[i_in] = new_B_name

# #     else:
# #         if verbose: print(f"[export_single_part_candidate] unsupported op_type {op_type}")
# #         return False

# #     # build candidate inputs (non-initializer inputs become graph inputs)
# #     init_names = {t.name for t in candidate_inits}
# #     candidate_inputs = []
# #     seen_inputs = set()
# #     for nm in new_node.input:
# #         if nm in init_names:
# #             continue
# #         if nm in seen_inputs:
# #             continue
# #         seen_inputs.add(nm)
# #         candidate_inputs.append(make_vi_from_graph(nm, graph))

# #     # build output vi: copy and adjust dims where possible
# #     out_vi = get_vi_from_graph(orig_out, graph)
# #     if out_vi is None:
# #         out_vi_new = helper.make_tensor_value_info(orig_out, TensorProto.FLOAT, None)
# #     else:
# #         # attempt to modify channel dims according to op_type/div_scale
# #         if out_vi.type and out_vi.type.HasField("tensor_type") and out_vi.type.tensor_type.HasField("shape"):
# #             dims = []
# #             tt = out_vi.type.tensor_type
# #             for d in tt.shape.dim:
# #                 if d.HasField("dim_value"):
# #                     dims.append(int(d.dim_value))
# #                 else:
# #                     dims.append(None)
# #             if op_type == "Conv" and len(dims) >= 2 and dims[1] is not None:
# #                 dims[1] = dims[1] // div_scale
# #             if op_type == "Gemm" and len(dims) >= 2 and dims[-1] is not None:
# #                 dims[-1] = dims[-1] // div_scale
# #             if op_type == "MatMul" and len(dims) >= 2 and dims[-1] is not None:
# #                 # assume we split output columns when possible (last dim)
# #                 dims[-1] = dims[-1] // div_scale
# #             out_vi_new = helper.make_tensor_value_info(orig_out, tt.elem_type if tt.elem_type else TensorProto.FLOAT, dims)
# #         else:
# #             out_vi_new = helper.make_tensor_value_info(orig_out, TensorProto.FLOAT, None)

# #     # Build graph and save
# #     new_graph = helper.make_graph(
# #         nodes=[new_node],
# #         name=(graph.name or "candidate") + f"_{orig_out}_part{part_idx}_split{div_scale}",
# #         inputs=candidate_inputs,
# #         outputs=[out_vi_new],
# #         initializer=candidate_inits
# #     )
# #     new_model = helper.make_model(new_graph, producer_name="candidate_generator")
# #     onnx.save(new_model, out_candidate_path)
# #     if verbose:
# #         print(f"[export_single_part_candidate] wrote {out_candidate_path}")
# #     return True

# # # -------------------- measure helper for split-part (returns tuple elf,heap) --------------------
# # def measure_split_candidate_singlepart(original_model, node_idx, op_type, div_scale, part_idx, candidates_dir, verbose=False):
# #     node = original_model.graph.node[node_idx]
# #     node_output = node.output[0]
# #     safe = safe_name(node_output)
# #     fname = f"{safe}__part{part_idx}__split{div_scale}.onnx"
# #     out_candidate = os.path.join(candidates_dir, fname)
# #     ok = export_single_part_candidate(original_model, node_idx, op_type, div_scale, part_idx, out_candidate, verbose=verbose)
# #     if not ok:
# #         raise RuntimeError("export_single_part_candidate failed")
# #     # measure -> returns tuple (elf, heap) with given measurement parameters
# #     elf_b, heap_b = _measure_peak_bytes(
# #         out_candidate,
# #         verbose=verbose,
# #         heap_scale_factor=1.0,
# #         act_pad=16,
# #         base_ins_size=0,
# #         a_bits=8,
# #         w_bits=8,
# #         b_bits=8,
# #         weight_pad=16
# #     )
# #     return elf_b, heap_b

# # # -------------------- Relu-specific candidate measurement --------------------
# # def measure_relu_candidate_singlepart(original_model, node_idx, div_scale, part_idx, candidates_dir, axis, verbose=False):
# #     """
# #     For Relu nodes: export a single-node candidate with the Relu input shape overridden
# #     so that the axis dimension is reduced to orig_dim // div_scale, then measure heap.
# #     Returns (elf, heap).
# #     """
# #     graph = original_model.graph
# #     node = graph.node[node_idx]
# #     if node.op_type != "Relu":
# #         raise RuntimeError("measure_relu_candidate_singlepart expects a Relu node")
# #     in_name = node.input[0]
# #     # get original vi shape
# #     vi = get_vi_from_graph(in_name, graph)
# #     if vi is None or not (vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape")):
# #         raise RuntimeError("Cannot determine input shape for Relu; aborting Relu split attempt")
# #     dims = []
# #     tt = vi.type.tensor_type
# #     for d in tt.shape.dim:
# #         if d.HasField("dim_value"):
# #             dims.append(int(d.dim_value))
# #         else:
# #             dims.append(None)
# #     if axis < 0:
# #         axis = len(dims) + axis
# #     if axis < 0 or axis >= len(dims):
# #         raise RuntimeError("Invalid axis for Relu splitting")
# #     orig_dim = dims[axis]
# #     if orig_dim is None or orig_dim % div_scale != 0:
# #         raise RuntimeError("Cannot evenly split along axis with given div_scale")

# #     # build override shape for this input: divide axis by div_scale
# #     new_dims = list(dims)
# #     new_dims[axis] = orig_dim // div_scale

# #     safe_out = safe_name(node.output[0])
# #     fname = f"{safe_out}__relu_part{part_idx}__split{div_scale}.onnx"
# #     out_candidate = os.path.join(candidates_dir, fname)

# #     ok = export_single_node_candidate(original_model, node_idx, out_candidate, shape_overrides={in_name: new_dims}, verbose=verbose)
# #     if not ok:
# #         raise RuntimeError("export_single_node_candidate (relu override) failed")

# #     elf_b, heap_b = _measure_peak_bytes(
# #         out_candidate,
# #         verbose=verbose,
# #         heap_scale_factor=1.0,
# #         act_pad=16,
# #         base_ins_size=0,
# #         a_bits=8,
# #         w_bits=8,
# #         b_bits=8,
# #         weight_pad=16
# #     )
# #     return elf_b, heap_b

# # # -------------------- replacement functions --------------------
# # def replace_conv_node_with_split_by_output(model, node_output, div_scale, verbose=False):
# #     graph = model.graph
# #     init_map = build_init_map(graph)
# #     idx = find_node_index_by_output(graph, node_output)
# #     if idx is None:
# #         vprint(verbose, f"[replace_conv] cannot find node producing {node_output}")
# #         return False
# #     node = graph.node[idx]
# #     if node.op_type != "Conv":
# #         vprint(verbose, f"[replace_conv] node producing {node_output} is not Conv")
# #         return False
# #     if len(node.input) < 2:
# #         vprint(verbose, f"[replace_conv] Conv node has no weight input")
# #         return False
# #     W_name = node.input[1]
# #     if W_name not in init_map:
# #         vprint(verbose, f"[replace_conv] initializer {W_name} not found")
# #         return False
# #     W_arr = to_array(init_map[W_name])
# #     if W_arr.ndim not in (3,4):
# #         vprint(verbose, f"[replace_conv] unsupported weight ndim {W_arr.ndim}")
# #         return False
# #     outC = W_arr.shape[0]
# #     if outC % div_scale != 0:
# #         vprint(verbose, f"[replace_conv] outC {outC} not divisible by {div_scale}")
# #         return False
# #     bias_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
# #     bias_arr = None
# #     if bias_name and bias_name in init_map:
# #         bias_arr = to_array(init_map[bias_name])
# #     W_parts = split_array_along_axis(W_arr, axis=0, parts=div_scale)

# #     new_nodes = []
# #     part_outputs = []
# #     for p in range(div_scale):
# #         new_W_name = f"{W_name}_split{p}"
# #         graph.initializer.append(numpy_helper.from_array(W_parts[p].astype(W_arr.dtype), name=new_W_name))
# #         new_bias_name = None
# #         if bias_arr is not None:
# #             bias_parts = split_array_along_axis(bias_arr, axis=0, parts=div_scale)
# #             new_bias_name = f"{bias_name}_split{p}"
# #             graph.initializer.append(numpy_helper.from_array(bias_parts[p].astype(bias_arr.dtype), name=new_bias_name))
# #         new_conv = copy.deepcopy(node)
# #         new_conv.name = (node.name or "Conv").rstrip("_") + f"_part{p}"
# #         for ii, nm in enumerate(list(new_conv.input)):
# #             if nm == W_name:
# #                 new_conv.input[ii] = new_W_name
# #             if bias_name and nm == bias_name:
# #                 new_conv.input[ii] = new_bias_name if new_bias_name is not None else nm
# #         out_base = node.output[0]
# #         part_out = f"{out_base}_part{p}"
# #         new_conv.output[0] = part_out
# #         new_nodes.append(new_conv)
# #         part_outputs.append(part_out)
# #     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
# #     # replace original node
# #     nodes = list(graph.node)
# #     new_node_list = []
# #     for i, n in enumerate(nodes):
# #         if i == idx:
# #             new_node_list.extend(new_nodes)
# #             new_node_list.append(concat_node)
# #         else:
# #             new_node_list.append(n)
# #     del graph.node[:]
# #     graph.node.extend(new_node_list)
# #     # remove original initializers if unused
# #     try:
# #         if W_name in [init.name for init in graph.initializer] and not name_is_used(graph, W_name):
# #             graph.initializer[:] = [t for t in graph.initializer if t.name != W_name]
# #         if bias_name and bias_name in [init.name for init in graph.initializer] and not name_is_used(graph, bias_name):
# #             graph.initializer[:] = [t for t in graph.initializer if t.name != bias_name]
# #     except Exception:
# #         pass
# #     vprint(verbose, f"[replace_conv] replaced {node_output} with {div_scale} parts")
# #     return True

# # def replace_gemm_node_with_split_by_output(model, node_output, div_scale, verbose=False):
# #     graph = model.graph
# #     init_map = build_init_map(graph)
# #     idx = find_node_index_by_output(graph, node_output)
# #     if idx is None:
# #         vprint(verbose, f"[replace_gemm] cannot find node producing {node_output}")
# #         return False
# #     node = graph.node[idx]
# #     if node.op_type != "Gemm":
# #         vprint(verbose, f"[replace_gemm] node producing {node_output} is not Gemm")
# #         return False
# #     if len(node.input) < 2:
# #         vprint(verbose, f"[replace_gemm] Gemm has no B input")
# #         return False
# #     B_name = node.input[1]
# #     if B_name not in init_map:
# #         vprint(verbose, f"[replace_gemm] initializer {B_name} not found")
# #         return False
# #     B_arr = to_array(init_map[B_name])
# #     gemm_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
# #     transB = int(gemm_attrs.get('transB', 0))
# #     split_axis = 1 if transB == 0 else 0
# #     M = B_arr.shape[split_axis]
# #     if M % div_scale != 0:
# #         vprint(verbose, f"[replace_gemm] M {M} not divisible by {div_scale}")
# #         return False
# #     B_parts = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)
# #     new_nodes = []
# #     part_outputs = []
# #     for p in range(div_scale):
# #         new_B_name = f"{B_name}_split{p}"
# #         graph.initializer.append(numpy_helper.from_array(B_parts[p].astype(B_arr.dtype), name=new_B_name))
# #         new_gemm = copy.deepcopy(node)
# #         new_gemm.name = (node.name or "Gemm").rstrip("_") + f"_part{p}"
# #         for ii, nm in enumerate(list(new_gemm.input)):
# #             if nm == B_name:
# #                 new_gemm.input[ii] = new_B_name
# #         out_base = node.output[0]
# #         part_out = f"{out_base}_part{p}"
# #         new_gemm.output[0] = part_out
# #         new_nodes.append(new_gemm)
# #         part_outputs.append(part_out)
# #     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
# #     nodes = list(graph.node)
# #     new_node_list = []
# #     for i, n in enumerate(nodes):
# #         if i == idx:
# #             new_node_list.extend(new_nodes)
# #             new_node_list.append(concat_node)
# #         else:
# #             new_node_list.append(n)
# #     del graph.node[:]
# #     graph.node.extend(new_node_list)
# #     try:
# #         if B_name in [init.name for init in graph.initializer] and not name_is_used(graph, B_name):
# #             graph.initializer[:] = [t for t in graph.initializer if t.name != B_name]
# #     except Exception:
# #         pass
# #     vprint(verbose, f"[replace_gemm] replaced {node_output} with {div_scale} parts")
# #     return True

# # def replace_matmul_node_with_split_by_output(model, node_output, div_scale, verbose=False):
# #     """
# #     Replace MatMul node by splitting its B initializer across an axis and concat outputs.
# #     Behavior mirrors replace_gemm (no bias handling).
# #     """
# #     graph = model.graph
# #     init_map = build_init_map(graph)
# #     idx = find_node_index_by_output(graph, node_output)
# #     if idx is None:
# #         vprint(verbose, f"[replace_matmul] cannot find node producing {node_output}")
# #         return False
# #     node = graph.node[idx]
# #     if node.op_type != "MatMul":
# #         vprint(verbose, f"[replace_matmul] node producing {node_output} is not MatMul")
# #         return False
# #     if len(node.input) < 2:
# #         vprint(verbose, f"[replace_matmul] MatMul has no B input")
# #         return False
# #     B_name = node.input[1]
# #     if B_name not in init_map:
# #         vprint(verbose, f"[replace_matmul] initializer {B_name} not found")
# #         return False
# #     B_arr = to_array(init_map[B_name])
# #     if B_arr.ndim != 2:
# #         vprint(verbose, f"[replace_matmul] unsupported B ndim {B_arr.ndim}")
# #         return False
# #     # choose split axis: prefer axis=1 (columns/output dim), otherwise axis=0 if divisible
# #     split_axis = None
# #     if B_arr.shape[1] % div_scale == 0:
# #         split_axis = 1
# #     elif B_arr.shape[0] % div_scale == 0:
# #         split_axis = 0
# #     else:
# #         vprint(verbose, f"[replace_matmul] B shape {B_arr.shape} not divisible by {div_scale}")
# #         return False
# #     M = B_arr.shape[split_axis]
# #     if M % div_scale != 0:
# #         vprint(verbose, f"[replace_matmul] M {M} not divisible by {div_scale}")
# #         return False
# #     B_parts = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)
# #     new_nodes = []
# #     part_outputs = []
# #     for p in range(div_scale):
# #         new_B_name = f"{B_name}_split{p}"
# #         graph.initializer.append(numpy_helper.from_array(B_parts[p].astype(B_arr.dtype), name=new_B_name))
# #         new_mm = copy.deepcopy(node)
# #         new_mm.name = (node.name or "MatMul").rstrip("_") + f"_part{p}"
# #         for ii, nm in enumerate(list(new_mm.input)):
# #             if nm == B_name:
# #                 new_mm.input[ii] = new_B_name
# #         out_base = node.output[0]
# #         part_out = f"{out_base}_part{p}"
# #         new_mm.output[0] = part_out
# #         new_nodes.append(new_mm)
# #         part_outputs.append(part_out)
# #     # concat along columns (axis=1) — mirrors Gemm/Conv behavior
# #     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
# #     nodes = list(graph.node)
# #     new_node_list = []
# #     for i, n in enumerate(nodes):
# #         if i == idx:
# #             new_node_list.extend(new_nodes)
# #             new_node_list.append(concat_node)
# #         else:
# #             new_node_list.append(n)
# #     del graph.node[:]
# #     graph.node.extend(new_node_list)
# #     try:
# #         if B_name in [init.name for init in graph.initializer] and not name_is_used(graph, B_name):
# #             graph.initializer[:] = [t for t in graph.initializer if t.name != B_name]
# #     except Exception:
# #         pass
# #     vprint(verbose, f"[replace_matmul] replaced {node_output} with {div_scale} parts (split_axis={split_axis})")
# #     return True

# # def replace_relu_node_with_split_by_output(model, node_output, div_scale, axis=1, verbose=False):
# #     """
# #     Replace a Relu node by: Split(input) -> Relu(part_i) -> Concat(parts) along axis.
# #     axis: integer axis to split/concat along (default channel axis=1 for NCHW).
# #     """
# #     graph = model.graph
# #     idx = find_node_index_by_output(graph, node_output)
# #     if idx is None:
# #         vprint(verbose, f"[replace_relu] cannot find node producing {node_output}")
# #         return False
# #     node = graph.node[idx]
# #     if node.op_type != "Relu":
# #         vprint(verbose, f"[replace_relu] node producing {node_output} is not Relu")
# #         return False
# #     if len(node.input) < 1:
# #         vprint(verbose, f"[replace_relu] Relu node missing input")
# #         return False
# #     in_name = node.input[0]
# #     out_name = node.output[0]

# #     # create split outputs
# #     split_outputs = [f"{in_name}_split_part{p}" for p in range(div_scale)]
# #     split_name = (node.name or "Split_relu") + "_split"
# #     split_node = helper.make_node("Split", inputs=[in_name], outputs=split_outputs, name=split_name, axis=axis)

# #     # create relu parts
# #     relu_nodes = []
# #     part_outputs = []
# #     for p in range(div_scale):
# #         part_out = f"{out_name}_part{p}"
# #         relu_node = helper.make_node("Relu", inputs=[split_outputs[p]], outputs=[part_out], name=(node.name or "Relu") + f"_part{p}")
# #         relu_nodes.append(relu_node)
# #         part_outputs.append(part_out)

# #     # concat back
# #     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[out_name], axis=axis, name=(node.name or "Concat") + "_recombine")

# #     # replace original node with split + relus + concat
# #     nodes = list(graph.node)
# #     new_node_list = []
# #     for i, n in enumerate(nodes):
# #         if i == idx:
# #             new_node_list.append(split_node)
# #             new_node_list.extend(relu_nodes)
# #             new_node_list.append(concat_node)
# #         else:
# #             new_node_list.append(n)
# #     del graph.node[:]
# #     graph.node.extend(new_node_list)
# #     vprint(verbose, f"[replace_relu] replaced {node_output} with {div_scale} parts (axis={axis})")
# #     return True

# # # -------------------- main processing --------------------
# # def process_model(input_path, output_path, peak_mem_elf_mb=1.0, peak_mem_heap_mb=1.0, max_div_scale=64, verbose=False, heap_scale_factor=1.05, export_temp=False):
# #     model = onnx.load(input_path)
# #     graph = model.graph
# #     peak_mem_elf_bytes = int(peak_mem_elf_mb * 1024.0 * 1024.0) if peak_mem_elf_mb and peak_mem_elf_mb > 0 else 0
# #     peak_mem_heap_bytes = int(peak_mem_heap_mb * 1024.0 * 1024.0) if peak_mem_heap_mb and peak_mem_heap_mb > 0 else 0

# #     out_dir = os.path.dirname(output_path) or "."

# #     tmpdir_obj = None
# #     if export_temp:
# #         candidates_dir = os.path.join(out_dir, "split_candidates_temp")
# #         os.makedirs(candidates_dir, exist_ok=True)
# #         # show path only if export_temp is enabled (user wanted persistent folder)
# #         vprint(verbose, f"Candidates written to: {candidates_dir}")
# #     else:
# #         # use temporary directory (auto-deleted at end). Do NOT print its path to avoid exposing it to user.
# #         tmpdir_obj = tempfile.TemporaryDirectory()
# #         candidates_dir = tmpdir_obj.name
# #         if verbose:
# #             # short informative message, but avoid printing the actual path (keeps it hidden)
# #             print("[info] Candidates will be generated in a temporary directory and removed after processing (export_temp disabled).")

# #     nodes = list(graph.node)
# #     nodes_to_split = {}  # node_output -> (op_type, div_scale, orig_node_idx)

# #     vprint(verbose, f"Scanning {len(nodes)} nodes for single-output measurement...")

# #     for idx, node in enumerate(nodes):
# #         if len(node.output) != 1:
# #             vprint(verbose, f"skip node[{idx}] {node.op_type} (multi-output or no output)")
# #             continue
# #         node_output = node.output[0]
# #         safe = safe_name(node_output)
# #         # export & save single-node candidate
# #         single_fname = os.path.join(candidates_dir, f"node{idx}__{safe}.onnx")
# #         try:
# #             export_single_node_candidate(model, idx, single_fname, shape_overrides=None, verbose=verbose)
# #         except Exception as e:
# #             vprint(verbose, f"[warn] export single-node failed for idx {idx}: {e}")
# #             continue
# #         try:
# #             # measure -> returns (elf_b, heap_b)
# #             elf_b, heap_b = _measure_peak_bytes(
# #                 single_fname,
# #                 verbose=verbose,
# #                 heap_scale_factor=1.0,
# #                 act_pad=16,
# #                 base_ins_size=0,
# #                 a_bits=8,
# #                 w_bits=8,
# #                 b_bits=8,
# #                 weight_pad=16
# #             )
# #         except Exception as e:
# #             vprint(verbose, f"[warn] peak measurement failed for node idx {idx}: {e}")
# #             elf_b = peak_mem_elf_bytes + 1
# #             heap_b = peak_mem_heap_bytes + 1

# #         vprint(verbose, f"node[{idx}] {node.op_type} -> {node_output} measured elf={elf_b} bytes, heap={heap_b} bytes (limits elf={peak_mem_elf_bytes}, heap={peak_mem_heap_bytes})")

# #         # For Relu: we only look at heap and try pre-splitting if heap exceeds heap limit
# #         if node.op_type == "Relu":
# #             if heap_b <= peak_mem_heap_bytes:
# #                 continue  # OK
# #             # try splits for Relu: choose axis=1 if possible else last dim
# #             # need static shape info for input to attempt even splitting
# #             in_name = node.input[0] if node.input else None
# #             vi = get_vi_from_graph(in_name, graph) if in_name else None
# #             shape_dims = None
# #             if vi and vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
# #                 shape_dims = []
# #                 tt = vi.type.tensor_type
# #                 for d in tt.shape.dim:
# #                     if d.HasField("dim_value"):
# #                         shape_dims.append(int(d.dim_value))
# #                     else:
# #                         shape_dims.append(None)
# #             # choose axis
# #             if shape_dims and len(shape_dims) >= 2:
# #                 preferred_axis = 1
# #             elif shape_dims:
# #                 preferred_axis = len(shape_dims) - 1
# #             else:
# #                 preferred_axis = 1  # fallback, but will require shape info to attempt split

# #             chosen = None
# #             ds = 2
# #             while ds <= max_div_scale:
# #                 # check divisibility if shape known
# #                 try:
# #                     if not shape_dims or shape_dims[preferred_axis] is None or shape_dims[preferred_axis] % ds != 0:
# #                         vprint(verbose, f"  Relu split candidate ds={ds} skipped: axis dim unknown or not divisible.")
# #                         ds *= 2
# #                         continue
# #                 except Exception:
# #                     ds *= 2
# #                     continue
# #                 vprint(verbose, f"  testing Relu split {ds} for node_output {node_output} ...")
# #                 try:
# #                     elf_part, heap_part = measure_relu_candidate_singlepart(model, idx, ds, 0, candidates_dir, axis=preferred_axis, verbose=verbose)
# #                 except Exception as e:
# #                     vprint(verbose, f"    relu candidate measurement failed for ds={ds}: {e}")
# #                     elf_part = peak_mem_elf_bytes + 1
# #                     heap_part = peak_mem_heap_bytes + 1
# #                 vprint(verbose, f"    -> measured part elf={elf_part} bytes, heap={heap_part} bytes")
# #                 # acceptance: only heap matters for Relu
# #                 if heap_part <= peak_mem_heap_bytes:
# #                     chosen = ds
# #                     vprint(verbose, f"    -> chosen Relu div_scale {ds} for node {node_output}")
# #                     break
# #                 ds *= 2
# #             if chosen is None:
# #                 vprint(verbose, f"  could not find acceptable Relu div_scale up to {max_div_scale} for node {node_output}; skipping")
# #             else:
# #                 nodes_to_split[node_output] = (node.op_type, chosen, idx)
# #             continue  # processed Relu case (either chosen or skipped)

# #         # Non-Relu: need both elf and heap within limits to be OK
# #         if elf_b <= peak_mem_elf_bytes and heap_b <= peak_mem_heap_bytes:
# #             continue
# #         if node.op_type not in ("Conv", "Gemm", "MatMul"):
# #             vprint(verbose, f"exceeds limit but op {node.op_type} not splittable -> skipping")
# #             continue

# #         # iterative doubling search; measure only part_idx = 0 (typical)
# #         chosen = None
# #         ds = 2
# #         while ds <= max_div_scale:
# #             vprint(verbose, f"  testing split {ds} for node_output {node_output} ...")
# #             try:
# #                 elf_part, heap_part = measure_split_candidate_singlepart(model, idx, node.op_type, ds, 0, candidates_dir, verbose=verbose)
# #             except Exception as e:
# #                 vprint(verbose, f"    candidate measurement failed for ds={ds}: {e}")
# #                 elf_part = peak_mem_elf_bytes + 1
# #                 heap_part = peak_mem_heap_bytes + 1
# #             vprint(verbose, f"    -> measured part elf={elf_part} bytes, heap={heap_part} bytes")
# #             if elf_part <= peak_mem_elf_bytes and heap_part <= peak_mem_heap_bytes:
# #                 chosen = ds
# #                 vprint(verbose, f"    -> chosen div_scale {ds} for node {node_output}")
# #                 break
# #             ds *= 2
# #         if chosen is None:
# #             vprint(verbose, f"  could not find acceptable div_scale up to {max_div_scale} for node {node_output}; skipping")
# #         else:
# #             nodes_to_split[node_output] = (node.op_type, chosen, idx)

# #     if not nodes_to_split:
# #         vprint(verbose, "No nodes required splitting.")
# #         remove_unused_initializers(graph, verbose=verbose)
# #         try:
# #             inferred = onnx.shape_inference.infer_shapes(model)
# #             onnx.save(inferred, output_path)
# #             vprint(verbose, f"Wrote output with inferred shapes -> {output_path}")
# #         except Exception as e:
# #             vprint(verbose, f"[warn] shape inference failed ({e}); saving raw model")
# #             onnx.save(model, output_path)
# #             vprint(verbose, f"Wrote output raw -> {output_path}")
# #         if export_temp:
# #             vprint(verbose, f"Candidates left at: {candidates_dir}")
# #         else:
# #             if verbose:
# #                 print("[info] Temporary candidates were removed (export_temp disabled).")
# #         # cleanup temporary dir if used
# #         if tmpdir_obj is not None:
# #             tmpdir_obj.cleanup()
# #         return output_path

# #     vprint(verbose, f"Planned splits for {len(nodes_to_split)} nodes:")
# #     for o,(t,d,i) in nodes_to_split.items():
# #         vprint(verbose, f"  {o}: {t}, div_scale={d}, orig_idx={i}")

# #     # apply replacements on main model for each planned split (map by node output name)
# #     # iterate over items (order not critical)
# #     for node_output, (op_type, div_scale, orig_idx) in nodes_to_split.items():
# #         vprint(verbose, f"Applying replacement for {node_output} ({op_type}) with div_scale={div_scale}")
# #         if op_type == "Conv":
# #             ok = replace_conv_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
# #         elif op_type == "Gemm":
# #             ok = replace_gemm_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
# #         elif op_type == "MatMul":
# #             ok = replace_matmul_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
# #         elif op_type == "Relu":
# #             # choose axis same as measurement (prefer channel axis if available)
# #             node = model.graph.node[orig_idx]
# #             in_name = node.input[0] if node.input else None
# #             vi = get_vi_from_graph(in_name, model.graph) if in_name else None
# #             if vi and vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
# #                 shape_dims = []
# #                 tt = vi.type.tensor_type
# #                 for d in tt.shape.dim:
# #                     if d.HasField("dim_value"):
# #                         shape_dims.append(int(d.dim_value))
# #                     else:
# #                         shape_dims.append(None)
# #                 axis = 1 if len(shape_dims) >= 2 else (len(shape_dims)-1 if shape_dims else 1)
# #             else:
# #                 axis = 1
# #             ok = replace_relu_node_with_split_by_output(model, node_output, div_scale, axis=axis, verbose=verbose)
# #         else:
# #             ok = False
# #         if not ok:
# #             vprint(verbose, f"[warn] replacement failed for {node_output}")

# #     remove_unused_initializers(model.graph, verbose=verbose)
# #     try:
# #         inferred = onnx.shape_inference.infer_shapes(model)
# #         onnx.save(inferred, output_path)
# #         vprint(verbose, f"Wrote output with inferred shapes -> {output_path}")
# #     except Exception as e:
# #         vprint(verbose, f"[warn] shape inference failed ({e}); saving raw model")
# #         onnx.save(model, output_path)
# #         vprint(verbose, f"Wrote output raw -> {output_path}")

# #     if export_temp:
# #         vprint(verbose, f"Candidates left at: {candidates_dir}")
# #     else:
# #         if verbose:
# #             print("[info] Temporary candidates were removed (export_temp disabled).")

# #     # cleanup temporary dir if used
# #     if tmpdir_obj is not None:
# #         tmpdir_obj.cleanup()

# #     return output_path

# # # -------------------- CLI --------------------
# # def parse_args():
# #     p = argparse.ArgumentParser(description="Iterative splitting preprocessor (full) with MatMul/Relu pre-splitting support.")
# #     p.add_argument("-i", "--input", required=True, help="Input ONNX model")
# #     p.add_argument("-o", "--output", required=True, help="Output ONNX path")
# #     p.add_argument("--peak_mem_elf", type=float, default=1.0, help="ELF memory limit per chunk in MB")
# #     p.add_argument("--peak_mem_heap", type=float, default=1.0, help="HEAP memory limit per chunk in MB")
# #     p.add_argument("--max_div_scale", type=int, default=64, help="Maximum div_scale to try (powers of two)")
# #     p.add_argument("--verbose", action="store_true")
# #     p.add_argument("--export_temp", action="store_true", help="If set, candidate files are exported to <out_dir>/split_candidates_temp and kept. Default: disabled (use temporary dir and remove).")
# #     return p.parse_args()

# # if __name__ == "__main__":
# #     args = parse_args()
# #     if peak_total_from_onnx is None:
# #         print("Error: onnx_peak_mem_cal.peak_total_from_onnx not available.")
# #         raise SystemExit(1)
# #     out = process_model(args.input, args.output, peak_mem_elf_mb=args.peak_mem_elf, peak_mem_heap_mb=args.peak_mem_heap, max_div_scale=args.max_div_scale, verbose=args.verbose, export_temp=args.export_temp)
# #     print("Done. Wrote:", out)


# #!/usr/bin/env python3
# """
# onnx_preproc_iter_split_full_with_matmul.py

# Iterative preprocessor that:
#  - measures single-node peak for all single-output nodes,
#  - for Conv/Gemm/MatMul nodes that exceed limits (ELF and HEAP), tries div_scale=2,4,8,... up to max_div_scale
#    by exporting a single slice (part) candidate (no concat) and measuring it,
#  - additionally: for Relu nodes whose HEAP exceeds limit, tries pre-splitting the activation into parts
#    (insert Split -> multiple Relu -> Concat) and measures single-part heap only,
#  - records chosen div_scale per-node, then performs in-place replacements for all recorded nodes,
#  - optionally saves all candidate ONNX files to <out_dir>/split_candidates_temp/ for inspection (controlled by --export_temp).
# """
# import argparse
# import copy
# import os
# import re
# import tempfile
# import onnx
# from onnx import helper, numpy_helper, TensorProto
# import numpy as np

# # try import your peak mem helper
# try:
#     from onnx_peak_mem_cal import peak_total_from_onnx
# except Exception:
#     peak_total_from_onnx = None

# def safe_name(s: str) -> str:
#     if not s:
#         return "empty"
#     return re.sub(r'[^0-9A-Za-z_.-]', '_', s)

# def vprint(verbose, *a, **k):
#     if verbose:
#         print(*a, **k)

# # -------------------- peak wrapper --------------------
# def _measure_peak_bytes(candidate_path, **kwargs):
#     """
#     Returns (elf_bytes, heap_bytes) measured for candidate_path using peak_total_from_onnx.

#     Expects peak_total_from_onnx to return a dict. Extracts:
#       elf_bytes = res['elf']['elf_total_bytes']
#       heap_bytes = res['heap']['heap_peak_scaled']

#     Fallback: if both above are zero, tries raw_heap = res['heap']['raw_heap_bytes'] and returns (elf_bytes, raw_heap).
#     Raises on unexpected return or missing fields.
#     """
#     if peak_total_from_onnx is None:
#         raise RuntimeError("peak_total_from_onnx not available (onnx_peak_mem_cal import failed).")
#     res = peak_total_from_onnx(candidate_path, **kwargs)
#     if isinstance(res, dict):
#         elf_bytes = int(res.get('elf', {}).get('elf_total_bytes', 0))
#         heap_bytes = int(res.get('heap', {}).get('heap_peak_scaled', 0))

#         if elf_bytes > 0 or heap_bytes > 0:
#             return elf_bytes, heap_bytes

#         raw_heap = int(res.get('heap', {}).get('raw_heap_bytes', 0))
#         if raw_heap > 0:
#             return elf_bytes, raw_heap

#         raise ValueError("peak_total_from_onnx returned dict without usable fields (elf/heap/raw_heap)")
#     raise TypeError(f"unexpected return type from peak_total_from_onnx: {type(res)}")

# # -------------------- utils --------------------
# def build_init_map(graph):
#     return {init.name: init for init in graph.initializer}

# def to_array(init):
#     return numpy_helper.to_array(init)

# def split_array_along_axis(arr, axis, parts):
#     if arr.shape[axis] % parts != 0:
#         raise ValueError(f"Cannot split axis {axis} of shape {arr.shape} into {parts} equal parts.")
#     size = arr.shape[axis] // parts
#     return [np.take(arr, indices=range(i*size, (i+1)*size), axis=axis) for i in range(parts)]

# def remove_unused_initializers(graph, verbose=False):
#     used = set()
#     for node in graph.node:
#         for inp in node.input:
#             used.add(inp)
#     for vi in graph.input:
#         used.add(vi.name)
#     new_inits = []
#     removed = []
#     for init in graph.initializer:
#         if init.name in used:
#             new_inits.append(init)
#         else:
#             removed.append(init.name)
#     if removed and verbose:
#         print("[clean] removed unused initializers:", removed)
#     del graph.initializer[:]
#     graph.initializer.extend(new_inits)

# def name_is_used(graph, name):
#     for node in graph.node:
#         for inp in node.input:
#             if inp == name:
#                 return True
#         for out in node.output:
#             if out == name:
#                 return True
#     for vi in graph.input:
#         if vi.name == name:
#             return True
#     for vi in graph.output:
#         if vi.name == name:
#             return True
#     return False

# def find_node_index_by_output(graph, out_name):
#     for i, n in enumerate(graph.node):
#         if out_name in list(n.output):
#             return i
#     return None

# # -------------------- shape/value_info helpers --------------------
# def get_vi_from_graph(name, graph):
#     for vi in graph.input:
#         if vi.name == name:
#             return vi
#     for vi in graph.output:
#         if vi.name == name:
#             return vi
#     for vi in graph.value_info:
#         if vi.name == name:
#             return vi
#     for init in graph.initializer:
#         if init.name == name:
#             return helper.make_tensor_value_info(name, init.data_type, list(init.dims) if init.dims else None)
#     return None

# def make_vi_from_graph(name, graph):
#     vi = get_vi_from_graph(name, graph)
#     if vi is None:
#         return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
#     if vi.type and vi.type.HasField("tensor_type"):
#         t = vi.type.tensor_type
#         elem_type = t.elem_type if t.elem_type else TensorProto.FLOAT
#         shape = None
#         if t.HasField("shape"):
#             dims = []
#             for d in t.shape.dim:
#                 if d.HasField("dim_value"):
#                     dims.append(int(d.dim_value))
#                 else:
#                     dims.append(None)
#             shape = dims
#         return helper.make_tensor_value_info(name, elem_type, shape)
#     else:
#         return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)

# # -------------------- export single-node candidate --------------------
# def export_single_node_candidate(model, node_idx, out_path, shape_overrides=None, verbose=False):
#     """
#     Export a minimal ONNX containing only the single node at node_idx,
#     with graph.input/value_info taken from original graph where possible,
#     and with only initializers used by that node.

#     shape_overrides: dict mapping input_name -> new_shape_list (use to simulate a part)
#     """
#     graph = model.graph
#     nodes = list(graph.node)
#     node = nodes[node_idx]
#     chosen = [node]

#     internal = set()
#     for n in chosen:
#         internal.update(n.input)
#         internal.update(n.output)
#     initializers = [t for t in graph.initializer if t.name in internal]

#     produced = set()
#     for n in chosen:
#         for out in n.output:
#             produced.add(out)

#     inputs = []
#     seen = set()
#     for n in chosen:
#         for inp in n.input:
#             if inp in produced:
#                 continue
#             if inp in seen:
#                 continue
#             seen.add(inp)
#             vi = make_vi_from_graph(inp, graph)
#             if shape_overrides and inp in shape_overrides:
#                 # override shape if possible
#                 new_shape = shape_overrides[inp]
#                 vi = helper.make_tensor_value_info(inp, vi.type.tensor_type.elem_type if vi.type and vi.type.HasField("tensor_type") else TensorProto.FLOAT, new_shape)
#             inputs.append(vi)

#     final_outs = []
#     for n in chosen:
#         for out in n.output:
#             final_outs.append(out)
#     outputs = [make_vi_from_graph(name, graph) for name in final_outs]

#     new_graph = helper.make_graph(
#         nodes=chosen,
#         name=(graph.name or "single_node") + f"_node{node_idx}",
#         inputs=inputs,
#         outputs=outputs,
#         initializer=initializers
#     )
#     new_model = helper.make_model(new_graph, producer_name="single_node_candidate")
#     onnx.save(new_model, out_path)
#     if verbose:
#         print(f"[export_single_node_candidate] wrote {out_path} (overrides={shape_overrides})")
#     return True

# # -------------------- export single-part candidate (only one slice, no concat) --------------------
# def export_single_part_candidate(model, node_idx, op_type, div_scale, part_idx, out_candidate_path, verbose=False):
#     """
#     Export a candidate that contains only the single slice (part_idx) of node at node_idx.
#     Only include the split initializer for that slice and necessary non-split initializers.
#     Set graph.input/output/value_info using original graph where possible, and adjust output channel dim.
#     """
#     graph = model.graph
#     nodes = list(graph.node)
#     node = nodes[node_idx]
#     if len(node.output) == 0:
#         if verbose: print("[export_single_part_candidate] node has no outputs")
#         return False
#     orig_out = node.output[0]
#     init_map = build_init_map(graph)

#     new_node = copy.deepcopy(node)
#     candidate_inits = []

#     # handle Conv
#     if op_type == "Conv":
#         if len(node.input) < 2:
#             if verbose: print("[export_single_part_candidate] Conv missing weight")
#             return False
#         W_name = node.input[1]
#         if W_name not in init_map:
#             if verbose: print(f"[export_single_part_candidate] weight {W_name} not initializer")
#             return False
#         W_arr = to_array(init_map[W_name])
#         if W_arr.ndim not in (3,4):
#             if verbose: print(f"[export_single_part_candidate] unexpected weight ndim {W_arr.ndim}")
#             return False
#         outC = W_arr.shape[0]
#         if outC % div_scale != 0:
#             if verbose: print(f"[export_single_part_candidate] outC {outC} not divisible by {div_scale}")
#             return False
#         W_part = split_array_along_axis(W_arr, axis=0, parts=div_scale)[part_idx]
#         new_W_name = f"{W_name}_part{part_idx}_split{div_scale}"
#         candidate_inits.append(numpy_helper.from_array(W_part.astype(W_arr.dtype), name=new_W_name))
#         # replace weight input
#         for i_in, nm in enumerate(new_node.input):
#             if nm == W_name:
#                 new_node.input[i_in] = new_W_name
#         # bias if present
#         bias_name = new_node.input[2] if len(new_node.input) >= 3 and new_node.input[2] else None
#         if bias_name and bias_name in init_map:
#             bias_arr = to_array(init_map[bias_name])
#             bias_part = split_array_along_axis(bias_arr, axis=0, parts=div_scale)[part_idx]
#             new_bias_name = f"{bias_name}_part{part_idx}_split{div_scale}"
#             candidate_inits.append(numpy_helper.from_array(bias_part.astype(bias_arr.dtype), name=new_bias_name))
#             for i_in, nm in enumerate(new_node.input):
#                 if nm == bias_name:
#                     new_node.input[i_in] = new_bias_name

#     # handle Gemm
#     elif op_type == "Gemm":
#         if len(node.input) < 2:
#             if verbose: print("[export_single_part_candidate] Gemm missing B")
#             return False
#         B_name = node.input[1]
#         if B_name not in init_map:
#             if verbose: print(f"[export_single_part_candidate] B {B_name} not initializer")
#             return False
#         B_arr = to_array(init_map[B_name])
#         gemm_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
#         transB = int(gemm_attrs.get('transB', 0))
#         split_axis = 1 if transB == 0 else 0
#         M = B_arr.shape[split_axis]
#         if M % div_scale != 0:
#             if verbose: print(f"[export_single_part_candidate] Gemm M {M} not divisible by {div_scale}")
#             return False
#         B_part = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)[part_idx]
#         new_B_name = f"{B_name}_part{part_idx}_split{div_scale}"
#         candidate_inits.append(numpy_helper.from_array(B_part.astype(B_arr.dtype), name=new_B_name))
#         for i_in, nm in enumerate(new_node.input):
#             if nm == B_name:
#                 new_node.input[i_in] = new_B_name

#     # handle MatMul (similar to Gemm but without attributes/bias)
#     elif op_type == "MatMul":
#         if len(node.input) < 2:
#             if verbose: print("[export_single_part_candidate] MatMul missing B")
#             return False
#         B_name = node.input[1]
#         if B_name not in init_map:
#             if verbose: print(f"[export_single_part_candidate] B {B_name} not initializer")
#             return False
#         B_arr = to_array(init_map[B_name])
#         if B_arr.ndim != 2:
#             if verbose: print(f"[export_single_part_candidate] unexpected MatMul B ndim {B_arr.ndim}")
#             return False
#         # Try axis=1 first (most common: B.shape = (K, N), split N)
#         split_axis = None
#         if B_arr.shape[1] % div_scale == 0:
#             split_axis = 1
#         elif B_arr.shape[0] % div_scale == 0:
#             split_axis = 0
#         else:
#             if verbose: print(f"[export_single_part_candidate] MatMul B shape {B_arr.shape} not divisible by {div_scale} on any axis")
#             return False
#         M = B_arr.shape[split_axis]
#         if M % div_scale != 0:
#             if verbose: print(f"[export_single_part_candidate] MatMul M {M} not divisible by {div_scale}")
#             return False
#         B_part = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)[part_idx]
#         new_B_name = f"{B_name}_part{part_idx}_split{div_scale}"
#         candidate_inits.append(numpy_helper.from_array(B_part.astype(B_arr.dtype), name=new_B_name))
#         for i_in, nm in enumerate(new_node.input):
#             if nm == B_name:
#                 new_node.input[i_in] = new_B_name

#     else:
#         if verbose: print(f"[export_single_part_candidate] unsupported op_type {op_type}")
#         return False

#     # build candidate inputs (non-initializer inputs become graph inputs)
#     init_names = {t.name for t in candidate_inits}
#     candidate_inputs = []
#     seen_inputs = set()
#     for nm in new_node.input:
#         if nm in init_names:
#             continue
#         if nm in seen_inputs:
#             continue
#         seen_inputs.add(nm)
#         candidate_inputs.append(make_vi_from_graph(nm, graph))

#     # build output vi: copy and adjust dims where possible
#     out_vi = get_vi_from_graph(orig_out, graph)
#     if out_vi is None:
#         out_vi_new = helper.make_tensor_value_info(orig_out, TensorProto.FLOAT, None)
#     else:
#         # attempt to modify channel dims according to op_type/div_scale
#         if out_vi.type and out_vi.type.HasField("tensor_type") and out_vi.type.tensor_type.HasField("shape"):
#             dims = []
#             tt = out_vi.type.tensor_type
#             for d in tt.shape.dim:
#                 if d.HasField("dim_value"):
#                     dims.append(int(d.dim_value))
#                 else:
#                     dims.append(None)
#             if op_type == "Conv" and len(dims) >= 2 and dims[1] is not None:
#                 dims[1] = dims[1] // div_scale
#             if op_type == "Gemm" and len(dims) >= 2 and dims[-1] is not None:
#                 dims[-1] = dims[-1] // div_scale
#             if op_type == "MatMul" and len(dims) >= 2 and dims[-1] is not None:
#                 # assume we split output columns when possible (last dim)
#                 dims[-1] = dims[-1] // div_scale
#             out_vi_new = helper.make_tensor_value_info(orig_out, tt.elem_type if tt.elem_type else TensorProto.FLOAT, dims)
#         else:
#             out_vi_new = helper.make_tensor_value_info(orig_out, TensorProto.FLOAT, None)

#     # Build graph and save
#     new_graph = helper.make_graph(
#         nodes=[new_node],
#         name=(graph.name or "candidate") + f"_{orig_out}_part{part_idx}_split{div_scale}",
#         inputs=candidate_inputs,
#         outputs=[out_vi_new],
#         initializer=candidate_inits
#     )
#     new_model = helper.make_model(new_graph, producer_name="candidate_generator")
#     onnx.save(new_model, out_candidate_path)
#     if verbose:
#         print(f"[export_single_part_candidate] wrote {out_candidate_path}")
#     return True

# # -------------------- measure helper for split-part (returns tuple elf,heap) --------------------
# def measure_split_candidate_singlepart(original_model, node_idx, op_type, div_scale, part_idx, candidates_dir, verbose=False):
#     node = original_model.graph.node[node_idx]
#     node_output = node.output[0]
#     safe = safe_name(node_output)
#     fname = f"{safe}__part{part_idx}__split{div_scale}.onnx"
#     out_candidate = os.path.join(candidates_dir, fname)
#     ok = export_single_part_candidate(original_model, node_idx, op_type, div_scale, part_idx, out_candidate, verbose=verbose)
#     if not ok:
#         raise RuntimeError("export_single_part_candidate failed")
#     # measure -> returns tuple (elf, heap) with given measurement parameters
#     elf_b, heap_b = _measure_peak_bytes(
#         out_candidate,
#         verbose=verbose,
#         align=8,
#         heap_scale_factor=1.0,
#         base_ins_size=0,
#         ins_scale=0,
#     )
#     return elf_b, heap_b


# # -------------------- Relu-specific candidate measurement --------------------
# def measure_relu_candidate_singlepart(original_model, node_idx, div_scale, part_idx, candidates_dir, axis, verbose=False):
#     """
#     For Relu nodes: export a single-node candidate with the Relu input shape overridden
#     so that the axis dimension is reduced to orig_dim // div_scale, then measure heap.
#     Returns (elf, heap).
#     """
#     graph = original_model.graph
#     node = graph.node[node_idx]
#     if node.op_type != "Relu":
#         raise RuntimeError("measure_relu_candidate_singlepart expects a Relu node")
#     in_name = node.input[0]
#     # get original vi shape
#     vi = get_vi_from_graph(in_name, graph)
#     if vi is None or not (vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape")):
#         raise RuntimeError("Cannot determine input shape for Relu; aborting Relu split attempt")
#     dims = []
#     tt = vi.type.tensor_type
#     for d in tt.shape.dim:
#         if d.HasField("dim_value"):
#             dims.append(int(d.dim_value))
#         else:
#             dims.append(None)
#     if axis < 0:
#         axis = len(dims) + axis
#     if axis < 0 or axis >= len(dims):
#         raise RuntimeError("Invalid axis for Relu splitting")
#     orig_dim = dims[axis]
#     if orig_dim is None or orig_dim % div_scale != 0:
#         raise RuntimeError("Cannot evenly split along axis with given div_scale")

#     # build override shape for this input: divide axis by div_scale
#     new_dims = list(dims)
#     new_dims[axis] = orig_dim // div_scale

#     safe_out = safe_name(node.output[0])
#     fname = f"{safe_out}__relu_part{part_idx}__split{div_scale}.onnx"
#     out_candidate = os.path.join(candidates_dir, fname)

#     ok = export_single_node_candidate(original_model, node_idx, out_candidate, shape_overrides={in_name: new_dims}, verbose=verbose)
#     if not ok:
#         raise RuntimeError("export_single_node_candidate (relu override) failed")

#     # elf_b, heap_b = _measure_peak_bytes(
#     #     out_candidate,
#     #     verbose=verbose,
#     #     heap_scale_factor=1.0,
#     #     act_pad=16,
#     #     base_ins_size=0,
#     #     a_bits=8,
#     #     w_bits=8,
#     #     b_bits=8,
#     #     weight_pad=16
#     # )
#     # return elf_b, heap_b
#     elf_b, heap_b = _measure_peak_bytes(
#         out_candidate,
#         verbose=verbose,
#         align=8,
#         heap_scale_factor=1.0,
#         base_ins_size=0,
#         ins_scale=0,
#     )
#     return elf_b, heap_b

# # -------------------- replacement functions --------------------
# def replace_conv_node_with_split_by_output(model, node_output, div_scale, verbose=False):
#     graph = model.graph
#     init_map = build_init_map(graph)
#     idx = find_node_index_by_output(graph, node_output)
#     if idx is None:
#         vprint(verbose, f"[replace_conv] cannot find node producing {node_output}")
#         return False
#     node = graph.node[idx]
#     if node.op_type != "Conv":
#         vprint(verbose, f"[replace_conv] node producing {node_output} is not Conv")
#         return False
#     if len(node.input) < 2:
#         vprint(verbose, f"[replace_conv] Conv node has no weight input")
#         return False
#     W_name = node.input[1]
#     if W_name not in init_map:
#         vprint(verbose, f"[replace_conv] initializer {W_name} not found")
#         return False
#     W_arr = to_array(init_map[W_name])
#     if W_arr.ndim not in (3,4):
#         vprint(verbose, f"[replace_conv] unsupported weight ndim {W_arr.ndim}")
#         return False
#     outC = W_arr.shape[0]
#     if outC % div_scale != 0:
#         vprint(verbose, f"[replace_conv] outC {outC} not divisible by {div_scale}")
#         return False
#     bias_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
#     bias_arr = None
#     if bias_name and bias_name in init_map:
#         bias_arr = to_array(init_map[bias_name])
#     W_parts = split_array_along_axis(W_arr, axis=0, parts=div_scale)

#     new_nodes = []
#     part_outputs = []
#     for p in range(div_scale):
#         new_W_name = f"{W_name}_split{p}"
#         graph.initializer.append(numpy_helper.from_array(W_parts[p].astype(W_arr.dtype), name=new_W_name))
#         new_bias_name = None
#         if bias_arr is not None:
#             bias_parts = split_array_along_axis(bias_arr, axis=0, parts=div_scale)
#             new_bias_name = f"{bias_name}_split{p}"
#             graph.initializer.append(numpy_helper.from_array(bias_parts[p].astype(bias_arr.dtype), name=new_bias_name))
#         new_conv = copy.deepcopy(node)
#         new_conv.name = (node.name or "Conv").rstrip("_") + f"_part{p}"
#         for ii, nm in enumerate(list(new_conv.input)):
#             if nm == W_name:
#                 new_conv.input[ii] = new_W_name
#             if bias_name and nm == bias_name:
#                 new_conv.input[ii] = new_bias_name if new_bias_name is not None else nm
#         out_base = node.output[0]
#         part_out = f"{out_base}_part{p}"
#         new_conv.output[0] = part_out
#         new_nodes.append(new_conv)
#         part_outputs.append(part_out)
#     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
#     # replace original node
#     nodes = list(graph.node)
#     new_node_list = []
#     for i, n in enumerate(nodes):
#         if i == idx:
#             new_node_list.extend(new_nodes)
#             new_node_list.append(concat_node)
#         else:
#             new_node_list.append(n)
#     del graph.node[:]
#     graph.node.extend(new_node_list)
#     # remove original initializers if unused
#     try:
#         if W_name in [init.name for init in graph.initializer] and not name_is_used(graph, W_name):
#             graph.initializer[:] = [t for t in graph.initializer if t.name != W_name]
#         if bias_name and bias_name in [init.name for init in graph.initializer] and not name_is_used(graph, bias_name):
#             graph.initializer[:] = [t for t in graph.initializer if t.name != bias_name]
#     except Exception:
#         pass
#     vprint(verbose, f"[replace_conv] replaced {node_output} with {div_scale} parts")
#     return True

# def replace_gemm_node_with_split_by_output(model, node_output, div_scale, verbose=False):
#     graph = model.graph
#     init_map = build_init_map(graph)
#     idx = find_node_index_by_output(graph, node_output)
#     if idx is None:
#         vprint(verbose, f"[replace_gemm] cannot find node producing {node_output}")
#         return False
#     node = graph.node[idx]
#     if node.op_type != "Gemm":
#         vprint(verbose, f"[replace_gemm] node producing {node_output} is not Gemm")
#         return False
#     if len(node.input) < 2:
#         vprint(verbose, f"[replace_gemm] Gemm has no B input")
#         return False
#     B_name = node.input[1]
#     if B_name not in init_map:
#         vprint(verbose, f"[replace_gemm] initializer {B_name} not found")
#         return False
#     B_arr = to_array(init_map[B_name])
#     gemm_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
#     transB = int(gemm_attrs.get('transB', 0))
#     split_axis = 1 if transB == 0 else 0
#     M = B_arr.shape[split_axis]
#     if M % div_scale != 0:
#         vprint(verbose, f"[replace_gemm] M {M} not divisible by {div_scale}")
#         return False
#     B_parts = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)
#     new_nodes = []
#     part_outputs = []
#     for p in range(div_scale):
#         new_B_name = f"{B_name}_split{p}"
#         graph.initializer.append(numpy_helper.from_array(B_parts[p].astype(B_arr.dtype), name=new_B_name))
#         new_gemm = copy.deepcopy(node)
#         new_gemm.name = (node.name or "Gemm").rstrip("_") + f"_part{p}"
#         for ii, nm in enumerate(list(new_gemm.input)):
#             if nm == B_name:
#                 new_gemm.input[ii] = new_B_name
#         out_base = node.output[0]
#         part_out = f"{out_base}_part{p}"
#         new_gemm.output[0] = part_out
#         new_nodes.append(new_gemm)
#         part_outputs.append(part_out)
#     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
#     nodes = list(graph.node)
#     new_node_list = []
#     for i, n in enumerate(nodes):
#         if i == idx:
#             new_node_list.extend(new_nodes)
#             new_node_list.append(concat_node)
#         else:
#             new_node_list.append(n)
#     del graph.node[:]
#     graph.node.extend(new_node_list)
#     try:
#         if B_name in [init.name for init in graph.initializer] and not name_is_used(graph, B_name):
#             graph.initializer[:] = [t for t in graph.initializer if t.name != B_name]
#     except Exception:
#         pass
#     vprint(verbose, f"[replace_gemm] replaced {node_output} with {div_scale} parts")
#     return True

# def replace_matmul_node_with_split_by_output(model, node_output, div_scale, verbose=False):
#     """
#     Replace MatMul node by splitting its B initializer across an axis and concat outputs.
#     Behavior mirrors replace_gemm (no bias handling).
#     """
#     graph = model.graph
#     init_map = build_init_map(graph)
#     idx = find_node_index_by_output(graph, node_output)
#     if idx is None:
#         vprint(verbose, f"[replace_matmul] cannot find node producing {node_output}")
#         return False
#     node = graph.node[idx]
#     if node.op_type != "MatMul":
#         vprint(verbose, f"[replace_matmul] node producing {node_output} is not MatMul")
#         return False
#     if len(node.input) < 2:
#         vprint(verbose, f"[replace_matmul] MatMul has no B input")
#         return False
#     B_name = node.input[1]
#     if B_name not in init_map:
#         vprint(verbose, f"[replace_matmul] initializer {B_name} not found")
#         return False
#     B_arr = to_array(init_map[B_name])
#     if B_arr.ndim != 2:
#         vprint(verbose, f"[replace_matmul] unsupported B ndim {B_arr.ndim}")
#         return False
#     # choose split axis: prefer axis=1 (columns/output dim), otherwise axis=0 if divisible
#     split_axis = None
#     if B_arr.shape[1] % div_scale == 0:
#         split_axis = 1
#     elif B_arr.shape[0] % div_scale == 0:
#         split_axis = 0
#     else:
#         vprint(verbose, f"[replace_matmul] B shape {B_arr.shape} not divisible by {div_scale}")
#         return False
#     M = B_arr.shape[split_axis]
#     if M % div_scale != 0:
#         vprint(verbose, f"[replace_matmul] M {M} not divisible by {div_scale}")
#         return False
#     B_parts = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)
#     new_nodes = []
#     part_outputs = []
#     for p in range(div_scale):
#         new_B_name = f"{B_name}_split{p}"
#         graph.initializer.append(numpy_helper.from_array(B_parts[p].astype(B_arr.dtype), name=new_B_name))
#         new_mm = copy.deepcopy(node)
#         new_mm.name = (node.name or "MatMul").rstrip("_") + f"_part{p}"
#         for ii, nm in enumerate(list(new_mm.input)):
#             if nm == B_name:
#                 new_mm.input[ii] = new_B_name
#         out_base = node.output[0]
#         part_out = f"{out_base}_part{p}"
#         new_mm.output[0] = part_out
#         new_nodes.append(new_mm)
#         part_outputs.append(part_out)
#     # concat along columns (axis=1) — mirrors Gemm/Conv behavior
#     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
#     nodes = list(graph.node)
#     new_node_list = []
#     for i, n in enumerate(nodes):
#         if i == idx:
#             new_node_list.extend(new_nodes)
#             new_node_list.append(concat_node)
#         else:
#             new_node_list.append(n)
#     del graph.node[:]
#     graph.node.extend(new_node_list)
#     try:
#         if B_name in [init.name for init in graph.initializer] and not name_is_used(graph, B_name):
#             graph.initializer[:] = [t for t in graph.initializer if t.name != B_name]
#     except Exception:
#         pass
#     vprint(verbose, f"[replace_matmul] replaced {node_output} with {div_scale} parts (split_axis={split_axis})")
#     return True

# def replace_relu_node_with_split_by_output(model, node_output, div_scale, axis=1, verbose=False):
#     """
#     Replace a Relu node by: Split(input) -> Relu(part_i) -> Concat(parts) along axis.
#     axis: integer axis to split/concat along (default channel axis=1 for NCHW).
#     """
#     graph = model.graph
#     idx = find_node_index_by_output(graph, node_output)
#     if idx is None:
#         vprint(verbose, f"[replace_relu] cannot find node producing {node_output}")
#         return False
#     node = graph.node[idx]
#     if node.op_type != "Relu":
#         vprint(verbose, f"[replace_relu] node producing {node_output} is not Relu")
#         return False
#     if len(node.input) < 1:
#         vprint(verbose, f"[replace_relu] Relu node missing input")
#         return False
#     in_name = node.input[0]
#     out_name = node.output[0]

#     # create split outputs
#     split_outputs = [f"{in_name}_split_part{p}" for p in range(div_scale)]
#     split_name = (node.name or "Split_relu") + "_split"
#     split_node = helper.make_node("Split", inputs=[in_name], outputs=split_outputs, name=split_name, axis=axis)

#     # create relu parts
#     relu_nodes = []
#     part_outputs = []
#     for p in range(div_scale):
#         part_out = f"{out_name}_part{p}"
#         relu_node = helper.make_node("Relu", inputs=[split_outputs[p]], outputs=[part_out], name=(node.name or "Relu") + f"_part{p}")
#         relu_nodes.append(relu_node)
#         part_outputs.append(part_out)

#     # concat back
#     concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[out_name], axis=axis, name=(node.name or "Concat") + "_recombine")

#     # replace original node with split + relus + concat
#     nodes = list(graph.node)
#     new_node_list = []
#     for i, n in enumerate(nodes):
#         if i == idx:
#             new_node_list.append(split_node)
#             new_node_list.extend(relu_nodes)
#             new_node_list.append(concat_node)
#         else:
#             new_node_list.append(n)
#     del graph.node[:]
#     graph.node.extend(new_node_list)
#     vprint(verbose, f"[replace_relu] replaced {node_output} with {div_scale} parts (axis={axis})")
#     return True

# # -------------------- main processing --------------------
# def process_model(input_path, output_path, peak_mem_elf_mb=1.0, peak_mem_heap_mb=1.0, max_div_scale=64, verbose=False, heap_scale_factor=1.05, export_temp=False):
#     model = onnx.load(input_path)
#     graph = model.graph
#     peak_mem_elf_bytes = int(peak_mem_elf_mb * 1024.0 * 1024.0) if peak_mem_elf_mb and peak_mem_elf_mb > 0 else 0
#     peak_mem_heap_bytes = int(peak_mem_heap_mb * 1024.0 * 1024.0) if peak_mem_heap_mb and peak_mem_heap_mb > 0 else 0

#     out_dir = os.path.dirname(output_path) or "."

#     tmpdir_obj = None
#     if export_temp:
#         candidates_dir = os.path.join(out_dir, "split_candidates_temp")
#         os.makedirs(candidates_dir, exist_ok=True)
#         # show path only if export_temp is enabled (user wanted persistent folder)
#         vprint(verbose, f"Candidates written to: {candidates_dir}")
#     else:
#         # use temporary directory (auto-deleted at end). Do NOT print its path to avoid exposing it to user.
#         tmpdir_obj = tempfile.TemporaryDirectory()
#         candidates_dir = tmpdir_obj.name
#         if verbose:
#             # short informative message, but avoid printing the actual path (keeps it hidden)
#             print("[info] Candidates will be generated in a temporary directory and removed after processing (export_temp disabled).")

#     nodes = list(graph.node)
#     nodes_to_split = {}  # node_output -> (op_type, div_scale, orig_node_idx)

#     vprint(verbose, f"Scanning {len(nodes)} nodes for single-output measurement...")

#     for idx, node in enumerate(nodes):
#         if len(node.output) != 1:
#             vprint(verbose, f"skip node[{idx}] {node.op_type} (multi-output or no output)")
#             continue
#         node_output = node.output[0]
#         safe = safe_name(node_output)
#         # export & save single-node candidate
#         single_fname = os.path.join(candidates_dir, f"node{idx}__{safe}.onnx")
#         try:
#             export_single_node_candidate(model, idx, single_fname, shape_overrides=None, verbose=verbose)
#         except Exception as e:
#             vprint(verbose, f"[warn] export single-node failed for idx {idx}: {e}")
#             continue
#         try:
#             # # measure -> returns (elf_b, heap_b)
#             # elf_b, heap_b = _measure_peak_bytes(
#             #     single_fname,
#             #     verbose=verbose,
#             #     heap_scale_factor=1.0,
#             #     act_pad=16,
#             #     base_ins_size=0,
#             #     a_bits=8,
#             #     w_bits=8,
#             #     b_bits=8,
#             #     weight_pad=16
#             # )
#             elf_b, heap_b = _measure_peak_bytes(
#                 single_fname,
#                 verbose=verbose,
#                 align=8,
#                 heap_scale_factor=1.0,
#                 base_ins_size=0,
#                 ins_scale=0,
#             )

#         except Exception as e:
#             vprint(verbose, f"[warn] peak measurement failed for node idx {idx}: {e}")
#             elf_b = peak_mem_elf_bytes + 1
#             heap_b = peak_mem_heap_bytes + 1

#         vprint(verbose, f"node[{idx}] {node.op_type} -> {node_output} measured elf={elf_b} bytes, heap={heap_b} bytes (limits elf={peak_mem_elf_bytes}, heap={peak_mem_heap_bytes})")

#         # For Relu: we only look at heap and try pre-splitting if heap exceeds heap limit
#         if node.op_type == "Relu":
#             if heap_b <= peak_mem_heap_bytes:
#                 continue  # OK
#             # try splits for Relu: choose axis=1 if possible else last dim
#             # need static shape info for input to attempt even splitting
#             in_name = node.input[0] if node.input else None
#             vi = get_vi_from_graph(in_name, graph) if in_name else None
#             shape_dims = None
#             if vi and vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
#                 shape_dims = []
#                 tt = vi.type.tensor_type
#                 for d in tt.shape.dim:
#                     if d.HasField("dim_value"):
#                         shape_dims.append(int(d.dim_value))
#                     else:
#                         shape_dims.append(None)
#             # choose axis
#             if shape_dims and len(shape_dims) >= 2:
#                 preferred_axis = 1
#             elif shape_dims:
#                 preferred_axis = len(shape_dims) - 1
#             else:
#                 preferred_axis = 1  # fallback, but will require shape info to attempt split

#             chosen = None
#             ds = 2
#             while ds <= max_div_scale:
#                 # check divisibility if shape known
#                 try:
#                     if not shape_dims or shape_dims[preferred_axis] is None or shape_dims[preferred_axis] % ds != 0:
#                         vprint(verbose, f"  Relu split candidate ds={ds} skipped: axis dim unknown or not divisible.")
#                         ds *= 2
#                         continue
#                 except Exception:
#                     ds *= 2
#                     continue
#                 vprint(verbose, f"  testing Relu split {ds} for node_output {node_output} ...")
#                 try:
#                     elf_part, heap_part = measure_relu_candidate_singlepart(model, idx, ds, 0, candidates_dir, axis=preferred_axis, verbose=verbose)
#                 except Exception as e:
#                     vprint(verbose, f"    relu candidate measurement failed for ds={ds}: {e}")
#                     elf_part = peak_mem_elf_bytes + 1
#                     heap_part = peak_mem_heap_bytes + 1
#                 vprint(verbose, f"    -> measured part elf={elf_part} bytes, heap={heap_part} bytes")
#                 # acceptance: only heap matters for Relu
#                 if heap_part <= peak_mem_heap_bytes:
#                     chosen = ds
#                     vprint(verbose, f"    -> chosen Relu div_scale {ds} for node {node_output}")
#                     break
#                 ds *= 2
#             if chosen is None:
#                 vprint(verbose, f"  could not find acceptable Relu div_scale up to {max_div_scale} for node {node_output}; skipping")
#             else:
#                 nodes_to_split[node_output] = (node.op_type, chosen, idx)
#             continue  # processed Relu case (either chosen or skipped)

#         # Non-Relu: need both elf and heap within limits to be OK
#         if elf_b <= peak_mem_elf_bytes and heap_b <= peak_mem_heap_bytes:
#             continue
#         if node.op_type not in ("Conv", "Gemm", "MatMul"):
#             vprint(verbose, f"exceeds limit but op {node.op_type} not splittable -> skipping")
#             continue

#         # iterative doubling search; measure only part_idx = 0 (typical)
#         chosen = None
#         ds = 2
#         while ds <= max_div_scale:
#             vprint(verbose, f"  testing split {ds} for node_output {node_output} ...")
#             try:
#                 elf_part, heap_part = measure_split_candidate_singlepart(model, idx, node.op_type, ds, 0, candidates_dir, verbose=verbose)
#             except Exception as e:
#                 vprint(verbose, f"    candidate measurement failed for ds={ds}: {e}")
#                 elf_part = peak_mem_elf_bytes + 1
#                 heap_part = peak_mem_heap_bytes + 1
#             vprint(verbose, f"    -> measured part elf={elf_part} bytes, heap={heap_part} bytes")
#             if elf_part <= peak_mem_elf_bytes and heap_part <= peak_mem_heap_bytes:
#                 chosen = ds
#                 vprint(verbose, f"    -> chosen div_scale {ds} for node {node_output}")
#                 break
#             ds *= 2
#         if chosen is None:
#             vprint(verbose, f"  could not find acceptable div_scale up to {max_div_scale} for node {node_output}; skipping")
#         else:
#             nodes_to_split[node_output] = (node.op_type, chosen, idx)

#     if not nodes_to_split:
#         vprint(verbose, "No nodes required splitting.")
#         remove_unused_initializers(graph, verbose=verbose)
#         try:
#             inferred = onnx.shape_inference.infer_shapes(model)
#             onnx.save(inferred, output_path)
#             vprint(verbose, f"Wrote output with inferred shapes -> {output_path}")
#         except Exception as e:
#             vprint(verbose, f"[warn] shape inference failed ({e}); saving raw model")
#             onnx.save(model, output_path)
#             vprint(verbose, f"Wrote output raw -> {output_path}")
#         if export_temp:
#             vprint(verbose, f"Candidates left at: {candidates_dir}")
#         else:
#             if verbose:
#                 print("[info] Temporary candidates were removed (export_temp disabled).")
#         # cleanup temporary dir if used
#         if tmpdir_obj is not None:
#             tmpdir_obj.cleanup()
#         return output_path

#     vprint(verbose, f"Planned splits for {len(nodes_to_split)} nodes:")
#     for o,(t,d,i) in nodes_to_split.items():
#         vprint(verbose, f"  {o}: {t}, div_scale={d}, orig_idx={i}")

#     # apply replacements on main model for each planned split (map by node output name)
#     # iterate over items (order not critical)
#     for node_output, (op_type, div_scale, orig_idx) in nodes_to_split.items():
#         vprint(verbose, f"Applying replacement for {node_output} ({op_type}) with div_scale={div_scale}")
#         if op_type == "Conv":
#             ok = replace_conv_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
#         elif op_type == "Gemm":
#             ok = replace_gemm_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
#         elif op_type == "MatMul":
#             ok = replace_matmul_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
#         elif op_type == "Relu":
#             # choose axis same as measurement (prefer channel axis if available)
#             node = model.graph.node[orig_idx]
#             in_name = node.input[0] if node.input else None
#             vi = get_vi_from_graph(in_name, model.graph) if in_name else None
#             if vi and vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
#                 shape_dims = []
#                 tt = vi.type.tensor_type
#                 for d in tt.shape.dim:
#                     if d.HasField("dim_value"):
#                         shape_dims.append(int(d.dim_value))
#                     else:
#                         shape_dims.append(None)
#                 axis = 1 if len(shape_dims) >= 2 else (len(shape_dims)-1 if shape_dims else 1)
#             else:
#                 axis = 1
#             ok = replace_relu_node_with_split_by_output(model, node_output, div_scale, axis=axis, verbose=verbose)
#         else:
#             ok = False
#         if not ok:
#             vprint(verbose, f"[warn] replacement failed for {node_output}")

#     remove_unused_initializers(model.graph, verbose=verbose)
#     try:
#         inferred = onnx.shape_inference.infer_shapes(model)
#         onnx.save(inferred, output_path)
#         vprint(verbose, f"Wrote output with inferred shapes -> {output_path}")
#     except Exception as e:
#         vprint(verbose, f"[warn] shape inference failed ({e}); saving raw model")
#         onnx.save(model, output_path)
#         vprint(verbose, f"Wrote output raw -> {output_path}")

#     if export_temp:
#         vprint(verbose, f"Candidates left at: {candidates_dir}")
#     else:
#         if verbose:
#             print("[info] Temporary candidates were removed (export_temp disabled).")

#     # cleanup temporary dir if used
#     if tmpdir_obj is not None:
#         tmpdir_obj.cleanup()

#     return output_path

# # -------------------- CLI --------------------
# def parse_args():
#     p = argparse.ArgumentParser(description="Iterative splitting preprocessor (full) with MatMul/Relu pre-splitting support.")
#     p.add_argument("-i", "--input", required=True, help="Input ONNX model")
#     p.add_argument("-o", "--output", required=True, help="Output ONNX path")
#     p.add_argument("--peak_mem_elf", type=float, default=1.0, help="ELF memory limit per chunk in MB")
#     p.add_argument("--peak_mem_heap", type=float, default=1.0, help="HEAP memory limit per chunk in MB")
#     p.add_argument("--max_div_scale", type=int, default=64, help="Maximum div_scale to try (powers of two)")
#     p.add_argument("--verbose", action="store_true")
#     p.add_argument("--export_temp", action="store_true", help="If set, candidate files are exported to <out_dir>/split_candidates_temp and kept. Default: disabled (use temporary dir and remove).")
#     return p.parse_args()

# if __name__ == "__main__":
#     args = parse_args()
#     if peak_total_from_onnx is None:
#         print("Error: onnx_peak_mem_cal.peak_total_from_onnx not available.")
#         raise SystemExit(1)
#     out = process_model(args.input, args.output, peak_mem_elf_mb=args.peak_mem_elf, peak_mem_heap_mb=args.peak_mem_heap, max_div_scale=args.max_div_scale, verbose=args.verbose, export_temp=args.export_temp)
#     print("Done. Wrote:", out)









#!/usr/bin/env python3
"""
onnx_preproc_iter_split_full_with_matmul.py

Iterative preprocessor that:
 - measures single-node peak for all single-output nodes,
 - for Conv/Gemm/MatMul nodes that exceed limits (WEIGHT / INS / HEAP), tries div_scale=2,4,8,... up to max_div_scale
   by exporting a single slice (part) candidate (no concat) and measuring it,
 - additionally: for Relu nodes whose HEAP exceeds limit, tries pre-splitting the activation into parts
   (insert Split -> multiple Relu -> Concat) and measures single-part heap only,
 - records chosen div_scale per-node, then performs in-place replacements for all recorded nodes,
 - optionally saves all candidate ONNX files to <out_dir>/split_candidates_temp/ for inspection (controlled by --export_temp).
"""
import argparse
import copy
import os
import re
import tempfile
import onnx
from onnx import helper, numpy_helper, TensorProto
import numpy as np

# try import your peak mem helper
try:
    from onnx_peak_mem_cal import peak_total_from_onnx
except Exception:
    peak_total_from_onnx = None

def safe_name(s: str) -> str:
    if not s:
        return "empty"
    return re.sub(r'[^0-9A-Za-z_.-]', '_', s)

def vprint(verbose, *a, **k):
    if verbose:
        print(*a, **k)

# -------------------- peak wrapper --------------------
def _measure_peak_bytes(candidate_path, **kwargs):
    """
    Returns (weight_bytes, ins_bytes, heap_bytes) measured for candidate_path using peak_total_from_onnx.
    """
    if peak_total_from_onnx is None:
        raise RuntimeError("peak_total_from_onnx not available (onnx_peak_mem_cal import failed).")
    res = peak_total_from_onnx(candidate_path, **kwargs)
    if isinstance(res, dict):
        weight_bytes = int(
            res.get('weight', {}).get(
                'weight_total_bytes',
                res.get('elf', {}).get('weight_bytes', res.get('elf', {}).get('elf_total_bytes', 0))
            )
        )
        ins_bytes = int(res.get('ins', {}).get('ins_bytes', res.get('elf', {}).get('ins_bytes', 0)))
        heap_bytes = int(res.get('heap', {}).get('heap_peak_scaled', 0))

        if weight_bytes > 0 or ins_bytes > 0 or heap_bytes > 0:
            return weight_bytes, ins_bytes, heap_bytes

        raw_heap = int(res.get('heap', {}).get('raw_heap_bytes', 0))
        if raw_heap > 0:
            return weight_bytes, ins_bytes, raw_heap

        raise ValueError("peak_total_from_onnx returned dict without usable fields (weight/ins/heap/raw_heap)")
    raise TypeError(f"unexpected return type from peak_total_from_onnx: {type(res)}")

# -------------------- utils --------------------
def build_init_map(graph):
    return {init.name: init for init in graph.initializer}

def to_array(init):
    return numpy_helper.to_array(init)

def split_array_along_axis(arr, axis, parts):
    if arr.shape[axis] % parts != 0:
        raise ValueError(f"Cannot split axis {axis} of shape {arr.shape} into {parts} equal parts.")
    size = arr.shape[axis] // parts
    return [np.take(arr, indices=range(i*size, (i+1)*size), axis=axis) for i in range(parts)]

def remove_unused_initializers(graph, verbose=False):
    used = set()
    for node in graph.node:
        for inp in node.input:
            used.add(inp)
    for vi in graph.input:
        used.add(vi.name)
    new_inits = []
    removed = []
    for init in graph.initializer:
        if init.name in used:
            new_inits.append(init)
        else:
            removed.append(init.name)
    if removed and verbose:
        print("[clean] removed unused initializers:", removed)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

def name_is_used(graph, name):
    for node in graph.node:
        for inp in node.input:
            if inp == name:
                return True
        for out in node.output:
            if out == name:
                return True
    for vi in graph.input:
        if vi.name == name:
            return True
    for vi in graph.output:
        if vi.name == name:
            return True
    return False

def find_node_index_by_output(graph, out_name):
    for i, n in enumerate(graph.node):
        if out_name in list(n.output):
            return i
    return None

# -------------------- shape/value_info helpers --------------------
def get_vi_from_graph(name, graph):
    for vi in graph.input:
        if vi.name == name:
            return vi
    for vi in graph.output:
        if vi.name == name:
            return vi
    for vi in graph.value_info:
        if vi.name == name:
            return vi
    for init in graph.initializer:
        if init.name == name:
            return helper.make_tensor_value_info(name, init.data_type, list(init.dims) if init.dims else None)
    return None

def make_vi_from_graph(name, graph):
    vi = get_vi_from_graph(name, graph)
    if vi is None:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
    if vi.type and vi.type.HasField("tensor_type"):
        t = vi.type.tensor_type
        elem_type = t.elem_type if t.elem_type else TensorProto.FLOAT
        shape = None
        if t.HasField("shape"):
            dims = []
            for d in t.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(int(d.dim_value))
                else:
                    dims.append(None)
            shape = dims
        return helper.make_tensor_value_info(name, elem_type, shape)
    else:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)

# -------------------- export single-node candidate --------------------
def export_single_node_candidate(model, node_idx, out_path, shape_overrides=None, verbose=False):
    """
    Export a minimal ONNX containing only the single node at node_idx,
    with graph.input/value_info taken from original graph where possible,
    and with only initializers used by that node.

    shape_overrides: dict mapping input_name -> new_shape_list (use to simulate a part)
    """
    graph = model.graph
    nodes = list(graph.node)
    node = nodes[node_idx]
    chosen = [node]

    internal = set()
    for n in chosen:
        internal.update(n.input)
        internal.update(n.output)
    initializers = [t for t in graph.initializer if t.name in internal]

    produced = set()
    for n in chosen:
        for out in n.output:
            produced.add(out)

    inputs = []
    seen = set()
    for n in chosen:
        for inp in n.input:
            if inp in produced:
                continue
            if inp in seen:
                continue
            seen.add(inp)
            vi = make_vi_from_graph(inp, graph)
            if shape_overrides and inp in shape_overrides:
                # override shape if possible
                new_shape = shape_overrides[inp]
                vi = helper.make_tensor_value_info(inp, vi.type.tensor_type.elem_type if vi.type and vi.type.HasField("tensor_type") else TensorProto.FLOAT, new_shape)
            inputs.append(vi)

    final_outs = []
    for n in chosen:
        for out in n.output:
            final_outs.append(out)
    outputs = [make_vi_from_graph(name, graph) for name in final_outs]

    new_graph = helper.make_graph(
        nodes=chosen,
        name=(graph.name or "single_node") + f"_node{node_idx}",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers
    )
    new_model = helper.make_model(new_graph, producer_name="single_node_candidate")
    onnx.save(new_model, out_path)
    if verbose:
        print(f"[export_single_node_candidate] wrote {out_path} (overrides={shape_overrides})")
    return True

# -------------------- export single-part candidate (only one slice, no concat) --------------------
def export_single_part_candidate(model, node_idx, op_type, div_scale, part_idx, out_candidate_path, verbose=False):
    """
    Export a candidate that contains only the single slice (part_idx) of node at node_idx.
    Only include the split initializer for that slice and necessary non-split initializers.
    Set graph.input/output/value_info using original graph where possible, and adjust output channel dim.
    """
    graph = model.graph
    nodes = list(graph.node)
    node = nodes[node_idx]
    if len(node.output) == 0:
        if verbose: print("[export_single_part_candidate] node has no outputs")
        return False
    orig_out = node.output[0]
    init_map = build_init_map(graph)

    new_node = copy.deepcopy(node)
    candidate_inits = []

    # handle Conv
    if op_type == "Conv":
        if len(node.input) < 2:
            if verbose: print("[export_single_part_candidate] Conv missing weight")
            return False
        W_name = node.input[1]
        if W_name not in init_map:
            if verbose: print(f"[export_single_part_candidate] weight {W_name} not initializer")
            return False
        W_arr = to_array(init_map[W_name])
        if W_arr.ndim not in (3,4):
            if verbose: print(f"[export_single_part_candidate] unexpected weight ndim {W_arr.ndim}")
            return False
        outC = W_arr.shape[0]
        if outC % div_scale != 0:
            if verbose: print(f"[export_single_part_candidate] outC {outC} not divisible by {div_scale}")
            return False
        W_part = split_array_along_axis(W_arr, axis=0, parts=div_scale)[part_idx]
        new_W_name = f"{W_name}_part{part_idx}_split{div_scale}"
        candidate_inits.append(numpy_helper.from_array(W_part.astype(W_arr.dtype), name=new_W_name))
        # replace weight input
        for i_in, nm in enumerate(new_node.input):
            if nm == W_name:
                new_node.input[i_in] = new_W_name
        # bias if present
        bias_name = new_node.input[2] if len(new_node.input) >= 3 and new_node.input[2] else None
        if bias_name and bias_name in init_map:
            bias_arr = to_array(init_map[bias_name])
            bias_part = split_array_along_axis(bias_arr, axis=0, parts=div_scale)[part_idx]
            new_bias_name = f"{bias_name}_part{part_idx}_split{div_scale}"
            candidate_inits.append(numpy_helper.from_array(bias_part.astype(bias_arr.dtype), name=new_bias_name))
            for i_in, nm in enumerate(new_node.input):
                if nm == bias_name:
                    new_node.input[i_in] = new_bias_name

    # handle Gemm
    elif op_type == "Gemm":
        if len(node.input) < 2:
            if verbose: print("[export_single_part_candidate] Gemm missing B")
            return False
        B_name = node.input[1]
        if B_name not in init_map:
            if verbose: print(f"[export_single_part_candidate] B {B_name} not initializer")
            return False
        B_arr = to_array(init_map[B_name])
        gemm_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        transB = int(gemm_attrs.get('transB', 0))
        split_axis = 1 if transB == 0 else 0
        M = B_arr.shape[split_axis]
        if M % div_scale != 0:
            if verbose: print(f"[export_single_part_candidate] Gemm M {M} not divisible by {div_scale}")
            return False
        B_part = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)[part_idx]
        new_B_name = f"{B_name}_part{part_idx}_split{div_scale}"
        candidate_inits.append(numpy_helper.from_array(B_part.astype(B_arr.dtype), name=new_B_name))
        for i_in, nm in enumerate(new_node.input):
            if nm == B_name:
                new_node.input[i_in] = new_B_name

    # handle MatMul (similar to Gemm but without attributes/bias)
    elif op_type == "MatMul":
        if len(node.input) < 2:
            if verbose: print("[export_single_part_candidate] MatMul missing B")
            return False
        B_name = node.input[1]
        if B_name not in init_map:
            if verbose: print(f"[export_single_part_candidate] B {B_name} not initializer")
            return False
        B_arr = to_array(init_map[B_name])
        if B_arr.ndim != 2:
            if verbose: print(f"[export_single_part_candidate] unexpected MatMul B ndim {B_arr.ndim}")
            return False
        # Try axis=1 first (most common: B.shape = (K, N), split N)
        split_axis = None
        if B_arr.shape[1] % div_scale == 0:
            split_axis = 1
        elif B_arr.shape[0] % div_scale == 0:
            split_axis = 0
        else:
            if verbose: print(f"[export_single_part_candidate] MatMul B shape {B_arr.shape} not divisible by {div_scale} on any axis")
            return False
        M = B_arr.shape[split_axis]
        if M % div_scale != 0:
            if verbose: print(f"[export_single_part_candidate] MatMul M {M} not divisible by {div_scale}")
            return False
        B_part = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)[part_idx]
        new_B_name = f"{B_name}_part{part_idx}_split{div_scale}"
        candidate_inits.append(numpy_helper.from_array(B_part.astype(B_arr.dtype), name=new_B_name))
        for i_in, nm in enumerate(new_node.input):
            if nm == B_name:
                new_node.input[i_in] = new_B_name

    else:
        if verbose: print(f"[export_single_part_candidate] unsupported op_type {op_type}")
        return False

    # build candidate inputs (non-initializer inputs become graph inputs)
    init_names = {t.name for t in candidate_inits}
    candidate_inputs = []
    seen_inputs = set()
    for nm in new_node.input:
        if nm in init_names:
            continue
        if nm in seen_inputs:
            continue
        seen_inputs.add(nm)
        candidate_inputs.append(make_vi_from_graph(nm, graph))

    # build output vi: copy and adjust dims where possible
    out_vi = get_vi_from_graph(orig_out, graph)
    if out_vi is None:
        out_vi_new = helper.make_tensor_value_info(orig_out, TensorProto.FLOAT, None)
    else:
        # attempt to modify channel dims according to op_type/div_scale
        if out_vi.type and out_vi.type.HasField("tensor_type") and out_vi.type.tensor_type.HasField("shape"):
            dims = []
            tt = out_vi.type.tensor_type
            for d in tt.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(int(d.dim_value))
                else:
                    dims.append(None)
            if op_type == "Conv" and len(dims) >= 2 and dims[1] is not None:
                dims[1] = dims[1] // div_scale
            if op_type == "Gemm" and len(dims) >= 2 and dims[-1] is not None:
                dims[-1] = dims[-1] // div_scale
            if op_type == "MatMul" and len(dims) >= 2 and dims[-1] is not None:
                # assume we split output columns when possible (last dim)
                dims[-1] = dims[-1] // div_scale
            out_vi_new = helper.make_tensor_value_info(orig_out, tt.elem_type if tt.elem_type else TensorProto.FLOAT, dims)
        else:
            out_vi_new = helper.make_tensor_value_info(orig_out, TensorProto.FLOAT, None)

    # Build graph and save
    new_graph = helper.make_graph(
        nodes=[new_node],
        name=(graph.name or "candidate") + f"_{orig_out}_part{part_idx}_split{div_scale}",
        inputs=candidate_inputs,
        outputs=[out_vi_new],
        initializer=candidate_inits
    )
    new_model = helper.make_model(new_graph, producer_name="candidate_generator")
    onnx.save(new_model, out_candidate_path)
    if verbose:
        print(f"[export_single_part_candidate] wrote {out_candidate_path}")
    return True

# -------------------- measure helper for split-part (returns tuple elf,heap) --------------------
def measure_split_candidate_singlepart(original_model, node_idx, op_type, div_scale, part_idx, candidates_dir, verbose=False):
    node = original_model.graph.node[node_idx]
    node_output = node.output[0]
    safe = safe_name(node_output)
    fname = f"{safe}__part{part_idx}__split{div_scale}.onnx"
    out_candidate = os.path.join(candidates_dir, fname)
    ok = export_single_part_candidate(original_model, node_idx, op_type, div_scale, part_idx, out_candidate, verbose=verbose)
    if not ok:
        raise RuntimeError("export_single_part_candidate failed")
    # measure -> returns tuple (weight, ins, heap) with given measurement parameters
    weight_b, ins_b, heap_b = _measure_peak_bytes(
        out_candidate,
        verbose=verbose,
        align=8,
        heap_scale_factor=1.0,
        base_ins_size=0,
        ins_scale=0,
    )
    return weight_b, ins_b, heap_b


# -------------------- Relu-specific candidate measurement --------------------
def measure_relu_candidate_singlepart(original_model, node_idx, div_scale, part_idx, candidates_dir, axis, verbose=False):
    """
    For Relu nodes: export a single-node candidate with the Relu input shape overridden
    so that the axis dimension is reduced to orig_dim // div_scale, then measure heap.
    Returns (weight, ins, heap).
    """
    graph = original_model.graph
    node = graph.node[node_idx]
    if node.op_type != "Relu":
        raise RuntimeError("measure_relu_candidate_singlepart expects a Relu node")
    in_name = node.input[0]
    # get original vi shape
    vi = get_vi_from_graph(in_name, graph)
    if vi is None or not (vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape")):
        raise RuntimeError("Cannot determine input shape for Relu; aborting Relu split attempt")
    dims = []
    tt = vi.type.tensor_type
    for d in tt.shape.dim:
        if d.HasField("dim_value"):
            dims.append(int(d.dim_value))
        else:
            dims.append(None)
    if axis < 0:
        axis = len(dims) + axis
    if axis < 0 or axis >= len(dims):
        raise RuntimeError("Invalid axis for Relu splitting")
    orig_dim = dims[axis]
    if orig_dim is None or orig_dim % div_scale != 0:
        raise RuntimeError("Cannot evenly split along axis with given div_scale")

    # build override shape for this input: divide axis by div_scale
    new_dims = list(dims)
    new_dims[axis] = orig_dim // div_scale

    safe_out = safe_name(node.output[0])
    fname = f"{safe_out}__relu_part{part_idx}__split{div_scale}.onnx"
    out_candidate = os.path.join(candidates_dir, fname)

    ok = export_single_node_candidate(original_model, node_idx, out_candidate, shape_overrides={in_name: new_dims}, verbose=verbose)
    if not ok:
        raise RuntimeError("export_single_node_candidate (relu override) failed")

    # elf_b, heap_b = _measure_peak_bytes(
    #     out_candidate,
    #     verbose=verbose,
    #     heap_scale_factor=1.0,
    #     act_pad=16,
    #     base_ins_size=0,
    #     a_bits=8,
    #     w_bits=8,
    #     b_bits=8,
    #     weight_pad=16
    # )
    # return elf_b, heap_b
    weight_b, ins_b, heap_b = _measure_peak_bytes(
        out_candidate,
        verbose=verbose,
        align=8,
        heap_scale_factor=1.0,
        base_ins_size=0,
        ins_scale=0,
    )
    return weight_b, ins_b, heap_b

# -------------------- replacement functions --------------------
def replace_conv_node_with_split_by_output(model, node_output, div_scale, verbose=False):
    graph = model.graph
    init_map = build_init_map(graph)
    idx = find_node_index_by_output(graph, node_output)
    if idx is None:
        vprint(verbose, f"[replace_conv] cannot find node producing {node_output}")
        return False
    node = graph.node[idx]
    if node.op_type != "Conv":
        vprint(verbose, f"[replace_conv] node producing {node_output} is not Conv")
        return False
    if len(node.input) < 2:
        vprint(verbose, f"[replace_conv] Conv node has no weight input")
        return False
    W_name = node.input[1]
    if W_name not in init_map:
        vprint(verbose, f"[replace_conv] initializer {W_name} not found")
        return False
    W_arr = to_array(init_map[W_name])
    if W_arr.ndim not in (3,4):
        vprint(verbose, f"[replace_conv] unsupported weight ndim {W_arr.ndim}")
        return False
    outC = W_arr.shape[0]
    if outC % div_scale != 0:
        vprint(verbose, f"[replace_conv] outC {outC} not divisible by {div_scale}")
        return False
    bias_name = node.input[2] if len(node.input) >= 3 and node.input[2] else None
    bias_arr = None
    if bias_name and bias_name in init_map:
        bias_arr = to_array(init_map[bias_name])
    W_parts = split_array_along_axis(W_arr, axis=0, parts=div_scale)

    new_nodes = []
    part_outputs = []
    for p in range(div_scale):
        new_W_name = f"{W_name}_split{p}"
        graph.initializer.append(numpy_helper.from_array(W_parts[p].astype(W_arr.dtype), name=new_W_name))
        new_bias_name = None
        if bias_arr is not None:
            bias_parts = split_array_along_axis(bias_arr, axis=0, parts=div_scale)
            new_bias_name = f"{bias_name}_split{p}"
            graph.initializer.append(numpy_helper.from_array(bias_parts[p].astype(bias_arr.dtype), name=new_bias_name))
        new_conv = copy.deepcopy(node)
        new_conv.name = (node.name or "Conv").rstrip("_") + f"_part{p}"
        for ii, nm in enumerate(list(new_conv.input)):
            if nm == W_name:
                new_conv.input[ii] = new_W_name
            if bias_name and nm == bias_name:
                new_conv.input[ii] = new_bias_name if new_bias_name is not None else nm
        out_base = node.output[0]
        part_out = f"{out_base}_part{p}"
        new_conv.output[0] = part_out
        new_nodes.append(new_conv)
        part_outputs.append(part_out)
    concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
    # replace original node
    nodes = list(graph.node)
    new_node_list = []
    for i, n in enumerate(nodes):
        if i == idx:
            new_node_list.extend(new_nodes)
            new_node_list.append(concat_node)
        else:
            new_node_list.append(n)
    del graph.node[:]
    graph.node.extend(new_node_list)
    # remove original initializers if unused
    try:
        if W_name in [init.name for init in graph.initializer] and not name_is_used(graph, W_name):
            graph.initializer[:] = [t for t in graph.initializer if t.name != W_name]
        if bias_name and bias_name in [init.name for init in graph.initializer] and not name_is_used(graph, bias_name):
            graph.initializer[:] = [t for t in graph.initializer if t.name != bias_name]
    except Exception:
        pass
    vprint(verbose, f"[replace_conv] replaced {node_output} with {div_scale} parts")
    return True

def replace_gemm_node_with_split_by_output(model, node_output, div_scale, verbose=False):
    graph = model.graph
    init_map = build_init_map(graph)
    idx = find_node_index_by_output(graph, node_output)
    if idx is None:
        vprint(verbose, f"[replace_gemm] cannot find node producing {node_output}")
        return False
    node = graph.node[idx]
    if node.op_type != "Gemm":
        vprint(verbose, f"[replace_gemm] node producing {node_output} is not Gemm")
        return False
    if len(node.input) < 2:
        vprint(verbose, f"[replace_gemm] Gemm has no B input")
        return False
    B_name = node.input[1]
    if B_name not in init_map:
        vprint(verbose, f"[replace_gemm] initializer {B_name} not found")
        return False
    B_arr = to_array(init_map[B_name])
    gemm_attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    transB = int(gemm_attrs.get('transB', 0))
    split_axis = 1 if transB == 0 else 0
    M = B_arr.shape[split_axis]
    if M % div_scale != 0:
        vprint(verbose, f"[replace_gemm] M {M} not divisible by {div_scale}")
        return False
    B_parts = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)
    new_nodes = []
    part_outputs = []
    for p in range(div_scale):
        new_B_name = f"{B_name}_split{p}"
        graph.initializer.append(numpy_helper.from_array(B_parts[p].astype(B_arr.dtype), name=new_B_name))
        new_gemm = copy.deepcopy(node)
        new_gemm.name = (node.name or "Gemm").rstrip("_") + f"_part{p}"
        for ii, nm in enumerate(list(new_gemm.input)):
            if nm == B_name:
                new_gemm.input[ii] = new_B_name
        out_base = node.output[0]
        part_out = f"{out_base}_part{p}"
        new_gemm.output[0] = part_out
        new_nodes.append(new_gemm)
        part_outputs.append(part_out)
    concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
    nodes = list(graph.node)
    new_node_list = []
    for i, n in enumerate(nodes):
        if i == idx:
            new_node_list.extend(new_nodes)
            new_node_list.append(concat_node)
        else:
            new_node_list.append(n)
    del graph.node[:]
    graph.node.extend(new_node_list)
    try:
        if B_name in [init.name for init in graph.initializer] and not name_is_used(graph, B_name):
            graph.initializer[:] = [t for t in graph.initializer if t.name != B_name]
    except Exception:
        pass
    vprint(verbose, f"[replace_gemm] replaced {node_output} with {div_scale} parts")
    return True

def replace_matmul_node_with_split_by_output(model, node_output, div_scale, verbose=False):
    """
    Replace MatMul node by splitting its B initializer across an axis and concat outputs.
    Behavior mirrors replace_gemm (no bias handling).
    """
    graph = model.graph
    init_map = build_init_map(graph)
    idx = find_node_index_by_output(graph, node_output)
    if idx is None:
        vprint(verbose, f"[replace_matmul] cannot find node producing {node_output}")
        return False
    node = graph.node[idx]
    if node.op_type != "MatMul":
        vprint(verbose, f"[replace_matmul] node producing {node_output} is not MatMul")
        return False
    if len(node.input) < 2:
        vprint(verbose, f"[replace_matmul] MatMul has no B input")
        return False
    B_name = node.input[1]
    if B_name not in init_map:
        vprint(verbose, f"[replace_matmul] initializer {B_name} not found")
        return False
    B_arr = to_array(init_map[B_name])
    if B_arr.ndim != 2:
        vprint(verbose, f"[replace_matmul] unsupported B ndim {B_arr.ndim}")
        return False
    # choose split axis: prefer axis=1 (columns/output dim), otherwise axis=0 if divisible
    split_axis = None
    if B_arr.shape[1] % div_scale == 0:
        split_axis = 1
    elif B_arr.shape[0] % div_scale == 0:
        split_axis = 0
    else:
        vprint(verbose, f"[replace_matmul] B shape {B_arr.shape} not divisible by {div_scale}")
        return False
    M = B_arr.shape[split_axis]
    if M % div_scale != 0:
        vprint(verbose, f"[replace_matmul] M {M} not divisible by {div_scale}")
        return False
    B_parts = split_array_along_axis(B_arr, axis=split_axis, parts=div_scale)
    new_nodes = []
    part_outputs = []
    for p in range(div_scale):
        new_B_name = f"{B_name}_split{p}"
        graph.initializer.append(numpy_helper.from_array(B_parts[p].astype(B_arr.dtype), name=new_B_name))
        new_mm = copy.deepcopy(node)
        new_mm.name = (node.name or "MatMul").rstrip("_") + f"_part{p}"
        for ii, nm in enumerate(list(new_mm.input)):
            if nm == B_name:
                new_mm.input[ii] = new_B_name
        out_base = node.output[0]
        part_out = f"{out_base}_part{p}"
        new_mm.output[0] = part_out
        new_nodes.append(new_mm)
        part_outputs.append(part_out)
    # concat along columns (axis=1) — mirrors Gemm/Conv behavior
    concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[node.output[0]], axis=1, name=(node.name or "Concat") + "_recombine")
    nodes = list(graph.node)
    new_node_list = []
    for i, n in enumerate(nodes):
        if i == idx:
            new_node_list.extend(new_nodes)
            new_node_list.append(concat_node)
        else:
            new_node_list.append(n)
    del graph.node[:]
    graph.node.extend(new_node_list)
    try:
        if B_name in [init.name for init in graph.initializer] and not name_is_used(graph, B_name):
            graph.initializer[:] = [t for t in graph.initializer if t.name != B_name]
    except Exception:
        pass
    vprint(verbose, f"[replace_matmul] replaced {node_output} with {div_scale} parts (split_axis={split_axis})")
    return True

def replace_relu_node_with_split_by_output(model, node_output, div_scale, axis=1, verbose=False):
    """
    Replace a Relu node by: Split(input) -> Relu(part_i) -> Concat(parts) along axis.
    axis: integer axis to split/concat along (default channel axis=1 for NCHW).
    """
    graph = model.graph
    idx = find_node_index_by_output(graph, node_output)
    if idx is None:
        vprint(verbose, f"[replace_relu] cannot find node producing {node_output}")
        return False
    node = graph.node[idx]
    if node.op_type != "Relu":
        vprint(verbose, f"[replace_relu] node producing {node_output} is not Relu")
        return False
    if len(node.input) < 1:
        vprint(verbose, f"[replace_relu] Relu node missing input")
        return False
    in_name = node.input[0]
    out_name = node.output[0]

    # create split outputs
    split_outputs = [f"{in_name}_split_part{p}" for p in range(div_scale)]
    split_name = (node.name or "Split_relu") + "_split"
    split_node = helper.make_node("Split", inputs=[in_name], outputs=split_outputs, name=split_name, axis=axis)

    # create relu parts
    relu_nodes = []
    part_outputs = []
    for p in range(div_scale):
        part_out = f"{out_name}_part{p}"
        relu_node = helper.make_node("Relu", inputs=[split_outputs[p]], outputs=[part_out], name=(node.name or "Relu") + f"_part{p}")
        relu_nodes.append(relu_node)
        part_outputs.append(part_out)

    # concat back
    concat_node = helper.make_node("Concat", inputs=part_outputs, outputs=[out_name], axis=axis, name=(node.name or "Concat") + "_recombine")

    # replace original node with split + relus + concat
    nodes = list(graph.node)
    new_node_list = []
    for i, n in enumerate(nodes):
        if i == idx:
            new_node_list.append(split_node)
            new_node_list.extend(relu_nodes)
            new_node_list.append(concat_node)
        else:
            new_node_list.append(n)
    del graph.node[:]
    graph.node.extend(new_node_list)
    vprint(verbose, f"[replace_relu] replaced {node_output} with {div_scale} parts (axis={axis})")
    return True

# -------------------- main processing --------------------
def process_model(input_path, output_path, peak_mem_elf_mb=1.0, peak_mem_heap_mb=1.0, peak_mem_weight_mb=None, max_div_scale=64, verbose=False, heap_scale_factor=1.05, export_temp=False):
    model = onnx.load(input_path)
    graph = model.graph

    peak_mem_elf_bytes = int(peak_mem_elf_mb * 1024.0 * 1024.0) if peak_mem_elf_mb and peak_mem_elf_mb > 0 else 0
    peak_mem_heap_bytes = int(peak_mem_heap_mb * 1024.0 * 1024.0) if peak_mem_heap_mb and peak_mem_heap_mb > 0 else 0
    peak_mem_weight_bytes = None
    if peak_mem_weight_mb is not None and peak_mem_weight_mb > 0:
        peak_mem_weight_bytes = int(peak_mem_weight_mb * 1024.0 * 1024.0)

    out_dir = os.path.dirname(output_path) or "."

    tmpdir_obj = None
    if export_temp:
        candidates_dir = os.path.join(out_dir, "split_candidates_temp")
        os.makedirs(candidates_dir, exist_ok=True)
        vprint(verbose, f"Candidates written to: {candidates_dir}")
    else:
        tmpdir_obj = tempfile.TemporaryDirectory()
        candidates_dir = tmpdir_obj.name
        if verbose:
            print("[info] Candidates will be generated in a temporary directory and removed after processing (export_temp disabled).")

    nodes = list(graph.node)
    nodes_to_split = {}  # node_output -> (op_type, div_scale, orig_node_idx)

    vprint(verbose, f"Scanning {len(nodes)} nodes for single-output measurement...")

    for idx, node in enumerate(nodes):
        if len(node.output) != 1:
            vprint(verbose, f"skip node[{idx}] {node.op_type} (multi-output or no output)")
            continue

        node_output = node.output[0]
        safe = safe_name(node_output)
        single_fname = os.path.join(candidates_dir, f"node{idx}__{safe}.onnx")

        try:
            export_single_node_candidate(model, idx, single_fname, shape_overrides=None, verbose=verbose)
        except Exception as e:
            vprint(verbose, f"[warn] export single-node failed for idx {idx}: {e}")
            continue

        try:
            weight_b, ins_b, heap_b = _measure_peak_bytes(
                single_fname,
                verbose=verbose,
                align=8,
                heap_scale_factor=1.0,
                base_ins_size=0,
                ins_scale=0,
            )
        except Exception as e:
            vprint(verbose, f"[warn] peak measurement failed for node idx {idx}: {e}")
            weight_b = (peak_mem_weight_bytes + 1) if peak_mem_weight_bytes is not None else 0
            ins_b = peak_mem_elf_bytes + 1
            heap_b = peak_mem_heap_bytes + 1

        vprint(
            verbose,
            f"node[{idx}] {node.op_type} -> {node_output} measured weight={weight_b} bytes, ins={ins_b} bytes, heap={heap_b} bytes "
            f"(limits weight={peak_mem_weight_bytes}, ins={peak_mem_elf_bytes}, heap={peak_mem_heap_bytes})"
        )

        # # Relu: only heap matters
        # if node.op_type == "Relu":
        #     if heap_b <= peak_mem_heap_bytes:
        #         continue

        #     in_name = node.input[0] if node.input else None
        #     vi = get_vi_from_graph(in_name, graph) if in_name else None
        #     shape_dims = None
        #     if vi and vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
        #         shape_dims = []
        #         tt = vi.type.tensor_type
        #         for d in tt.shape.dim:
        #             if d.HasField("dim_value"):
        #                 shape_dims.append(int(d.dim_value))
        #             else:
        #                 shape_dims.append(None)

        #     if shape_dims and len(shape_dims) >= 2:
        #         preferred_axis = 1
        #     elif shape_dims:
        #         preferred_axis = len(shape_dims) - 1
        #     else:
        #         preferred_axis = 1

        #     chosen = None
        #     ds = 2
        #     while ds <= max_div_scale:
        #         try:
        #             if not shape_dims or shape_dims[preferred_axis] is None or shape_dims[preferred_axis] % ds != 0:
        #                 vprint(verbose, f"  Relu split candidate ds={ds} skipped: axis dim unknown or not divisible.")
        #                 ds *= 2
        #                 continue
        #         except Exception:
        #             ds *= 2
        #             continue

        #         vprint(verbose, f"  testing Relu split {ds} for node_output {node_output} ...")
        #         try:
        #             weight_part, ins_part, heap_part = measure_relu_candidate_singlepart(
        #                 model, idx, ds, 0, candidates_dir, axis=preferred_axis, verbose=verbose
        #             )
        #         except Exception as e:
        #             vprint(verbose, f"    relu candidate measurement failed for ds={ds}: {e}")
        #             weight_part = 0
        #             ins_part = peak_mem_elf_bytes + 1
        #             heap_part = peak_mem_heap_bytes + 1

        #         vprint(verbose, f"    -> measured part weight={weight_part} bytes, ins={ins_part} bytes, heap={heap_part} bytes")
        #         if heap_part <= peak_mem_heap_bytes:
        #             chosen = ds
        #             vprint(verbose, f"    -> chosen Relu div_scale {ds} for node {node_output}")
        #             break
        #         ds *= 2

        #     if chosen is None:
        #         vprint(verbose, f"  could not find acceptable Relu div_scale up to {max_div_scale} for node {node_output}; skipping")
        #     else:
        #         nodes_to_split[node_output] = (node.op_type, chosen, idx)
        #     continue

        # Non-Relu:
        #  - ins limit (peak_mem_elf) is optional / preserved for future use
        #  - weight limit only applies when provided and for parameterized ops
        over_weight = (
            peak_mem_weight_bytes is not None
            and node.op_type in ("Conv", "Gemm", "MatMul")
            and weight_b > peak_mem_weight_bytes
        )
        over_ins = ins_b > peak_mem_elf_bytes if peak_mem_elf_bytes > 0 else False
        over_heap = heap_b > peak_mem_heap_bytes

        if not (over_weight or over_ins or over_heap):
            continue

        if node.op_type not in ("Conv", "Gemm", "MatMul"):
            vprint(verbose, f"exceeds limit but op {node.op_type} not splittable -> skipping")
            continue

        chosen = None
        ds = 2
        while ds <= max_div_scale:
            vprint(verbose, f"  testing split {ds} for node_output {node_output} ...")
            try:
                weight_part, ins_part, heap_part = measure_split_candidate_singlepart(
                    model, idx, node.op_type, ds, 0, candidates_dir, verbose=verbose
                )
            except Exception as e:
                vprint(verbose, f"    candidate measurement failed for ds={ds}: {e}")
                weight_part = (peak_mem_weight_bytes + 1) if peak_mem_weight_bytes is not None else 0
                ins_part = peak_mem_elf_bytes + 1
                heap_part = peak_mem_heap_bytes + 1

            vprint(verbose, f"    -> measured part weight={weight_part} bytes, ins={ins_part} bytes, heap={heap_part} bytes")

            ok = True
            if peak_mem_weight_bytes is not None and weight_part > peak_mem_weight_bytes:
                ok = False
            if peak_mem_elf_bytes > 0 and ins_part > peak_mem_elf_bytes:
                ok = False
            if heap_part > peak_mem_heap_bytes:
                ok = False

            if ok:
                chosen = ds
                vprint(verbose, f"    -> chosen div_scale {ds} for node {node_output}")
                break
            ds *= 2

        if chosen is None:
            vprint(verbose, f"  could not find acceptable div_scale up to {max_div_scale} for node {node_output}; skipping")
        else:
            nodes_to_split[node_output] = (node.op_type, chosen, idx)

    if not nodes_to_split:
        vprint(verbose, "No nodes required splitting.")
        remove_unused_initializers(graph, verbose=verbose)
        try:
            inferred = onnx.shape_inference.infer_shapes(model)
            onnx.save(inferred, output_path)
            vprint(verbose, f"Wrote output with inferred shapes -> {output_path}")
        except Exception as e:
            vprint(verbose, f"[warn] shape inference failed ({e}); saving raw model")
            onnx.save(model, output_path)
            vprint(verbose, f"Wrote output raw -> {output_path}")

        if export_temp:
            vprint(verbose, f"Candidates left at: {candidates_dir}")
        else:
            if verbose:
                print("[info] Temporary candidates were removed (export_temp disabled).")
        if tmpdir_obj is not None:
            tmpdir_obj.cleanup()
        return output_path

    vprint(verbose, f"Planned splits for {len(nodes_to_split)} nodes:")
    for o, (t, d, i) in nodes_to_split.items():
        vprint(verbose, f"  {o}: {t}, div_scale={d}, orig_idx={i}")

    for node_output, (op_type, div_scale, orig_idx) in nodes_to_split.items():
        vprint(verbose, f"Applying replacement for {node_output} ({op_type}) with div_scale={div_scale}")
        if op_type == "Conv":
            ok = replace_conv_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
        elif op_type == "Gemm":
            ok = replace_gemm_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
        elif op_type == "MatMul":
            ok = replace_matmul_node_with_split_by_output(model, node_output, div_scale, verbose=verbose)
        elif op_type == "Relu":
            node = model.graph.node[orig_idx]
            in_name = node.input[0] if node.input else None
            vi = get_vi_from_graph(in_name, model.graph) if in_name else None
            if vi and vi.type and vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                shape_dims = []
                tt = vi.type.tensor_type
                for d in tt.shape.dim:
                    if d.HasField("dim_value"):
                        shape_dims.append(int(d.dim_value))
                    else:
                        shape_dims.append(None)
                axis = 1 if len(shape_dims) >= 2 else (len(shape_dims) - 1 if shape_dims else 1)
            else:
                axis = 1
            ok = replace_relu_node_with_split_by_output(model, node_output, div_scale, axis=axis, verbose=verbose)
        else:
            ok = False

        if not ok:
            vprint(verbose, f"[warn] replacement failed for {node_output}")

    remove_unused_initializers(model.graph, verbose=verbose)
    try:
        inferred = onnx.shape_inference.infer_shapes(model)
        onnx.save(inferred, output_path)
        vprint(verbose, f"Wrote output with inferred shapes -> {output_path}")
    except Exception as e:
        vprint(verbose, f"[warn] shape inference failed ({e}); saving raw model")
        onnx.save(model, output_path)
        vprint(verbose, f"Wrote output raw -> {output_path}")

    if export_temp:
        vprint(verbose, f"Candidates left at: {candidates_dir}")
    else:
        if verbose:
            print("[info] Temporary candidates were removed (export_temp disabled).")

    if tmpdir_obj is not None:
        tmpdir_obj.cleanup()

    return output_path

# -------------------- CLI --------------------

def parse_args():
    p = argparse.ArgumentParser(description="Iterative splitting preprocessor (full) with MatMul/Relu pre-splitting support.")
    p.add_argument("-i", "--input", required=True, help="Input ONNX model")
    p.add_argument("-o", "--output", required=True, help="Output ONNX path")
    p.add_argument("--peak_mem_elf", type=float, default=1.0, help="Instruction memory limit per chunk in MB")
    p.add_argument("--peak_mem_heap", type=float, default=1.0, help="HEAP memory limit per chunk in MB")
    p.add_argument("--peak_mem_weight", type=float, default=0.03125, help="Parameter memory limit per chunk in MB; if omitted, weight limit is disabled")
    p.add_argument("--max_div_scale", type=int, default=64, help="Maximum div_scale to try (powers of two)")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--export_temp", action="store_true", help="If set, candidate files are exported to <out_dir>/split_candidates_temp and kept. Default: disabled (use temporary dir and remove).")
    return p.parse_args()

if __name__ == "__main__":

    args = parse_args()
    if peak_total_from_onnx is None:
        print("Error: onnx_peak_mem_cal.peak_total_from_onnx not available.")
        raise SystemExit(1)
    out = process_model(args.input, args.output, peak_mem_elf_mb=args.peak_mem_elf, peak_mem_heap_mb=args.peak_mem_heap, peak_mem_weight_mb=args.peak_mem_weight, max_div_scale=args.max_div_scale, verbose=args.verbose, export_temp=args.export_temp)
    print("Done. Wrote:", out)