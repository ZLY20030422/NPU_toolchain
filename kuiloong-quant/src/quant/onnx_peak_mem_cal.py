# # # """
# # # Lightweight peak-memory utility.

# # # Key changes in this version:
# # #  - Activation padding controlled by --act-pad (only used if passed as int).
# # #  - Weight/bias padding controlled by --weight-pad (only used if passed as int).
# # #    * For Conv-like weights: alignment dimension = output channels (O, weight.shape[0]).
# # #    * For Gemm/MatMul (2D) weights: alignment dimension = last dimension (W/cols).
# # #    * For 1-D initializers (bias): alignment rule inferred from consumer op (Conv -> O, Gemm/MatMul -> last-dim),
# # #      otherwise fall back to last-dim padding.
# # #  - Heap peak computed by simplified rule:
# # #      reservation_input = sum(graph.input activations, pad last-dim if act_pad)
# # #      outputs_bytes = sum(graph.output activations, pad last-dim if act_pad)
# # #      max_middle_output = max(node outputs) (skip small ops)
# # #      raw_heap = max(reservation_input, max_middle_output) + outputs_bytes
# # #  - Small ops (Div/Clip/Floor/Round) are skipped from middle-output consideration.
# # #  - Default instruction reserve (base_ins_size) is 16384 (16KB).
# # #  - Default heap scale factor 1.05.
# # #  - Activation / Weight / Bias bitwidth overrides: A_bits, W_bits, B_bits (default 8).
# # # """
# # # import math
# # # from collections import defaultdict

# # # import onnx
# # # import numpy as np
# # # from onnx import numpy_helper, mapping, TensorProto, shape_inference

# # # # -----------------------
# # # # helpers
# # # # -----------------------
# # # def bytes_of_dtype(tensor_type):
# # #     # accepts TensorProto enum int, or string name
# # #     if isinstance(tensor_type, str):
# # #         name = tensor_type.strip().upper()
# # #         return {
# # #             'INT8':1,'UINT8':1,'INT16':2,'UINT16':2,
# # #             'INT24':3,'INT32':4,'INT64':8,
# # #             'FLOAT16':2,'FLOAT32':4,'FLOAT':4
# # #         }.get(name, 4)
# # #     # expect integer enum from TensorProto.*
# # #     return {
# # #         TensorProto.FLOAT:4, TensorProto.FLOAT16:2,
# # #         TensorProto.UINT8:1, TensorProto.INT8:1,
# # #         TensorProto.UINT16:2, TensorProto.INT16:2,
# # #         TensorProto.INT32:4, TensorProto.INT64:8,
# # #         TensorProto.DOUBLE:8, TensorProto.BOOL:1
# # #     }.get(tensor_type, 4)

# # # def align_up(x, align):
# # #     if align == 0:
# # #         return x
# # #     return ((x + align - 1) // align) * align

# # # def pad_dim_to_multiple(x, mult):
# # #     if mult is None or mult <= 1:
# # #         return x
# # #     if x is None:
# # #         return x
# # #     return int(((int(x) + mult - 1) // mult) * mult)

# # # def tensor_size_from_shape(shape, bpe, pad_w_multiple=None):
# # #     """
# # #     shape: iterable (e.g. [N,C,H,W] or [C,H,W] or [N,W] etc.), may contain None.
# # #     bpe: bytes per element (int)
# # #     pad_w_multiple: if not None and len(shape) >= 2, pad last dimension (W) to this multiple
# # #     """
# # #     if not shape:
# # #         return 0
# # #     prod = 1
# # #     shp = list(shape)
# # #     # pad last dimension (assume last dim is W if padding requested)
# # #     if pad_w_multiple and len(shp) >= 2:
# # #         w = shp[-1] if shp[-1] is not None else 1
# # #         shp[-1] = pad_dim_to_multiple(w, pad_w_multiple)
# # #     for d in shp:
# # #         prod *= int(d if d is not None else 1)
# # #     return prod * int(bpe)

# # # def parse_sections_text(path):
# # #     sections = []
# # #     with open(path, 'r', encoding='utf-8') as f:
# # #         for line in f:
# # #             line = line.strip()
# # #             parts = line.split()
# # #             if len(parts) < 7:
# # #                 continue
# # #             if parts[0].startswith('[') and len(parts) >= 7:
# # #                 try:
# # #                     name = parts[1]
# # #                     typ = parts[2]
# # #                     addr = int(parts[3], 16)
# # #                     size = int(parts[6], 16)
# # #                     sections.append({'name': name, 'type': typ, 'addr': addr, 'size': size, 'raw': line})
# # #                 except Exception:
# # #                     continue
# # #     return sections

# # # def compute_static_ram_from_sections(sections, ignore_names=None):
# # #     if ignore_names is None:
# # #         ignore_names = {'.symtab', '.strtab', '.shstrtab', '', '.comment', 'NULL'}
# # #     runtime = []
# # #     for s in sections:
# # #         if s['addr'] == 0:
# # #             continue
# # #         if s['name'] in ignore_names:
# # #             continue
# # #         runtime.append(s)
# # #     if not runtime:
# # #         return {'ram_start': 0, 'ram_end': 0, 'ram_size': 0}
# # #     min_addr = min(s['addr'] for s in runtime)
# # #     max_end = max(s['addr'] + s['size'] for s in runtime)
# # #     ram_size = max_end - min_addr
# # #     return {'ram_start': min_addr, 'ram_end': max_end, 'ram_size': ram_size}

# # # def infer_shapes_safe(model):
# # #     try:
# # #         return shape_inference.infer_shapes(model)
# # #     except Exception:
# # #         return model

# # # def collect_initializers(model):
# # #     inits = {}
# # #     for t in model.graph.initializer:
# # #         inits[t.name] = numpy_helper.to_array(t)
# # #     return inits

# # # def get_value_shape_and_dtype_map(model):
# # #     """
# # #     Build a map name -> {shape: [...], dtype: TensorProto.*}
# # #     Ensures inputs/outputs/value_info/initializers are covered.
# # #     """
# # #     info = {}
# # #     def record(vi):
# # #         name = vi.name
# # #         try:
# # #             tensor_type = vi.type.tensor_type
# # #             elem = tensor_type.elem_type
# # #             shape = [d.dim_value if d.dim_value > 0 else None for d in tensor_type.shape.dim]
# # #             info[name] = {'shape': shape, 'dtype': elem}
# # #         except Exception:
# # #             pass
# # #     for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
# # #         record(vi)
# # #     for ini in model.graph.initializer:
# # #         arr = numpy_helper.to_array(ini)
# # #         info.setdefault(ini.name, {})['shape'] = list(arr.shape)
# # #         info.setdefault(ini.name, {})['dtype'] = mapping.NP_TYPE_TO_TENSOR_TYPE.get(arr.dtype, None)
# # #     return info

# # # def build_consumer_map(model):
# # #     consumers = defaultdict(list)
# # #     for idx, node in enumerate(model.graph.node):
# # #         for inp in node.input:
# # #             consumers[inp].append((idx, node.op_type))
# # #     return consumers

# # # # -----------------------
# # # # Simulated heap based on rule: heap = max(reservation_input, max_middle_output) + outputs_bytes
# # # # (only outputs counted per-node; small ops skipped)
# # # # -----------------------
# # # def compute_heap_peak_sequential(model, val_map, inits,
# # #                                  activation_bpe=1,
# # #                                  weight_bpe=1,
# # #                                  bias_bpe=1,
# # #                                  align=8,
# # #                                  scale_factor=1.05,
# # #                                  act_pad=None,
# # #                                  skip_small_ops=None):
# # #     """
# # #     New heap rule:
# # #       - reservation_input_bytes = sum over model.graph.input (last-dim padded if act_pad)
# # #       - outputs_bytes = sum over model.graph.output (last-dim padded if act_pad)
# # #       - for each node: compute sum(outputs aligned) (skip ops in skip_small_ops)
# # #       - max_middle_output = max of node outputs (counted nodes)
# # #       - raw_heap = max(reservation_input_bytes, max_middle_output) + outputs_bytes
# # #       - heap_peak_scaled = raw_heap * scale_factor

# # #     act_pad: if int, will pad last-dim of activations to this multiple when computing activation bytes.
# # #     """
# # #     if skip_small_ops is None:
# # #         skip_small_ops = {'Div', 'Clip', 'Floor', 'Round'}

# # #     # helper to build full tensor info given a tensor name
# # #     def tensor_bytes_info_by_name(name):
# # #         info = val_map.get(name, {})
# # #         shp = info.get('shape', None)
# # #         # dtype may be present, but we override by activation_bpe for activations
# # #         bpe = int(activation_bpe)
# # #         bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_pad)
# # #         bytes_aligned = align_up(int(bytes_orig), align)
# # #         return {
# # #             'name': name,
# # #             'shape': shp,
# # #             'dtype': info.get('dtype', None),
# # #             'bpe': int(bpe),
# # #             'bytes_orig': int(bytes_orig),
# # #             'bytes_aligned': int(bytes_aligned)
# # #         }

# # #     # 1) reservation_input_bytes (A): sum over model.graph.input
# # #     reservation_input_bytes = 0
# # #     reservation_input_info = []
# # #     for vi in model.graph.input:
# # #         if vi.name in inits:
# # #             continue  # skip initializers; already counted in ELF
# # #         info = tensor_bytes_info_by_name(vi.name)
# # #         reservation_input_info.append(info)
# # #         reservation_input_bytes += info['bytes_aligned']

# # #     # 2) outputs_bytes (OFM): sum over model.graph.output
# # #     outputs_bytes = 0
# # #     outputs_info = []
# # #     for vo in model.graph.output:
# # #         info = tensor_bytes_info_by_name(vo.name)
# # #         outputs_info.append(info)
# # #         outputs_bytes += info['bytes_aligned']

# # #     # 3) per-node outputs; compute max_middle_output (skip small ops)
# # #     nodes = list(model.graph.node)
# # #     per_node = []
# # #     max_middle_output = 0

# # #     init_names = set(inits.keys())

# # #     for idx, node in enumerate(nodes):
# # #         op = node.op_type
# # #         # compute outputs info for this node
# # #         outputs_info_node = []
# # #         outputs_sum = 0
# # #         for out in node.output:
# # #             if not out:
# # #                 continue
# # #             # For outputs (activations), use activation_bpe and act_pad
# # #             v = val_map.get(out, {})
# # #             shp = v.get('shape', None)
# # #             bpe = int(activation_bpe)
# # #             bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_pad)
# # #             bytes_aligned = align_up(int(bytes_orig), align)
# # #             outputs_info_node.append({
# # #                 'name': out,
# # #                 'shape': shp,
# # #                 'dtype': v.get('dtype', None),
# # #                 'bpe': int(bpe),
# # #                 'bytes_orig': int(bytes_orig),
# # #                 'bytes_aligned': int(bytes_aligned)
# # #             })
# # #             outputs_sum += bytes_aligned

# # #         counted = True
# # #         if op in skip_small_ops:
# # #             counted = False
# # #             node_counted_value = 0
# # #         else:
# # #             node_counted_value = outputs_sum
# # #             if node_counted_value > max_middle_output:
# # #                 max_middle_output = node_counted_value

# # #         # build inputs info for verbose-safe prints (initializers marked and set bytes=0 for heap view)
# # #         inputs_info = []
# # #         for inp in node.input:
# # #             if not inp:
# # #                 continue
# # #             if inp in init_names:
# # #                 # initializer: include shape/dtype if available but mark zero bytes for heap accounting
# # #                 v = val_map.get(inp, {})
# # #                 shp = v.get('shape', None)
# # #                 # choose bpe for initializers: bias if 1-D else weight
# # #                 arr = inits.get(inp)
# # #                 if arr is not None and arr.ndim == 1:
# # #                     bpe_init = int(bias_bpe)
# # #                 else:
# # #                     bpe_init = int(weight_bpe)
# # #                 inputs_info.append({
# # #                     'name': inp,
# # #                     'shape': shp,
# # #                     'dtype': v.get('dtype', None),
# # #                     'bpe': int(bpe_init),
# # #                     'bytes_orig': 0,
# # #                     'bytes_aligned': 0,
# # #                     'is_initializer': True
# # #                 })
# # #             else:
# # #                 v = val_map.get(inp, {})
# # #                 shp = v.get('shape', None)
# # #                 bpe_act = int(activation_bpe)
# # #                 bytes_orig = tensor_size_from_shape(shp, bpe_act, pad_w_multiple=act_pad)
# # #                 inputs_info.append({
# # #                     'name': inp,
# # #                     'shape': shp,
# # #                     'dtype': v.get('dtype', None),
# # #                     'bpe': int(bpe_act),
# # #                     'bytes_orig': int(bytes_orig),
# # #                     'bytes_aligned': int(align_up(int(bytes_orig), align)),
# # #                     'is_initializer': False
# # #                 })

# # #         per_node.append({
# # #             'node_idx': idx,
# # #             'op_type': op,
# # #             'node_name': (node.name if node.name else f'node_{idx}'),
# # #             'inputs': inputs_info,
# # #             'outputs': outputs_info_node,
# # #             'node_output_bytes': int(outputs_sum),
# # #             'node_counted': bool(counted),
# # #             'node_heap_bytes': int(node_counted_value),
# # #         })

# # #     # 4) combine according to rule: raw_heap = max(reservation_input_bytes, max_middle_output) + outputs_bytes
# # #     raw_heap_bytes = int(max(reservation_input_bytes, max_middle_output) + outputs_bytes)
# # #     max_node_heap_bytes = int(max_middle_output)
# # #     heap_peak_scaled = int(raw_heap_bytes * float(scale_factor))

# # #     return {
# # #         'reservation_input_bytes': int(reservation_input_bytes),
# # #         'reservation_input_info': reservation_input_info,
# # #         'static_outputs_bytes': int(outputs_bytes),
# # #         'static_outputs_info': outputs_info,
# # #         'max_node_heap_bytes': int(max_node_heap_bytes),
# # #         'raw_heap_bytes': int(raw_heap_bytes),
# # #         'heap_peak_scaled': int(heap_peak_scaled),
# # #         'scale_factor': float(scale_factor),
# # #         'per_node': per_node
# # #     }

# # # # -----------------------
# # # # public: peak_total_from_onnx (updated)
# # # # -----------------------
# # # def peak_total_from_onnx(
# # #     onnx_path,
# # #     sections_path=None,
# # #     align=8,
# # #     assume_dtype='int8',
# # #     op_temp_multiplier=2.0,
# # #     conv_accum_dtype_str='INT24',
# # #     combine_mode='additive',
# # #     combine_cap_factor=1.5,
# # #     per_op_workspace_scales=None,
# # #     per_op_temp_multipliers=None,
# # #     io_stage_scale=1.5,
# # #     io_stage_cap=65536,
# # #     verbose=False,
# # #     # new args
# # #     heap_scale_factor=1.05,
# # #     ignore_param_ops=None,
# # #     base_ins_size=16384,
# # #     ins_scale=0.0,
# # #     # separate padding controls for activations and weights
# # #     act_pad: int = None,
# # #     weight_pad: int = None,
# # #     # bitwidth overrides (new)
# # #     a_bits: int = 8,
# # #     w_bits: int = 8,
# # #     b_bits: int = 8
# # # ):
# # #     """
# # #     Returns detailed dict:
# # #       { 'total_estimate': int,
# # #         'elf': {...}, 'heap': {...} }

# # #     New args:
# # #       act_pad: if int, pad last-dim of activations to this multiple when computing activation bytes
# # #       weight_pad: if int, apply padding rules for initializers/weights as specified:
# # #           - Conv-like weights: pad output-channel dim (shape[0]) to multiple of weight_pad
# # #           - Gemm/MatMul 2D weights: pad last-dim (columns) to multiple of weight_pad
# # #           - 1-D initializers (bias): inferred from consumer op (Conv -> O, Gemm/MatMul -> last-dim), else pad last-dim
# # #       a_bits: activation bits (e.g. 8)
# # #       w_bits: weight bits (e.g. 8)
# # #       b_bits: bias bits (e.g. 8)
# # #     """
# # #     # compute bytes per element (round up)
# # #     a_bpe = max(1, math.ceil(float(a_bits) / 8.0))
# # #     w_bpe = max(1, math.ceil(float(w_bits) / 8.0))
# # #     b_bpe = max(1, math.ceil(float(b_bits) / 8.0))

# # #     model = onnx.load(onnx_path)
# # #     model = infer_shapes_safe(model)

# # #     static_info = {'ram_start':0,'ram_end':0,'ram_size':0}
# # #     if sections_path:
# # #         secs = parse_sections_text(sections_path)
# # #         static_info = compute_static_ram_from_sections(secs)

# # #     inits = collect_initializers(model)
# # #     val_map = get_value_shape_and_dtype_map(model)
# # #     consumers = build_consumer_map(model)

# # #     # ----- compute weights/initializers bytes with weight_pad rules -----
# # #     total_weights_bytes_all = 0
# # #     weights_map = {}

# # #     for name, arr in inits.items():
# # #         # default element count
# # #         size_elems = int(arr.size)

# # #         # apply weight_pad rules only if weight_pad specified (int > 1)
# # #         if weight_pad and weight_pad > 1:
# # #             # figure out consumer op types for this initializer
# # #             consumer_info = consumers.get(name, [])  # list of (node_idx, op_type)
# # #             consumer_ops = {op for (_, op) in consumer_info}

# # #             is_conv_consumer = any(op in ('Conv', 'ConvTranspose') for op in consumer_ops)
# # #             is_gemm_matmul_consumer = any(op in ('Gemm', 'MatMul') for op in consumer_ops)

# # #             # if arr is multi-dim (>=2): choose rule
# # #             if getattr(arr, "ndim", 0) >= 2:
# # #                 if is_conv_consumer:
# # #                     # conv-like: align output channels (O) == arr.shape[0]
# # #                     O = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if O is None:
# # #                         # fallback: pad last dim
# # #                         last = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
# # #                         padded_last = pad_dim_to_multiple(last, weight_pad)
# # #                         if last != 0:
# # #                             size_elems = int((arr.size // last) * padded_last)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                     else:
# # #                         padded_O = pad_dim_to_multiple(O, weight_pad)
# # #                         if O != 0:
# # #                             size_elems = int((arr.size // O) * padded_O)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                 elif is_gemm_matmul_consumer:
# # #                     # Gemm/MatMul: pad last dimension (cols)
# # #                     last = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
# # #                     padded_last = pad_dim_to_multiple(last, weight_pad)
# # #                     if last != 0:
# # #                         size_elems = int((arr.size // last) * padded_last)
# # #                     else:
# # #                         size_elems = int(arr.size)
# # #                 else:
# # #                     # unknown consumer: default to pad last dimension
# # #                     last = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
# # #                     padded_last = pad_dim_to_multiple(last, weight_pad)
# # #                     if last != 0:
# # #                         size_elems = int((arr.size // last) * padded_last)
# # #                     else:
# # #                         size_elems = int(arr.size)

# # #             else:
# # #                 # 1-D initializer (bias-like)
# # #                 if is_conv_consumer:
# # #                     # bias for conv: length == O (output channels)
# # #                     L = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if L is None:
# # #                         size_elems = int(arr.size)
# # #                     else:
# # #                         padded_L = pad_dim_to_multiple(L, weight_pad)
# # #                         if L != 0:
# # #                             size_elems = int((arr.size // L) * padded_L)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                 elif is_gemm_matmul_consumer:
# # #                     # bias for gemm/matmul: pad last-dim (length)
# # #                     L = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if L is None:
# # #                         size_elems = int(arr.size)
# # #                     else:
# # #                         padded_L = pad_dim_to_multiple(L, weight_pad)
# # #                         if L != 0:
# # #                             size_elems = int((arr.size // L) * padded_L)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                 else:
# # #                     # unknown consumer: pad length
# # #                     L = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if L is None:
# # #                         size_elems = int(arr.size)
# # #                     else:
# # #                         padded_L = pad_dim_to_multiple(L, weight_pad)
# # #                         if L != 0:
# # #                             size_elems = int((arr.size // L) * padded_L)
# # #                         else:
# # #                             size_elems = int(arr.size)

# # #         # decide bpe: bias-like if 1-D else weight-like
# # #         if getattr(arr, "ndim", 0) == 1:
# # #             size_bytes = int(size_elems * b_bpe)
# # #         else:
# # #             size_bytes = int(size_elems * w_bpe)

# # #         weights_map[name] = size_bytes
# # #         total_weights_bytes_all += size_bytes

# # #     total_weights_bytes_all = int(total_weights_bytes_all)

# # #     # ----- include/ignore initializers by op usage -----
# # #     if ignore_param_ops is None:
# # #         ignore_param_ops = {'Div','Clip','Floor'}
# # #     else:
# # #         ignore_param_ops = set(ignore_param_ops)

# # #     ini_usage = {name:set() for name in inits.keys()}
# # #     for node in model.graph.node:
# # #         for inp in node.input:
# # #             if inp in ini_usage:
# # #                 ini_usage[inp].add(node.op_type)

# # #     included_weights_bytes = 0
# # #     included_weights = {}
# # #     ignored_weights_bytes = 0
# # #     ignored_weights = {}
# # #     for name, arr in inits.items():
# # #         uses = ini_usage.get(name, set())
# # #         # size for this init (from weights_map)
# # #         size_bytes = weights_map.get(name, int(arr.nbytes))
# # #         if not uses:
# # #             # treat unused initializers as included in ELF (linker may place them)
# # #             included_weights_bytes += int(size_bytes)
# # #             included_weights[name] = int(size_bytes)
# # #         else:
# # #             if all(op in ignore_param_ops for op in uses):
# # #                 ignored_weights_bytes += int(size_bytes)
# # #                 ignored_weights[name] = int(size_bytes)
# # #             else:
# # #                 included_weights_bytes += int(size_bytes)
# # #                 included_weights[name] = int(size_bytes)

# # #     # ELF ins estimate
# # #     nodes = list(model.graph.node)
# # #     num_layers_filtered = sum(1 for n in nodes if n.op_type not in ignore_param_ops)
# # #     elf_ins_bytes = int(base_ins_size + ins_scale * float(num_layers_filtered))

# # #     # ELF weights: always counted into ELF in this version
# # #     elf_weights_bytes = included_weights_bytes
# # #     elf_total = int(elf_weights_bytes + elf_ins_bytes)

# # #     # heap:
# # #     heap_info = compute_heap_peak_sequential(
# # #         model, val_map, inits,
# # #         activation_bpe=a_bpe,
# # #         weight_bpe=w_bpe,
# # #         bias_bpe=b_bpe,
# # #         align=align,
# # #         scale_factor=heap_scale_factor,
# # #         act_pad=act_pad
# # #     )

# # #     total_estimate = int(elf_total + heap_info['heap_peak_scaled'])

# # #     if verbose:
# # #         human = lambda b: f"{b/(1<<20):.3f} MB" if b >= (1<<20) else (f"{b/(1<<10):.2f} KB" if b >= 1024 else f"{b} B")
# # #         print("=== BASIC MODEL INFO ===")
# # #         print("onnx:", onnx_path)
# # #         print("num_nodes:", len(nodes), "num_initializers:", len(inits))
# # #         print()
# # #         print("=== GRAPH INPUTS/VALUES ===")
# # #         for k, v in val_map.items():
# # #             shp = v.get('shape')
# # #             dt = v.get('dtype')
# # #             if shp is not None:
# # #                 # use activation bpe to display activation bytes
# # #                 print("value:", k, " shape=", shp, "   dtype=", dt, " bytes=", tensor_size_from_shape(shp, a_bpe, pad_w_multiple=act_pad))
# # #         print()
# # #         print("=== PER-NODE SHAPE / SIZE REPORT (execution order) ===")
# # #         for n in heap_info['per_node']:
# # #             print(f"node[{n['node_idx']}] {n['op_type']} name={n['node_name']} node_heap={n['node_heap_bytes']} counted={n.get('node_counted', False)}")
# # #             for inp in n['inputs']:
# # #                 tag = "INIT" if inp.get('is_initializer') else "ACT"
# # #                 print("  in:", inp.get('name'), tag, " shape=", inp.get('shape'), " bytes_orig=", inp.get('bytes_orig'), " bytes_aligned=", inp.get('bytes_aligned'))
# # #             for out in n['outputs']:
# # #                 print("  out:", out.get('name'), " shape=", out.get('shape'), " bytes_orig=", out.get('bytes_orig'), " bytes_aligned=", out.get('bytes_aligned'))
# # #             print()

# # #         print("=== ELF/WEIGHTS/INS ESTIMATE ===")
# # #         print("total_weights_all (by bits override):", total_weights_bytes_all, human(total_weights_bytes_all))
# # #         print("included_weights_bytes (counted):", elf_weights_bytes, human(elf_weights_bytes))
# # #         print("ignored_weights_bytes:", ignored_weights_bytes, human(ignored_weights_bytes))
# # #         print("elf_ins_bytes:", elf_ins_bytes, human(elf_ins_bytes))
# # #         print("elf_total (weights+ins):", elf_total, human(elf_total))
# # #         print()
# # #         print("=== HEAP ESTIMATE (simplified rule) ===")
# # #         print("reservation_input_bytes (IFM):", heap_info.get('reservation_input_bytes', 0), human(heap_info.get('reservation_input_bytes', 0)))
# # #         print("static_outputs_bytes (OFM):", heap_info.get('static_outputs_bytes', 0), human(heap_info.get('static_outputs_bytes', 0)))
# # #         print("max_node_heap_bytes (max middle OFM):", heap_info.get('max_node_heap_bytes', 0), human(heap_info.get('max_node_heap_bytes', 0)))
# # #         print("raw_heap_bytes (reservation_max + outputs):", heap_info.get('raw_heap_bytes', 0), human(heap_info.get('raw_heap_bytes', 0)))
# # #         print("heap_scale_factor:", heap_info.get('scale_factor'))
# # #         print("heap_peak_scaled:", heap_info.get('heap_peak_scaled', 0), human(heap_info.get('heap_peak_scaled', 0)))
# # #         print()
# # #         print("=== FINAL ===")
# # #         print("total_estimate (elf + heap_peak):", total_estimate, human(total_estimate))

# # #         return {
# # #             'total_estimate': int(total_estimate),
# # #             'elf': {
# # #                 'weights_all_bytes': int(total_weights_bytes_all),
# # #                 'weights_counted_bytes': int(elf_weights_bytes),
# # #                 'weights_ignored_bytes': int(ignored_weights_bytes),
# # #                 'included_weights_map': included_weights,
# # #                 'ignored_weights_map': ignored_weights,
# # #                 'ins_bytes': int(elf_ins_bytes),
# # #                 'elf_total_bytes': int(elf_total),
# # #                 'num_layers_filtered': int(num_layers_filtered)
# # #             },
# # #             'heap': heap_info
# # #         }

# # #     else:
# # #         human = lambda b: f"{b/(1<<20):.3f} MB" if b >= (1<<20) else (f"{b/(1<<10):.2f} KB" if b >= 1024 else f"{b} B")
# # #         # print("elf_total:", elf_total, human(elf_total),
# # #         #       "heap_peak_scaled:", heap_info['heap_peak_scaled'], human(heap_info['heap_peak_scaled']),
# # #         #       "total:", total_estimate, human(total_estimate))
# # #         return {
# # #             'total_estimate': int(total_estimate),
# # #             'elf': {
# # #                 'weights_all_bytes': int(total_weights_bytes_all),
# # #                 'weights_counted_bytes': int(elf_weights_bytes),
# # #                 'weights_ignored_bytes': int(ignored_weights_bytes),
# # #                 'included_weights_map': included_weights,
# # #                 'ignored_weights_map': ignored_weights,
# # #                 'ins_bytes': int(elf_ins_bytes),
# # #                 'elf_total_bytes': int(elf_total),
# # #                 'num_layers_filtered': int(num_layers_filtered)
# # #             },
# # #             'heap': heap_info
# # #         }

# # # # ---------------- CLI -------------
# # # if __name__ == "__main__":
# # #     import argparse, pprint
# # #     p = argparse.ArgumentParser()
# # #     p.add_argument('--onnx', required=True)
# # #     p.add_argument('--sections', required=False)
# # #     p.add_argument('--verbose', action='store_true')
# # #     p.add_argument('--heap-scale', type=float, default=1.05, help='heap scaling factor (safety margin)')
# # #     p.add_argument('--base-ins', type=float, default=30000.0, help='base ins bytes for ELF estimate')
# # #     p.add_argument('--ins-scale', type=float, default=0.0, help='ins bytes per layer scale')
# # #     p.add_argument('--assume-dtype', choices=['int8','float32'], default='int8')
# # #     p.add_argument('--act-pad', type=int, default=None, help='pad last dimension (W) for activations to this multiple (if provided)')
# # #     p.add_argument('--weight-pad', type=int, default=None, help='pad rules for initializers/weights to this multiple (if provided); conv uses O, gemm/matmul uses last-dim')
# # #     p.add_argument('--a-bits', type=int, default=8, help='activation bits (default 8)')
# # #     p.add_argument('--w-bits', type=int, default=8, help='weight bits (default 8)')
# # #     p.add_argument('--b-bits', type=int, default=8, help='bias bits (default 8)')
# # #     args = p.parse_args()

# # #     res = peak_total_from_onnx(
# # #         args.onnx,
# # #         sections_path=args.sections,
# # #         verbose=args.verbose,
# # #         heap_scale_factor=args.heap_scale,
# # #         base_ins_size=args.base_ins,
# # #         ins_scale=args.ins_scale,
# # #         assume_dtype=args.assume_dtype,
# # #         act_pad=args.act_pad,
# # #         weight_pad=args.weight_pad,
# # #         a_bits=args.a_bits,
# # #         w_bits=args.w_bits,
# # #         b_bits=args.b_bits
# # #     )

# # #     if args.verbose:
# # #         pprint.pprint(res)


# # # """
# # # Lightweight peak-memory utility.
# # #
# # # Key changes in this version:
# # #  - Activation padding controlled by --act-pad (only used if passed as int).
# # #  - Weight/bias padding controlled by --weight-pad (only used if passed as int).
# # #    * For Conv-like weights: alignment dimension = output channels (O, weight.shape[0]).
# # #    * For Gemm/MatMul (2D) weights: alignment dimension = last dimension (W/cols).
# # #    * For 1-D initializers (bias): alignment rule inferred from consumer op (Conv -> O, Gemm/MatMul -> last-dim),
# # #      otherwise fall back to last-dim padding.
# # #  - Heap peak computed by simplified rule:
# # #      reservation_input = sum(graph.input activations, pad last-dim if act_pad)
# # #      outputs_bytes = sum(graph.output activations, pad last-dim if act_pad)
# # #      max_middle_output = max(node outputs) (skip small ops)
# # #      raw_heap = max(reservation_input, max_middle_output) + outputs_bytes
# # #  - Small ops (Div/Clip/Floor/Round) are skipped from middle-output consideration.
# # #  - Default instruction reserve (base_ins_size) is 16384 (16KB).
# # #  - Default heap scale factor 1.05.
# # #  - Activation / Weight / Bias bitwidth overrides: A_bits, W_bits, B_bits (default 8).
# # # """
# # # import math
# # # from collections import defaultdict
# # #
# # # import onnx
# # # import numpy as np
# # # from onnx import numpy_helper, mapping, TensorProto, shape_inference
# # #
# # # # -----------------------
# # # # helpers
# # # # -----------------------
# # # def bytes_of_dtype(tensor_type):
# # #     # accepts TensorProto enum int, or string name
# # #     if isinstance(tensor_type, str):
# # #         name = tensor_type.strip().upper()
# # #         return {
# # #             'INT8':1,'UINT8':1,'INT16':2,'UINT16':2,
# # #             'INT24':3,'INT32':4,'INT64':8,
# # #             'FLOAT16':2,'FLOAT32':4,'FLOAT':4
# # #         }.get(name, 4)
# # #     # expect integer enum from TensorProto.*
# # #     return {
# # #         TensorProto.FLOAT:4, TensorProto.FLOAT16:2,
# # #         TensorProto.UINT8:1, TensorProto.INT8:1,
# # #         TensorProto.UINT16:2, TensorProto.INT16:2,
# # #         TensorProto.INT32:4, TensorProto.INT64:8,
# # #         TensorProto.DOUBLE:8, TensorProto.BOOL:1
# # #     }.get(tensor_type, 4)
# # #
# # # def align_up(x, align):
# # #     if align == 0:
# # #         return x
# # #     return ((x + align - 1) // align) * align
# # #
# # # def pad_dim_to_multiple(x, mult):
# # #     if mult is None or mult <= 1:
# # #         return x
# # #     if x is None:
# # #         return x
# # #     return int(((int(x) + mult - 1) // mult) * mult)
# # #
# # # def tensor_size_from_shape(shape, bpe, pad_w_multiple=None):
# # #     """
# # #     shape: iterable (e.g. [N,C,H,W] or [C,H,W] or [N,W] etc.), may contain None.
# # #     bpe: bytes per element (int)
# # #     pad_w_multiple: if not None and len(shape) >= 2, pad last dimension (W) to this multiple
# # #     """
# # #     if not shape:
# # #         return 0
# # #     prod = 1
# # #     shp = list(shape)
# # #     # pad last dimension (assume last dim is W if padding requested)
# # #     if pad_w_multiple and len(shp) >= 2:
# # #         w = shp[-1] if shp[-1] is not None else 1
# # #         shp[-1] = pad_dim_to_multiple(w, pad_w_multiple)
# # #     for d in shp:
# # #         prod *= int(d if d is not None else 1)
# # #     return prod * int(bpe)
# # #
# # # def parse_sections_text(path):
# # #     sections = []
# # #     with open(path, 'r', encoding='utf-8') as f:
# # #         for line in f:
# # #             line = line.strip()
# # #             parts = line.split()
# # #             if len(parts) < 7:
# # #                 continue
# # #             if parts[0].startswith('[') and len(parts) >= 7:
# # #                 try:
# # #                     name = parts[1]
# # #                     typ = parts[2]
# # #                     addr = int(parts[3], 16)
# # #                     size = int(parts[6], 16)
# # #                     sections.append({'name': name, 'type': typ, 'addr': addr, 'size': size, 'raw': line})
# # #                 except Exception:
# # #                     continue
# # #     return sections
# # #
# # # def compute_static_ram_from_sections(sections, ignore_names=None):
# # #     if ignore_names is None:
# # #         ignore_names = {'.symtab', '.strtab', '.shstrtab', '', '.comment', 'NULL'}
# # #     runtime = []
# # #     for s in sections:
# # #         if s['addr'] == 0:
# # #             continue
# # #         if s['name'] in ignore_names:
# # #             continue
# # #         runtime.append(s)
# # #     if not runtime:
# # #         return {'ram_start': 0, 'ram_end': 0, 'ram_size': 0}
# # #     min_addr = min(s['addr'] for s in runtime)
# # #     max_end = max(s['addr'] + s['size'] for s in runtime)
# # #     ram_size = max_end - min_addr
# # #     return {'ram_start': min_addr, 'ram_end': max_end, 'ram_size': ram_size}
# # #
# # # def infer_shapes_safe(model):
# # #     try:
# # #         return shape_inference.infer_shapes(model)
# # #     except Exception:
# # #         return model
# # #
# # # def collect_initializers(model):
# # #     inits = {}
# # #     for t in model.graph.initializer:
# # #         inits[t.name] = numpy_helper.to_array(t)
# # #     return inits
# # #
# # # def get_value_shape_and_dtype_map(model):
# # #     """
# # #     Build a map name -> {shape: [...], dtype: TensorProto.*}
# # #     Ensures inputs/outputs/value_info/initializers are covered.
# # #     """
# # #     info = {}
# # #     def record(vi):
# # #         name = vi.name
# # #         try:
# # #             tensor_type = vi.type.tensor_type
# # #             elem = tensor_type.elem_type
# # #             shape = [d.dim_value if d.dim_value > 0 else None for d in tensor_type.shape.dim]
# # #             info[name] = {'shape': shape, 'dtype': elem}
# # #         except Exception:
# # #             pass
# # #     for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
# # #         record(vi)
# # #     for ini in model.graph.initializer:
# # #         arr = numpy_helper.to_array(ini)
# # #         info.setdefault(ini.name, {})['shape'] = list(arr.shape)
# # #         info.setdefault(ini.name, {})['dtype'] = mapping.NP_TYPE_TO_TENSOR_TYPE.get(arr.dtype, None)
# # #     return info
# # #
# # # def build_consumer_map(model):
# # #     consumers = defaultdict(list)
# # #     for idx, node in enumerate(model.graph.node):
# # #         for inp in node.input:
# # #             consumers[inp].append((idx, node.op_type))
# # #     return consumers
# # #
# # # # -----------------------
# # # # Simulated heap based on rule: heap = max(reservation_input, max_middle_output) + outputs_bytes
# # # # (only outputs counted per-node; small ops skipped)
# # # # -----------------------
# # # def compute_heap_peak_sequential(model, val_map, inits,
# # #                                  activation_bpe=1,
# # #                                  weight_bpe=1,
# # #                                  bias_bpe=1,
# # #                                  align=8,
# # #                                  scale_factor=1.05,
# # #                                  act_pad=None,
# # #                                  skip_small_ops=None):
# # #     """
# # #     New heap rule:
# # #       - reservation_input_bytes = sum over model.graph.input (last-dim padded if act_pad)
# # #       - outputs_bytes = sum over model.graph.output (last-dim padded if act_pad)
# # #       - for each node: compute sum(outputs aligned) (skip ops in skip_small_ops)
# # #       - max_middle_output = max of node outputs (counted nodes)
# # #       - raw_heap = max(reservation_input_bytes, max_middle_output) + outputs_bytes
# # #       - heap_peak_scaled = raw_heap * scale_factor
# # #
# # #     act_pad: if int, will pad last-dim of activations to this multiple when computing activation bytes.
# # #     """
# # #     if skip_small_ops is None:
# # #         skip_small_ops = {'Div', 'Clip', 'Floor', 'Round'}
# # #
# # #     # helper to build full tensor info given a tensor name
# # #     def tensor_bytes_info_by_name(name):
# # #         info = val_map.get(name, {})
# # #         shp = info.get('shape', None)
# # #         # dtype may be present, but we override by activation_bpe for activations
# # #         bpe = int(activation_bpe)
# # #         bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_pad)
# # #         bytes_aligned = align_up(int(bytes_orig), align)
# # #         return {
# # #             'name': name,
# # #             'shape': shp,
# # #             'dtype': info.get('dtype', None),
# # #             'bpe': int(bpe),
# # #             'bytes_orig': int(bytes_orig),
# # #             'bytes_aligned': int(bytes_aligned)
# # #         }
# # #
# # #     # 1) reservation_input_bytes (A): sum over model.graph.input
# # #     reservation_input_bytes = 0
# # #     reservation_input_info = []
# # #     for vi in model.graph.input:
# # #         if vi.name in inits:
# # #             continue  # skip initializers; already counted in ELF
# # #         info = tensor_bytes_info_by_name(vi.name)
# # #         reservation_input_info.append(info)
# # #         reservation_input_bytes += info['bytes_aligned']
# # #
# # #     # 2) outputs_bytes (OFM): sum over model.graph.output
# # #     outputs_bytes = 0
# # #     outputs_info = []
# # #     for vo in model.graph.output:
# # #         info = tensor_bytes_info_by_name(vo.name)
# # #         outputs_info.append(info)
# # #         outputs_bytes += info['bytes_aligned']
# # #
# # #     # 3) per-node outputs; compute max_middle_output (skip small ops)
# # #     nodes = list(model.graph.node)
# # #     per_node = []
# # #     max_middle_output = 0
# # #
# # #     init_names = set(inits.keys())
# # #
# # #     for idx, node in enumerate(nodes):
# # #         op = node.op_type
# # #         # compute outputs info for this node
# # #         outputs_info_node = []
# # #         outputs_sum = 0
# # #         for out in node.output:
# # #             if not out:
# # #                 continue
# # #             # For outputs (activations), use activation_bpe and act_pad
# # #             v = val_map.get(out, {})
# # #             shp = v.get('shape', None)
# # #             bpe = int(activation_bpe)
# # #             bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_pad)
# # #             bytes_aligned = align_up(int(bytes_orig), align)
# # #             outputs_info_node.append({
# # #                 'name': out,
# # #                 'shape': shp,
# # #                 'dtype': v.get('dtype', None),
# # #                 'bpe': int(bpe),
# # #                 'bytes_orig': int(bytes_orig),
# # #                 'bytes_aligned': int(bytes_aligned)
# # #             })
# # #             outputs_sum += bytes_aligned
# # #
# # #         counted = True
# # #         if op in skip_small_ops:
# # #             counted = False
# # #             node_counted_value = 0
# # #         else:
# # #             node_counted_value = outputs_sum
# # #             if node_counted_value > max_middle_output:
# # #                 max_middle_output = node_counted_value
# # #
# # #         # build inputs info for verbose-safe prints (initializers marked and set bytes=0 for heap view)
# # #         inputs_info = []
# # #         for inp in node.input:
# # #             if not inp:
# # #                 continue
# # #             if inp in init_names:
# # #                 # initializer: include shape/dtype if available but mark zero bytes for heap accounting
# # #                 v = val_map.get(inp, {})
# # #                 shp = v.get('shape', None)
# # #                 # choose bpe for initializers: bias if 1-D else weight
# # #                 arr = inits.get(inp)
# # #                 if arr is not None and arr.ndim == 1:
# # #                     bpe_init = int(bias_bpe)
# # #                 else:
# # #                     bpe_init = int(weight_bpe)
# # #                 inputs_info.append({
# # #                     'name': inp,
# # #                     'shape': shp,
# # #                     'dtype': v.get('dtype', None),
# # #                     'bpe': int(bpe_init),
# # #                     'bytes_orig': 0,
# # #                     'bytes_aligned': 0,
# # #                     'is_initializer': True
# # #                 })
# # #             else:
# # #                 v = val_map.get(inp, {})
# # #                 shp = v.get('shape', None)
# # #                 bpe_act = int(activation_bpe)
# # #                 bytes_orig = tensor_size_from_shape(shp, bpe_act, pad_w_multiple=act_pad)
# # #                 inputs_info.append({
# # #                     'name': inp,
# # #                     'shape': shp,
# # #                     'dtype': v.get('dtype', None),
# # #                     'bpe': int(bpe_act),
# # #                     'bytes_orig': int(bytes_orig),
# # #                     'bytes_aligned': int(align_up(int(bytes_orig), align)),
# # #                     'is_initializer': False
# # #                 })
# # #
# # #         per_node.append({
# # #             'node_idx': idx,
# # #             'op_type': op,
# # #             'node_name': (node.name if node.name else f'node_{idx}'),
# # #             'inputs': inputs_info,
# # #             'outputs': outputs_info_node,
# # #             'node_output_bytes': int(outputs_sum),
# # #             'node_counted': bool(counted),
# # #             'node_heap_bytes': int(node_counted_value),
# # #         })
# # #
# # #     # 4) combine according to rule: raw_heap = max(reservation_input_bytes, max_middle_output) + outputs_bytes
# # #     raw_heap_bytes = int(max(reservation_input_bytes, max_middle_output) + outputs_bytes)
# # #     max_node_heap_bytes = int(max_middle_output)
# # #     heap_peak_scaled = int(raw_heap_bytes * float(scale_factor))
# # #
# # #     return {
# # #         'reservation_input_bytes': int(reservation_input_bytes),
# # #         'reservation_input_info': reservation_input_info,
# # #         'static_outputs_bytes': int(outputs_bytes),
# # #         'static_outputs_info': outputs_info,
# # #         'max_node_heap_bytes': int(max_node_heap_bytes),
# # #         'raw_heap_bytes': int(raw_heap_bytes),
# # #         'heap_peak_scaled': int(heap_peak_scaled),
# # #         'scale_factor': float(scale_factor),
# # #         'per_node': per_node
# # #     }
# # #
# # # # -----------------------
# # # # public: peak_total_from_onnx (updated)
# # # # -----------------------
# # # def peak_total_from_onnx(
# # #     onnx_path,
# # #     sections_path=None,
# # #     align=8,
# # #     assume_dtype='int8',
# # #     op_temp_multiplier=2.0,
# # #     conv_accum_dtype_str='INT24',
# # #     combine_mode='additive',
# # #     combine_cap_factor=1.5,
# # #     per_op_workspace_scales=None,
# # #     per_op_temp_multipliers=None,
# # #     io_stage_scale=1.5,
# # #     io_stage_cap=65536,
# # #     verbose=False,
# # #     # new args
# # #     heap_scale_factor=1.05,
# # #     ignore_param_ops=None,
# # #     base_ins_size=16384,
# # #     ins_scale=0.0,
# # #     # separate padding controls for activations and weights
# # #     act_pad: int = None,
# # #     weight_pad: int = None,
# # #     # bitwidth overrides (new)
# # #     a_bits: int = 8,
# # #     w_bits: int = 8,
# # #     b_bits: int = 8
# # # ):
# # #     """
# # #     Returns detailed dict:
# # #       { 'total_estimate': int,
# # #         'elf': {...}, 'heap': {...} }
# # #
# # #     New args:
# # #       act_pad: if int, pad last-dim of activations to this multiple when computing activation bytes
# # #       weight_pad: if int, apply padding rules for initializers/weights as specified:
# # #           - Conv-like weights: pad output-channel dim (shape[0]) to multiple of weight_pad
# # #           - Gemm/MatMul 2D weights: pad last-dim (columns) to multiple of weight_pad
# # #           - 1-D initializers (bias): inferred from consumer op (Conv -> O, Gemm/MatMul -> last-dim), else pad last-dim
# # #       a_bits: activation bits (e.g. 8)
# # #       w_bits: weight bits (e.g. 8)
# # #       b_bits: bias bits (e.g. 8)
# # #     """
# # #     # compute bytes per element (round up)
# # #     a_bpe = max(1, math.ceil(float(a_bits) / 8.0))
# # #     w_bpe = max(1, math.ceil(float(w_bits) / 8.0))
# # #     b_bpe = max(1, math.ceil(float(b_bits) / 8.0))
# # #
# # #     model = onnx.load(onnx_path)
# # #     model = infer_shapes_safe(model)
# # #
# # #     static_info = {'ram_start':0,'ram_end':0,'ram_size':0}
# # #     if sections_path:
# # #         secs = parse_sections_text(sections_path)
# # #         static_info = compute_static_ram_from_sections(secs)
# # #
# # #     inits = collect_initializers(model)
# # #     val_map = get_value_shape_and_dtype_map(model)
# # #     consumers = build_consumer_map(model)
# # #
# # #     # ----- compute weights/initializers bytes with weight_pad rules -----
# # #     total_weights_bytes_all = 0
# # #     weights_map = {}
# # #
# # #     for name, arr in inits.items():
# # #         # default element count
# # #         size_elems = int(arr.size)
# # #
# # #         # apply weight_pad rules only if weight_pad specified (int > 1)
# # #         if weight_pad and weight_pad > 1:
# # #             # figure out consumer op types for this initializer
# # #             consumer_info = consumers.get(name, [])  # list of (node_idx, op_type)
# # #             consumer_ops = {op for (_, op) in consumer_info}
# # #
# # #             is_conv_consumer = any(op in ('Conv', 'ConvTranspose') for op in consumer_ops)
# # #             is_gemm_matmul_consumer = any(op in ('Gemm', 'MatMul') for op in consumer_ops)
# # #
# # #             # if arr is multi-dim (>=2): choose rule
# # #             if getattr(arr, "ndim", 0) >= 2:
# # #                 if is_conv_consumer:
# # #                     # conv-like: align output channels (O) == arr.shape[0]
# # #                     O = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if O is None:
# # #                         # fallback: pad last dim
# # #                         last = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
# # #                         padded_last = pad_dim_to_multiple(last, weight_pad)
# # #                         if last != 0:
# # #                             size_elems = int((arr.size // last) * padded_last)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                     else:
# # #                         padded_O = pad_dim_to_multiple(O, weight_pad)
# # #                         if O != 0:
# # #                             size_elems = int((arr.size // O) * padded_O)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                 elif is_gemm_matmul_consumer:
# # #                     # Gemm/MatMul: pad last dimension (cols)
# # #                     last = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
# # #                     padded_last = pad_dim_to_multiple(last, weight_pad)
# # #                     if last != 0:
# # #                         size_elems = int((arr.size // last) * padded_last)
# # #                     else:
# # #                         size_elems = int(arr.size)
# # #                 else:
# # #                     # unknown consumer: default to pad last dimension
# # #                     last = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
# # #                     padded_last = pad_dim_to_multiple(last, weight_pad)
# # #                     if last != 0:
# # #                         size_elems = int((arr.size // last) * padded_last)
# # #                     else:
# # #                         size_elems = int(arr.size)
# # #
# # #             else:
# # #                 # 1-D initializer (bias-like)
# # #                 if is_conv_consumer:
# # #                     # bias for conv: length == O (output channels)
# # #                     L = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if L is None:
# # #                         size_elems = int(arr.size)
# # #                     else:
# # #                         padded_L = pad_dim_to_multiple(L, weight_pad)
# # #                         if L != 0:
# # #                             size_elems = int((arr.size // L) * padded_L)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                 elif is_gemm_matmul_consumer:
# # #                     # bias for gemm/matmul: pad last-dim (length)
# # #                     L = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if L is None:
# # #                         size_elems = int(arr.size)
# # #                     else:
# # #                         padded_L = pad_dim_to_multiple(L, weight_pad)
# # #                         if L != 0:
# # #                             size_elems = int((arr.size // L) * padded_L)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #                 else:
# # #                     # unknown consumer: pad length
# # #                     L = int(arr.shape[0]) if arr.shape[0] is not None else None
# # #                     if L is None:
# # #                         size_elems = int(arr.size)
# # #                     else:
# # #                         padded_L = pad_dim_to_multiple(L, weight_pad)
# # #                         if L != 0:
# # #                             size_elems = int((arr.size // L) * padded_L)
# # #                         else:
# # #                             size_elems = int(arr.size)
# # #
# # #         # decide bpe: bias-like if 1-D else weight-like
# # #         if getattr(arr, "ndim", 0) == 1:
# # #             size_bytes = int(size_elems * b_bpe)
# # #         else:
# # #             size_bytes = int(size_elems * w_bpe)
# # #
# # #         weights_map[name] = size_bytes
# # #         total_weights_bytes_all += size_bytes
# # #
# # #     total_weights_bytes_all = int(total_weights_bytes_all)
# # #
# # #     # ----- include/ignore initializers by op usage -----
# # #     if ignore_param_ops is None:
# # #         ignore_param_ops = {'Div','Clip','Floor'}
# # #     else:
# # #         ignore_param_ops = set(ignore_param_ops)
# # #
# # #     ini_usage = {name:set() for name in inits.keys()}
# # #     for node in model.graph.node:
# # #         for inp in node.input:
# # #             if inp in ini_usage:
# # #                 ini_usage[inp].add(node.op_type)
# # #
# # #     included_weights_bytes = 0
# # #     included_weights = {}
# # #     ignored_weights_bytes = 0
# # #     ignored_weights = {}
# # #     for name, arr in inits.items():
# # #         uses = ini_usage.get(name, set())
# # #         # size for this init (from weights_map)
# # #         size_bytes = weights_map.get(name, int(arr.nbytes))
# # #         if not uses:
# # #             # treat unused initializers as included in ELF (linker may place them)
# # #             included_weights_bytes += int(size_bytes)
# # #             included_weights[name] = int(size_bytes)
# # #         else:
# # #             if all(op in ignore_param_ops for op in uses):
# # #                 ignored_weights_bytes += int(size_bytes)
# # #                 ignored_weights[name] = int(size_bytes)
# # #             else:
# # #                 included_weights_bytes += int(size_bytes)
# # #                 included_weights[name] = int(size_bytes)
# # #
# # #     # ELF ins estimate
# # #     nodes = list(model.graph.node)
# # #     num_layers_filtered = sum(1 for n in nodes if n.op_type not in ignore_param_ops)
# # #     elf_ins_bytes = int(base_ins_size + ins_scale * float(num_layers_filtered))
# # #
# # #     # ELF weights: always counted into ELF in this version
# # #     elf_weights_bytes = included_weights_bytes
# # #     elf_total = int(elf_weights_bytes + elf_ins_bytes)
# # #
# # #     # heap:
# # #     heap_info = compute_heap_peak_sequential(
# # #         model, val_map, inits,
# # #         activation_bpe=a_bpe,
# # #         weight_bpe=w_bpe,
# # #         bias_bpe=b_bpe,
# # #         align=align,
# # #         scale_factor=heap_scale_factor,
# # #         act_pad=act_pad
# # #     )
# # #
# # #     total_estimate = int(elf_total + heap_info['heap_peak_scaled'])
# # #
# # #     if verbose:
# # #         human = lambda b: f"{b/(1<<20):.3f} MB" if b >= (1<<20) else (f"{b/(1<<10):.2f} KB" if b >= 1024 else f"{b} B")
# # #         print("=== BASIC MODEL INFO ===")
# # #         print("onnx:", onnx_path)
# # #         print("num_nodes:", len(nodes), "num_initializers:", len(inits))
# # #         print()
# # #         print("=== GRAPH INPUTS/VALUES ===")
# # #         for k, v in val_map.items():
# # #             shp = v.get('shape')
# # #             dt = v.get('dtype')
# # #             if shp is not None:
# # #                 # use activation bpe to display activation bytes
# # #                 print("value:", k, " shape=", shp, "   dtype=", dt, " bytes=", tensor_size_from_shape(shp, a_bpe, pad_w_multiple=act_pad))
# # #         print()
# # #         print("=== PER-NODE SHAPE / SIZE REPORT (execution order) ===")
# # #         for n in heap_info['per_node']:
# # #             print(f"node[{n['node_idx']}] {n['op_type']} name={n['node_name']} node_heap={n['node_heap_bytes']} counted={n.get('node_counted', False)}")
# # #             for inp in n['inputs']:
# # #                 tag = "INIT" if inp.get('is_initializer') else "ACT"
# # #                 print("  in:", inp.get('name'), tag, " shape=", inp.get('shape'), " bytes_orig=", inp.get('bytes_orig'), " bytes_aligned=", inp.get('bytes_aligned'))
# # #             for out in n['outputs']:
# # #                 print("  out:", out.get('name'), " shape=", out.get('shape'), " bytes_orig=", out.get('bytes_orig'), " bytes_aligned=", out.get('bytes_aligned'))
# # #             print()
# # #
# # #         print("=== ELF/WEIGHTS/INS ESTIMATE ===")
# # #         print("total_weights_all (by bits override):", total_weights_bytes_all, human(total_weights_bytes_all))
# # #         print("included_weights_bytes (counted):", elf_weights_bytes, human(elf_weights_bytes))
# # #         print("ignored_weights_bytes:", ignored_weights_bytes, human(ignored_weights_bytes))
# # #         print("elf_ins_bytes:", elf_ins_bytes, human(elf_ins_bytes))
# # #         print("elf_total (weights+ins):", elf_total, human(elf_total))
# # #         print()
# # #         print("=== HEAP ESTIMATE (simplified rule) ===")
# # #         print("reservation_input_bytes (IFM):", heap_info.get('reservation_input_bytes', 0), human(heap_info.get('reservation_input_bytes', 0)))
# # #         print("static_outputs_bytes (OFM):", heap_info.get('static_outputs_bytes', 0), human(heap_info.get('static_outputs_bytes', 0)))
# # #         print("max_node_heap_bytes (max middle OFM):", heap_info.get('max_node_heap_bytes', 0), human(heap_info.get('max_node_heap_bytes', 0)))
# # #         print("raw_heap_bytes (reservation_max + outputs):", heap_info.get('raw_heap_bytes', 0), human(heap_info.get('raw_heap_bytes', 0)))
# # #         print("heap_scale_factor:", heap_info.get('scale_factor'))
# # #         print("heap_peak_scaled:", heap_info.get('heap_peak_scaled', 0), human(heap_info.get('heap_peak_scaled', 0)))
# # #         print()
# # #         print("=== FINAL ===")
# # #         print("total_estimate (elf + heap_peak):", total_estimate, human(total_estimate))
# # #
# # #         return {
# # #             'total_estimate': int(total_estimate),
# # #             'elf': {
# # #                 'weights_all_bytes': int(total_weights_bytes_all),
# # #                 'weights_counted_bytes': int(elf_weights_bytes),
# # #                 'weights_ignored_bytes': int(ignored_weights_bytes),
# # #                 'included_weights_map': included_weights,
# # #                 'ignored_weights_map': ignored_weights,
# # #                 'ins_bytes': int(elf_ins_bytes),
# # #                 'elf_total_bytes': int(elf_total),
# # #                 'num_layers_filtered': int(num_layers_filtered)
# # #             },
# # #             'heap': heap_info
# # #         }
# # #
# # #     else:
# # #         human = lambda b: f"{b/(1<<20):.3f} MB" if b >= (1<<20) else (f"{b/(1<<10):.2f} KB" if b >= 1024 else f"{b} B")
# # #         # print("elf_total:", elf_total, human(elf_total),
# # #         #       "heap_peak_scaled:", heap_info['heap_peak_scaled'], human(heap_info['heap_peak_scaled']),
# # #         #       "total:", total_estimate, human(total_estimate))
# # #         return {
# # #             'total_estimate': int(total_estimate),
# # #             'elf': {
# # #                 'weights_all_bytes': int(total_weights_bytes_all),
# # #                 'weights_counted_bytes': int(elf_weights_bytes),
# # #                 'weights_ignored_bytes': int(ignored_weights_bytes),
# # #                 'included_weights_map': included_weights,
# # #                 'ignored_weights_map': ignored_weights,
# # #                 'ins_bytes': int(elf_ins_bytes),
# # #                 'elf_total_bytes': int(elf_total),
# # #                 'num_layers_filtered': int(num_layers_filtered)
# # #             },
# # #             'heap': heap_info
# # #         }
# # #
# # # # ---------------- CLI -------------
# # # if __name__ == "__main__":
# # #     import argparse, pprint
# # #     p = argparse.ArgumentParser()
# # #     p.add_argument('--onnx', required=True)
# # #     p.add_argument('--sections', required=False)
# # #     p.add_argument('--verbose', action='store_true')
# # #     p.add_argument('--heap-scale', type=float, default=1.05, help='heap scaling factor (safety margin)')
# # #     p.add_argument('--base-ins', type=float, default=30000.0, help='base ins bytes for ELF estimate')
# # #     p.add_argument('--ins-scale', type=float, default=0.0, help='ins bytes per layer scale')
# # #     p.add_argument('--assume-dtype', choices=['int8','float32'], default='int8')
# # #     p.add_argument('--act-pad', type=int, default=None, help='pad last dimension (W) for activations to this multiple (if provided)')
# # #     p.add_argument('--weight-pad', type=int, default=None, help='pad rules for initializers/weights to this multiple (if provided); conv uses O, gemm/matmul uses last-dim')
# # #     p.add_argument('--a-bits', type=int, default=8, help='activation bits (default 8)')
# # #     p.add_argument('--w-bits', type=int, default=8, help='weight bits (default 8)')
# # #     p.add_argument('--b-bits', type=int, default=8, help='bias bits (default 8)')
# # #     args = p.parse_args()
# # #
# # #     res = peak_total_from_onnx(
# # #         args.onnx,
# # #         sections_path=args.sections,
# # #         verbose=args.verbose,
# # #         heap_scale_factor=args.heap_scale,
# # #         base_ins_size=args.base_ins,
# # #         ins_scale=args.ins_scale,
# # #         assume_dtype=args.assume_dtype,
# # #         act_pad=args.act_pad,
# # #         weight_pad=args.weight_pad,
# # #         a_bits=args.a_bits,
# # #         w_bits=args.w_bits,
# # #         b_bits=args.b_bits
# # #     )
# # #
# # #     if args.verbose:
# # #         pprint.pprint(res)


# # #!/usr/bin/env python3
# # # -*- coding: utf-8 -*-

# # """
# # ONNX peak memory estimator (runtime-style SRAM peak).

# # Core rules:
# # 1) graph.input buffers are allocated first and kept alive until the end.
# #    - input IFM only applies W-dimension padding to 16.
# # 2) For each operator:
# #    - allocate a temporary IFM scratch buffer for its activation inputs
# #    - for Conv/ConvTranspose/MaxPool/AveragePool, apply op pads to spatial dims first
# #    - then pad W to 16
# #    - allocate OFM for node outputs
# #    - free IFM scratch after the node
# #    - free any non-graph-output activation tensors whose last use ends here
# # 3) graph.output tensors are kept until the end, then freed.
# # 4) kernel / bias / initializers do NOT participate in SRAM peak.
# # 5) activation bytes are controlled by assume_dtype:
# #    - int8  -> 1 byte/elem
# #    - float32 -> 4 bytes/elem
# # 6) base_ins_size / ins_scale are kept as a separate estimate path.
# #    - ins_bytes = base_ins_size * ins_scale
# # """

# # import argparse
# # import pprint
# # from collections import defaultdict

# # import onnx
# # from onnx import shape_inference


# # # -----------------------
# # # helpers
# # # -----------------------
# # def align_up(x, align):
# #     if align == 0:
# #         return x
# #     return ((x + align - 1) // align) * align


# # def pad_dim_to_multiple(x, mult):
# #     if mult is None or mult <= 1:
# #         return x
# #     if x is None:
# #         return x
# #     x = int(x)
# #     return int(((x + mult - 1) // mult) * mult)


# # def assume_dtype_to_bpe(assume_dtype: str) -> int:
# #     dt = str(assume_dtype).strip().lower()
# #     if dt in ("int8", "uint8"):
# #         return 1
# #     if dt in ("float32", "fp32", "float"):
# #         return 4
# #     raise ValueError(f"Unsupported assume_dtype: {assume_dtype}")


# # def tensor_size_from_shape(shape, bpe, pad_w_multiple=None):
# #     """
# #     shape: list/tuple, may contain None
# #     pad_w_multiple: if provided and len(shape) >= 2, pad the last dimension to this multiple
# #     """
# #     if not shape:
# #         return 0

# #     shp = list(shape)
# #     if pad_w_multiple and len(shp) >= 2:
# #         w = shp[-1] if shp[-1] is not None else 1
# #         shp[-1] = pad_dim_to_multiple(w, pad_w_multiple)

# #     prod = 1
# #     for d in shp:
# #         prod *= int(d if d is not None else 1)

# #     return int(prod * int(bpe))


# # def infer_shapes_safe(model):
# #     try:
# #         return shape_inference.infer_shapes(model)
# #     except Exception:
# #         return model


# # def get_value_shape_and_dtype_map(model):
# #     """
# #     Build a map name -> {shape: [...], dtype: TensorProto.*}
# #     Covers graph inputs / outputs / value_info.
# #     """
# #     info = {}

# #     def record(vi):
# #         try:
# #             tensor_type = vi.type.tensor_type
# #             elem = tensor_type.elem_type
# #             shape = [d.dim_value if d.dim_value > 0 else None for d in tensor_type.shape.dim]
# #             info[vi.name] = {"shape": shape, "dtype": elem}
# #         except Exception:
# #             pass

# #     for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
# #         record(vi)

# #     return info


# # def build_consumer_map(model):
# #     consumers = defaultdict(list)
# #     for idx, node in enumerate(model.graph.node):
# #         for inp in node.input:
# #             if inp:
# #                 consumers[inp].append((idx, node.op_type))
# #     return consumers


# # def get_node_pads(node):
# #     for a in node.attribute:
# #         if a.name == "pads":
# #             try:
# #                 vals = onnx.helper.get_attribute_value(a)
# #                 if isinstance(vals, (list, tuple)) and len(vals) > 0:
# #                     return [int(x) for x in vals]
# #             except Exception:
# #                 pass
# #     return None


# # def apply_spatial_pads(shape, pads):
# #     """
# #     Apply spatial pads to shape.
# #     For NCHW-like tensors:
# #       pads = [pad_top, pad_left, pad_bottom, pad_right]  -> H/W
# #     More generally:
# #       pads length = 2 * spatial_rank, applied to the last spatial_rank dims.
# #     """
# #     if shape is None:
# #         return None

# #     shp = list(shape)
# #     if not pads:
# #         return shp

# #     pads = [int(x) for x in pads]
# #     spatial_rank = len(pads) // 2
# #     if spatial_rank <= 0 or len(shp) < spatial_rank + 2:
# #         return shp

# #     beg = pads[:spatial_rank]
# #     end = pads[spatial_rank:]

# #     for i in range(spatial_rank):
# #         idx = len(shp) - spatial_rank + i
# #         dim = shp[idx] if shp[idx] is not None else 1
# #         shp[idx] = int(dim) + beg[i] + end[i]

# #     return shp


# # def ifm_bytes_from_shape(shape, bpe, align=8, act_w_pad=16, pads=None):
# #     """
# #     IFM rule:
# #       - graph.input: only W pad to 16
# #       - node IFM: apply op pads first, then W pad to 16
# #     """
# #     shp = apply_spatial_pads(shape, pads)
# #     bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_w_pad)
# #     bytes_aligned = align_up(int(bytes_orig), align)
# #     return int(bytes_aligned), shp, int(bytes_orig)


# # def ofm_bytes_from_shape(shape, bpe, align=8):
# #     """
# #     OFM rule:
# #       - for 4D tensors in NCHW, pad C dimension to 16
# #       - otherwise, pad last dimension to 16 as fallback
# #     """
# #     if shape is None:
# #         return 0, None, 0

# #     shp = list(shape)
# #     if len(shp) >= 4:
# #         c = shp[1] if shp[1] is not None else 1
# #         shp[1] = pad_dim_to_multiple(c, 16)
# #     elif len(shp) >= 2:
# #         last = shp[-1] if shp[-1] is not None else 1
# #         shp[-1] = pad_dim_to_multiple(last, 16)

# #     bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=None)
# #     bytes_aligned = align_up(int(bytes_orig), align)
# #     return int(bytes_aligned), shp, int(bytes_orig)


# # def should_apply_spatial_pad_to_ifm(op_type):
# #     """
# #     Conservative subset that usually needs spatial pad expansion on IFM.
# #     Extend this set if your hardware applies the same rule to more ops.
# #     """
# #     return op_type in {
# #         "Conv",
# #         "ConvTranspose",
# #         "MaxPool",
# #         "AveragePool",
# #     }


# # # -----------------------
# # # runtime-style heap simulation
# # # -----------------------
# # def compute_heap_peak_runtime_style(model, val_map, align=8, heap_scale_factor=1.0, activation_bpe=1):
# #     graph_input_names = {vi.name for vi in model.graph.input}
# #     graph_output_names = {vo.name for vo in model.graph.output}
# #     init_names = {ini.name for ini in model.graph.initializer}

# #     consumers = build_consumer_map(model)
# #     remaining_uses = {name: len(lst) for name, lst in consumers.items()}

# #     live_sizes = {}  # tensors currently occupying SRAM across nodes
# #     live_bytes = 0
# #     peak_bytes = 0

# #     reservation_input_bytes = 0
# #     reservation_input_info = []
# #     static_outputs_bytes = 0
# #     static_outputs_info = []
# #     per_node = []

# #     def get_shape(name):
# #         return val_map.get(name, {}).get("shape", None)

# #     def get_dtype(name):
# #         return val_map.get(name, {}).get("dtype", None)

# #     # 1) Allocate graph.input first, only W-pad to 16
# #     for vi in model.graph.input:
# #         if vi.name in init_names:
# #             continue

# #         shp = get_shape(vi.name)
# #         dtype = get_dtype(vi.name)
# #         bytes_aligned, shp_eff, bytes_orig = ifm_bytes_from_shape(
# #             shp, activation_bpe, align=align, act_w_pad=16, pads=None
# #         )

# #         info = {
# #             "name": vi.name,
# #             "shape": shp_eff,
# #             "dtype": dtype,
# #             "bpe": int(activation_bpe),
# #             "bytes_orig": int(bytes_orig),
# #             "bytes_aligned": int(bytes_aligned),
# #         }
# #         reservation_input_info.append(info)
# #         reservation_input_bytes += bytes_aligned

# #         live_sizes[vi.name] = bytes_aligned
# #         live_bytes += bytes_aligned
# #         peak_bytes = max(peak_bytes, live_bytes)

# #     # 2) graph.output info for reporting only
# #     for vo in model.graph.output:
# #         shp = get_shape(vo.name)
# #         dtype = get_dtype(vo.name)
# #         bytes_aligned, shp_eff, bytes_orig = ofm_bytes_from_shape(
# #             shp, activation_bpe, align=align
# #         )
# #         static_outputs_info.append({
# #             "name": vo.name,
# #             "shape": shp_eff,
# #             "dtype": dtype,
# #             "bpe": int(activation_bpe),
# #             "bytes_orig": int(bytes_orig),
# #             "bytes_aligned": int(bytes_aligned),
# #         })
# #         static_outputs_bytes += bytes_aligned

# #     # 3) node-by-node runtime simulation
# #     for idx, node in enumerate(model.graph.node):
# #         op = node.op_type
# #         node_pads = get_node_pads(node) if should_apply_spatial_pad_to_ifm(op) else None

# #         live_before = live_bytes

# #         # IFM scratch: allocate for activation inputs only (not initializers)
# #         inputs_info = []
# #         ifm_bytes = 0
# #         act_input_seen = 0

# #         for inp in node.input:
# #             if not inp or inp in init_names:
# #                 continue

# #             shp = get_shape(inp)
# #             dtype = get_dtype(inp)

# #             pads = node_pads if act_input_seen == 0 else None
# #             bytes_aligned, shp_eff, bytes_orig = ifm_bytes_from_shape(
# #                 shp, activation_bpe, align=align, act_w_pad=16, pads=pads
# #             )
# #             act_input_seen += 1

# #             inputs_info.append({
# #                 "name": inp,
# #                 "shape": shp_eff,
# #                 "dtype": dtype,
# #                 "bpe": int(activation_bpe),
# #                 "bytes_orig": int(bytes_orig),
# #                 "bytes_aligned": int(bytes_aligned),
# #                 "is_initializer": False,
# #                 "is_graph_input": (inp in graph_input_names),
# #             })
# #             ifm_bytes += bytes_aligned

# #         live_bytes += ifm_bytes
# #         peak_bytes = max(peak_bytes, live_bytes)
# #         peak_after_ifm = live_bytes

# #         # OFM allocation
# #         outputs_info = []
# #         ofm_bytes = 0
# #         for out in node.output:
# #             if not out:
# #                 continue
# #             shp = get_shape(out)
# #             dtype = get_dtype(out)
# #             bytes_aligned, shp_eff, bytes_orig = ofm_bytes_from_shape(
# #                 shp, activation_bpe, align=align
# #             )
# #             outputs_info.append({
# #                 "name": out,
# #                 "shape": shp_eff,
# #                 "dtype": dtype,
# #                 "bpe": int(activation_bpe),
# #                 "bytes_orig": int(bytes_orig),
# #                 "bytes_aligned": int(bytes_aligned),
# #             })
# #             ofm_bytes += bytes_aligned

# #             # node output becomes live
# #             live_sizes[out] = bytes_aligned
# #             live_bytes += bytes_aligned
# #             peak_bytes = max(peak_bytes, live_bytes)

# #         peak_after_ofm = live_bytes

# #         # Free IFM scratch after compute
# #         live_bytes -= ifm_bytes

# #         # Free consumed activation inputs whose last use ends here,
# #         # but do NOT free graph inputs here (they are released at the end).
# #         for inp in node.input:
# #             if not inp or inp in init_names or inp in graph_input_names:
# #                 continue
# #             if inp in live_sizes:
# #                 remaining_uses[inp] = remaining_uses.get(inp, 0) - 1
# #                 if remaining_uses[inp] <= 0 and inp not in graph_output_names:
# #                     live_bytes -= live_sizes.pop(inp)

# #         # Free node outputs immediately if they are dead and not graph outputs
# #         for out in node.output:
# #             if not out:
# #                 continue
# #             if remaining_uses.get(out, 0) <= 0 and out not in graph_output_names:
# #                 if out in live_sizes:
# #                     live_bytes -= live_sizes.pop(out)

# #         per_node.append({
# #             "node_idx": idx,
# #             "op_type": op,
# #             "node_name": node.name if node.name else f"node_{idx}",
# #             "live_before": int(live_before),
# #             "node_ifm_bytes": int(ifm_bytes),
# #             "node_ofm_bytes": int(ofm_bytes),
# #             "peak_after_ifm": int(peak_after_ifm),
# #             "peak_after_ofm": int(peak_after_ofm),
# #             "live_after": int(live_bytes),
# #             "inputs": inputs_info,
# #             "outputs": outputs_info,
# #         })

# #     # 4) Final cleanup: free graph inputs and graph outputs
# #     final_cleanup_bytes = live_bytes
# #     live_bytes = 0

# #     raw_heap_bytes = int(peak_bytes)
# #     heap_peak_scaled = int(raw_heap_bytes * float(heap_scale_factor))

# #     return {
# #         "reservation_input_bytes": int(reservation_input_bytes),
# #         "reservation_input_info": reservation_input_info,
# #         "static_outputs_bytes": int(static_outputs_bytes),
# #         "static_outputs_info": static_outputs_info,
# #         "raw_heap_bytes": int(raw_heap_bytes),
# #         "heap_peak_scaled": int(heap_peak_scaled),
# #         "scale_factor": float(heap_scale_factor),
# #         "final_cleanup_bytes": int(final_cleanup_bytes),
# #         "per_node": per_node,
# #     }


# # # -----------------------
# # # separate ins estimate
# # # -----------------------
# # def estimate_ins_bytes(base_ins_size=16384, ins_scale=0.0):
# #     return int(float(base_ins_size) * float(ins_scale))


# # # -----------------------
# # # public API
# # # -----------------------
# # def peak_total_from_onnx(
# #     onnx_path,
# #     sections_path=None,   # kept for compatibility; currently unused
# #     verbose=False,
# #     align=8,
# #     heap_scale_factor=1.0,
# #     assume_dtype="int8",
# #     base_ins_size=16384,
# #     ins_scale=0.0,
# # ):
# #     model = onnx.load(onnx_path)
# #     model = infer_shapes_safe(model)
# #     val_map = get_value_shape_and_dtype_map(model)

# #     activation_bpe = assume_dtype_to_bpe(assume_dtype)

# #     heap_info = compute_heap_peak_runtime_style(
# #         model,
# #         val_map,
# #         align=align,
# #         heap_scale_factor=heap_scale_factor,
# #         activation_bpe=activation_bpe,
# #     )

# #     ins_bytes = estimate_ins_bytes(
# #         base_ins_size=base_ins_size,
# #         ins_scale=ins_scale,
# #     )

# #     total_estimate = int(heap_info["heap_peak_scaled"] + ins_bytes)

# #     if verbose:
# #         human = lambda b: (
# #             f"{b / (1 << 20):.3f} MB"
# #             if b >= (1 << 20)
# #             else (f"{b / (1 << 10):.2f} KB" if b >= 1024 else f"{b} B")
# #         )

# #         print("=== BASIC MODEL INFO ===")
# #         print("onnx:", onnx_path)
# #         print("num_nodes:", len(model.graph.node), "num_initializers:", len(model.graph.initializer))
# #         print("assume_dtype:", assume_dtype, "activation_bpe:", activation_bpe)
# #         print()

# #         print("=== GRAPH INPUTS/VALUES ===")
# #         for k, v in val_map.items():
# #             shp = v.get("shape")
# #             dt = v.get("dtype")
# #             if shp is not None:
# #                 print(
# #                     "value:", k,
# #                     " shape=", shp,
# #                     " dtype=", dt,
# #                     " bytes=", tensor_size_from_shape(shp, activation_bpe, pad_w_multiple=16)
# #                 )
# #         print()

# #         print("=== PER-NODE SHAPE / SIZE REPORT (runtime-style) ===")
# #         for n in heap_info["per_node"]:
# #             print(
# #                 f"node[{n['node_idx']}] {n['op_type']} name={n['node_name']}\n"
# #                 f"  live_before={n['live_before']}  ifm={n['node_ifm_bytes']}  ofm={n['node_ofm_bytes']}  "
# #                 f"peak_after_ifm={n['peak_after_ifm']}  peak_after_ofm={n['peak_after_ofm']}  live_after={n['live_after']}"
# #             )
# #             for inp in n["inputs"]:
# #                 print(
# #                     "  in :",
# #                     inp.get("name"),
# #                     " shape=",
# #                     inp.get("shape"),
# #                     " bytes_orig=",
# #                     inp.get("bytes_orig"),
# #                     " bytes_aligned=",
# #                     inp.get("bytes_aligned"),
# #                 )
# #             for out in n["outputs"]:
# #                 print(
# #                     "  out:",
# #                     out.get("name"),
# #                     " shape=",
# #                     out.get("shape"),
# #                     " bytes_orig=",
# #                     out.get("bytes_orig"),
# #                     " bytes_aligned=",
# #                     out.get("bytes_aligned"),
# #                 )
# #             print()

# #         print("=== HEAP ESTIMATE ===")
# #         print("reservation_input_bytes:", heap_info["reservation_input_bytes"], human(heap_info["reservation_input_bytes"]))
# #         print("static_outputs_bytes:", heap_info["static_outputs_bytes"], human(heap_info["static_outputs_bytes"]))
# #         print("raw_heap_bytes (peak live bytes):", heap_info["raw_heap_bytes"], human(heap_info["raw_heap_bytes"]))
# #         print("heap_scale_factor:", heap_info["scale_factor"])
# #         print("heap_peak_scaled:", heap_info["heap_peak_scaled"], human(heap_info["heap_peak_scaled"]))
# #         print("final_cleanup_bytes:", heap_info["final_cleanup_bytes"], human(heap_info["final_cleanup_bytes"]))
# #         print()

# #         print("=== INS ESTIMATE ===")
# #         print("base_ins_size:", base_ins_size)
# #         print("ins_scale:", ins_scale)
# #         print("ins_bytes:", ins_bytes, human(ins_bytes))
# #         print()

# #         print("=== FINAL ===")
# #         print("total_estimate (heap + ins):", total_estimate, human(total_estimate))

# #     return {
# #         "total_estimate": int(total_estimate),
# #         "heap": heap_info,
# #         "ins": {
# #             "base_ins_size": int(base_ins_size),
# #             "ins_scale": float(ins_scale),
# #             "ins_bytes": int(ins_bytes),
# #         },
# #     }


# # # ---------------- CLI -------------
# # if __name__ == "__main__":
# #     p = argparse.ArgumentParser()
# #     p.add_argument("--onnx", required=True)
# #     p.add_argument("--sections", required=False)
# #     p.add_argument("--verbose", action="store_true")
# #     p.add_argument("--align", type=int, default=8)
# #     p.add_argument("--heap-scale", type=float, default=1.0)
# #     p.add_argument("--assume-dtype", choices=["int8", "float32"], default="int8")
# #     p.add_argument("--base-ins", type=float, default=16384.0)
# #     p.add_argument("--ins-scale", type=float, default=0.0)
# #     args = p.parse_args()

# #     res = peak_total_from_onnx(
# #         args.onnx,
# #         sections_path=args.sections,
# #         verbose=args.verbose,
# #         align=args.align,
# #         heap_scale_factor=args.heap_scale,
# #         assume_dtype=args.assume_dtype,
# #         base_ins_size=args.base_ins,
# #         ins_scale=args.ins_scale,
# #     )

# #     if args.verbose:
# #         pprint.pprint(res)




# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# """
# ONNX peak memory estimator (runtime-style SRAM peak).

# This version keeps the previous graph-level activation accounting, and adds
# operator-specific heap profiles for the provided hardware hpp implementations.

# The estimator now distinguishes:
#   - graph-resident activation buffers
#   - node-internal malloc buffers that appear in the hpp code
#   - node outputs whose actual malloc size may differ from logical tensor size

# Important:
#   - Standard ONNX Conv/Pool behavior remains supported.
#   - Custom hpp-style operator names are also supported when present in the graph:
#       Conv1d, DepthwiseConv1d, DepthwiseConv1d_vmac, Conv1d_vmac,
#       PointwiseConv1d_vmac, Conv1d_gemm, Dwconv, Pwconv,
#       Vmv, Gemm, Gemm_i8, Gemm_i16, Gemm_i8_tiny
#   - For standard ONNX Conv nodes with rank-3 inputs, a 1D profile is used.
#   - For rank-4 Conv/Pool nodes, the previous 2D runtime-style estimate is kept.

# Rules:
# 1) graph.input buffers are allocated first and kept alive until the end.
# 2) graph.output tensors are kept until the end, then freed.
# 3) kernel / bias / initializers do NOT participate in SRAM peak as graph objects.
# 4) activation bytes are controlled by assume_dtype:
#    - int8     -> 1 byte/elem
#    - float32  -> 4 bytes/elem
# 5) base_ins_size / ins_scale are kept as a separate estimate path.
#    - ins_bytes = base_ins_size * ins_scale

# This script returns three independent buckets:
#   - weight: parameter bytes
#   - ins: instruction reserve bytes
#   - heap: activation peak bytes
# """

# import argparse
# import pprint
# from collections import defaultdict
# from typing import Dict, List, Optional, Sequence, Tuple

# import onnx
# import numpy as np
# from onnx import TensorProto, helper, mapping, numpy_helper, shape_inference


# # -----------------------
# # helpers
# # -----------------------
# def align_up(x, align):
#     if align == 0:
#         return x
#     return ((x + align - 1) // align) * align


# def pad_dim_to_multiple(x, mult):
#     if mult is None or mult <= 1:
#         return x
#     if x is None:
#         return x
#     x = int(x)
#     return int(((x + mult - 1) // mult) * mult)


# def assume_dtype_to_bpe(assume_dtype: str) -> int:
#     dt = str(assume_dtype).strip().lower()
#     if dt in ("int8", "uint8"):
#         return 1
#     if dt in ("float32", "fp32", "float"):
#         return 4
#     raise ValueError(f"Unsupported assume_dtype: {assume_dtype}")


# def _dim_to_int(d):
#     try:
#         if d is None:
#             return None
#         if hasattr(d, "dim_value"):
#             return d.dim_value if d.dim_value > 0 else None
#         return int(d)
#     except Exception:
#         return None


# def safe_shape_list(shape):
#     if shape is None:
#         return None
#     out = []
#     for d in shape:
#         out.append(_dim_to_int(d))
#     return out


# def shape_numel(shape):
#     if not shape:
#         return 0
#     prod = 1
#     for d in shape:
#         prod *= int(d if d is not None and int(d) > 0 else 1)
#     return int(prod)


# def tensor_size_from_shape(shape, bpe, pad_w_multiple=None):
#     """
#     shape: list/tuple, may contain None
#     pad_w_multiple: if provided and len(shape) >= 2, pad the last dimension to this multiple
#     """
#     if not shape:
#         return 0

#     shp = list(shape)
#     if pad_w_multiple and len(shp) >= 2:
#         w = shp[-1] if shp[-1] is not None else 1
#         shp[-1] = pad_dim_to_multiple(w, pad_w_multiple)

#     prod = 1
#     for d in shp:
#         prod *= int(d if d is not None else 1)

#     return int(prod * int(bpe))


# def infer_shapes_safe(model):
#     try:
#         return shape_inference.infer_shapes(model)
#     except Exception:
#         return model


# def get_value_shape_and_dtype_map(model):
#     """
#     Build a map name -> {shape: [...], dtype: TensorProto.*}
#     Covers graph inputs / outputs / value_info.
#     """
#     info = {}

#     def record(vi):
#         try:
#             tensor_type = vi.type.tensor_type
#             elem = tensor_type.elem_type
#             shape = [d.dim_value if d.dim_value > 0 else None for d in tensor_type.shape.dim]
#             info[vi.name] = {"shape": shape, "dtype": elem}
#         except Exception:
#             pass

#     for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
#         record(vi)

#     return info


# def build_initializer_map(model):
#     init_map = {}
#     for ini in model.graph.initializer:
#         try:
#             arr = numpy_helper.to_array(ini)
#             init_map[ini.name] = {"shape": list(arr.shape), "dtype": arr.dtype}
#         except Exception:
#             init_map[ini.name] = {"shape": list(ini.dims), "dtype": None}
#     return init_map


# def build_consumer_map(model):
#     consumers = defaultdict(list)
#     for idx, node in enumerate(model.graph.node):
#         for inp in node.input:
#             if inp:
#                 consumers[inp].append((idx, node.op_type))
#     return consumers


# def get_attr(node, name, default=None):
#     for a in node.attribute:
#         if a.name == name:
#             try:
#                 return onnx.helper.get_attribute_value(a)
#             except Exception:
#                 return default
#     return default


# def get_attr_int(node, name, default=0):
#     val = get_attr(node, name, default)
#     if isinstance(val, (list, tuple)):
#         if len(val) == 0:
#             return default
#         return int(val[0])
#     try:
#         return int(val)
#     except Exception:
#         return default


# def get_attr_ints(node, name, default=None):
#     val = get_attr(node, name, default)
#     if val is None:
#         return default
#     if isinstance(val, np.ndarray):
#         return [int(x) for x in val.tolist()]
#     if isinstance(val, (list, tuple)):
#         return [int(x) for x in val]
#     try:
#         return [int(val)]
#     except Exception:
#         return default


# def get_shape_for_name(val_map, name):
#     return val_map.get(name, {}).get("shape", None)


# def get_dtype_for_name(val_map, name):
#     return val_map.get(name, {}).get("dtype", None)


# def get_first_activation_input(node, init_names):
#     for inp in node.input:
#         if inp and inp not in init_names:
#             return inp
#     return None


# def get_conv_dims_from_weight(init_map, node):
#     w_name = node.input[1] if len(node.input) > 1 else None
#     w_shape = init_map.get(w_name, {}).get("shape") if w_name else None
#     if w_shape is None:
#         return None
#     return list(w_shape)


# def get_node_pads(node):
#     pads = get_attr_ints(node, "pads", None)
#     if pads is not None and len(pads) > 0:
#         return [int(x) for x in pads]
#     return None


# def apply_spatial_pads(shape, pads):
#     """
#     Apply spatial pads to shape.
#     For NCHW-like tensors:
#       pads = [pad_top, pad_left, pad_bottom, pad_right]  -> H/W
#     More generally:
#       pads length = 2 * spatial_rank, applied to the last spatial_rank dims.
#     """
#     if shape is None:
#         return None

#     shp = list(shape)
#     if not pads:
#         return shp

#     pads = [int(x) for x in pads]
#     spatial_rank = len(pads) // 2
#     if spatial_rank <= 0 or len(shp) < spatial_rank + 2:
#         return shp

#     beg = pads[:spatial_rank]
#     end = pads[spatial_rank:]

#     for i in range(spatial_rank):
#         idx = len(shp) - spatial_rank + i
#         dim = shp[idx] if shp[idx] is not None else 1
#         shp[idx] = int(dim) + beg[i] + end[i]

#     return shp


# def ifm_bytes_from_shape(shape, bpe, align=8, act_w_pad=16, pads=None):
#     """
#     Legacy IFM rule used by the previous 2D estimator:
#       - apply op pads first
#       - then pad W / last spatial dim to a multiple
#       - align total bytes
#     """
#     shp = apply_spatial_pads(shape, pads)
#     bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_w_pad)
#     bytes_aligned = align_up(int(bytes_orig), align)
#     return int(bytes_aligned), shp, int(bytes_orig)


# def ofm_bytes_from_shape(shape, bpe, align=8):
#     """
#     Legacy OFM rule used by the previous 2D estimator:
#       - for 4D tensors in NCHW, pad C dimension to 16
#       - otherwise, pad last dimension to 16 as fallback
#     """
#     if shape is None:
#         return 0, None, 0

#     shp = list(shape)
#     if len(shp) >= 4:
#         c = shp[1] if shp[1] is not None else 1
#         shp[1] = pad_dim_to_multiple(c, 16)
#     elif len(shp) >= 2:
#         last = shp[-1] if shp[-1] is not None else 1
#         shp[-1] = pad_dim_to_multiple(last, 16)

#     bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=None)
#     bytes_aligned = align_up(int(bytes_orig), align)
#     return int(bytes_aligned), shp, int(bytes_orig)


# def should_apply_spatial_pad_to_ifm(op_type):
#     """
#     Conservative subset that usually needs spatial pad expansion on IFM.
#     """
#     return op_type in {"Conv", "ConvTranspose", "MaxPool", "AveragePool"}


# def compute_weight_bytes(model, weight_bpe=1):
#     """
#     Sum parameter bytes using assumed dtype, not serialized ONNX dtype.
#     """
#     total = 0
#     infos = []
#     for ini in model.graph.initializer:
#         arr = numpy_helper.to_array(ini)
#         assumed_bytes = int(arr.size * int(weight_bpe))
#         total += assumed_bytes
#         infos.append({
#             "name": ini.name,
#             "shape": list(arr.shape),
#             "raw_dtype": mapping.NP_TYPE_TO_TENSOR_TYPE.get(arr.dtype, None),
#             "raw_nbytes": int(arr.nbytes),
#             "assumed_bpe": int(weight_bpe),
#             "bytes": assumed_bytes,
#         })
#     return int(total), infos


# # -----------------------
# # explicit hpp malloc profiles
# # -----------------------
# def _safe_dim(shape, idx, default=1):
#     if shape is None or len(shape) <= idx:
#         return default
#     v = shape[idx]
#     if v is None:
#         return default
#     try:
#         v = int(v)
#         return v if v > 0 else default
#     except Exception:
#         return default


# def _conv1d_params_from_node(node, val_map, init_map):
#     x_name = get_first_activation_input(node, set(init_map.keys()))
#     x_shape = get_shape_for_name(val_map, x_name) if x_name else None
#     w_shape = get_conv_dims_from_weight(init_map, node)

#     # Standard ONNX Conv1d input is usually [N, C, L].
#     # Custom 1D kernels in this codebase are often effectively [C, L].
#     rank = len(x_shape) if x_shape is not None else None

#     if w_shape is None:
#         return None

#     groups = get_attr_int(node, "group", 1)
#     strides = get_attr_ints(node, "strides", [1]) or [1]
#     pads = get_attr_ints(node, "pads", [0, 0]) or [0, 0]
#     dilations = get_attr_ints(node, "dilations", [1]) or [1]

#     kernel_l = _safe_dim(w_shape, -1, 1)

#     if rank == 3:
#         # [N, C, L]
#         n = _safe_dim(x_shape, 0, 1)
#         in_c = _safe_dim(x_shape, 1, 1)
#         in_l = _safe_dim(x_shape, 2, 1)
#         out_c = _safe_dim(w_shape, 0, 1)
#     elif rank == 2:
#         # [C, L]
#         n = 1
#         in_c = _safe_dim(x_shape, 0, 1)
#         in_l = _safe_dim(x_shape, 1, 1)
#         out_c = _safe_dim(w_shape, 0, 1)
#     else:
#         # Fallback to weight shape only.
#         n = 1
#         in_c = _safe_dim(w_shape, 1, 1)
#         in_l = 1
#         out_c = _safe_dim(w_shape, 0, 1)

#     stride = int(strides[0]) if strides else 1
#     pad_total = int(sum(pads)) if pads else 0
#     dilation = int(dilations[0]) if dilations else 1
#     eff_kernel = (kernel_l - 1) * dilation + 1
#     out_l = (in_l + pad_total - eff_kernel) // stride + 1
#     out_l = max(int(out_l), 1)

#     return {
#         "rank": rank,
#         "n": n,
#         "in_c": in_c,
#         "in_l": in_l,
#         "out_c": out_c,
#         "kernel_l": kernel_l,
#         "groups": groups,
#         "stride": stride,
#         "pads": pads,
#         "pad_total": pad_total,
#         "dilation": dilation,
#         "out_l": out_l,
#         "x_shape": x_shape,
#         "w_shape": w_shape,
#     }


# def _conv2d_params_from_node(node, val_map, init_map):
#     x_name = get_first_activation_input(node, set(init_map.keys()))
#     x_shape = get_shape_for_name(val_map, x_name) if x_name else None
#     w_shape = get_conv_dims_from_weight(init_map, node)
#     if w_shape is None:
#         return None

#     groups = get_attr_int(node, "group", 1)
#     strides = get_attr_ints(node, "strides", [1, 1]) or [1, 1]
#     pads = get_attr_ints(node, "pads", [0, 0, 0, 0]) or [0, 0, 0, 0]
#     dilations = get_attr_ints(node, "dilations", [1, 1]) or [1, 1]

#     rank = len(x_shape) if x_shape is not None else None

#     if rank == 4:
#         n = _safe_dim(x_shape, 0, 1)
#         in_c = _safe_dim(x_shape, 1, 1)
#         in_h = _safe_dim(x_shape, 2, 1)
#         in_w = _safe_dim(x_shape, 3, 1)
#     else:
#         n = 1
#         in_c = _safe_dim(x_shape, 0, 1)
#         in_h = _safe_dim(x_shape, 1, 1)
#         in_w = _safe_dim(x_shape, 2, 1)

#     out_c = _safe_dim(w_shape, 0, 1)
#     k_h = _safe_dim(w_shape, -2, 1) if len(w_shape) >= 2 else 1
#     k_w = _safe_dim(w_shape, -1, 1)
#     stride_h = int(strides[0]) if len(strides) > 0 else 1
#     stride_w = int(strides[1]) if len(strides) > 1 else stride_h
#     pad_t = int(pads[0]) if len(pads) > 0 else 0
#     pad_l = int(pads[1]) if len(pads) > 1 else 0
#     pad_b = int(pads[2]) if len(pads) > 2 else pad_t
#     pad_r = int(pads[3]) if len(pads) > 3 else pad_l
#     dil_h = int(dilations[0]) if len(dilations) > 0 else 1
#     dil_w = int(dilations[1]) if len(dilations) > 1 else dil_h

#     eff_kh = (k_h - 1) * dil_h + 1
#     eff_kw = (k_w - 1) * dil_w + 1
#     out_h = (in_h + pad_t + pad_b - eff_kh) // stride_h + 1
#     out_w = (in_w + pad_l + pad_r - eff_kw) // stride_w + 1
#     out_h = max(int(out_h), 1)
#     out_w = max(int(out_w), 1)

#     return {
#         "rank": rank,
#         "n": n,
#         "in_c": in_c,
#         "in_h": in_h,
#         "in_w": in_w,
#         "out_c": out_c,
#         "k_h": k_h,
#         "k_w": k_w,
#         "groups": groups,
#         "stride_h": stride_h,
#         "stride_w": stride_w,
#         "pads": pads,
#         "dilations": dilations,
#         "out_h": out_h,
#         "out_w": out_w,
#         "x_shape": x_shape,
#         "w_shape": w_shape,
#     }


# def _gemm_params_from_node(node, val_map, init_map):
#     a_name = node.input[0] if len(node.input) > 0 else None
#     c_name = node.input[2] if len(node.input) > 2 else None
#     a_shape = get_shape_for_name(val_map, a_name) if a_name else None
#     b_shape = get_conv_dims_from_weight(init_map, node) if len(node.input) > 1 else None

#     # ONNX Gemm is 2D: A [M,K], B [K,N] or transposed variants.
#     trans_a = get_attr_int(node, "transA", 0)
#     trans_b = get_attr_int(node, "transB", 0)

#     m = _safe_dim(a_shape, 1 if trans_a else 0, 1) if a_shape is not None else 1
#     k_a = _safe_dim(a_shape, 0 if trans_a else 1, 1) if a_shape is not None and len(a_shape) >= 2 else 1
#     if b_shape is None:
#         n = 1
#         k_b = 1
#     else:
#         n = _safe_dim(b_shape, 0 if trans_b else 1, 1) if len(b_shape) >= 2 else _safe_dim(b_shape, 0, 1)
#         k_b = _safe_dim(b_shape, 1 if trans_b else 0, 1) if len(b_shape) >= 2 else 1

#     k = min(int(k_a), int(k_b))
#     return {
#         "m": int(m),
#         "k": int(k),
#         "n": int(n),
#         "a_shape": a_shape,
#         "b_shape": b_shape,
#     }


# def _shape_numel_or_zero(shape):
#     if shape is None:
#         return 0
#     return shape_numel(shape)


# def custom_heap_profile_for_node(node, val_map, init_map, activation_bpe):
#     """
#     Returns a tuple:
#       (profile_name, peak_extra_bytes, output_size_overrides, notes)

#     - peak_extra_bytes: bytes that are concurrently alive during the node execution,
#       in addition to graph-level live bytes and any persistent outputs.
#     - output_size_overrides: dict output_name -> actual malloc size for outputs that
#       differ from logical tensor shape.
#     """
#     op = node.op_type
#     out_names = [o for o in node.output if o]
#     output_overrides: Dict[str, int] = {}
#     notes: List[str] = []

#     # -----------------------
#     # Explicit custom hpp ops
#     # -----------------------
#     if op == "Conv":
#         # Treat rank-3 Conv as 1D Conv malloc behavior.
#         p = _conv1d_params_from_node(node, val_map, init_map)
#         if p is not None and p["rank"] in (2, 3):
#             in_c = p["in_c"]
#             in_l = p["in_l"]
#             out_c = p["out_c"]
#             out_l = p["out_l"]
#             pad_total = p["pad_total"]
#             input_size = int(in_c * (in_l + pad_total)) if pad_total > 0 else 0
#             output_size = int(out_c * out_l)
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             notes.append("standard ONNX Conv rank-3 treated as Conv1d malloc profile")
#             return op, input_size + output_size, output_overrides, notes

#     if op == "Vmv":
#         # Source as written:
#         #   requested_size = (in_W - 16) * sizeof(int8_t)
#         # NOTE: This appears inconsistent with the loop write extent, but the
#         # estimator follows the source malloc as written.
#         x_name = node.input[0] if len(node.input) > 0 else None
#         x_shape = get_shape_for_name(val_map, x_name) if x_name else None
#         in_w = _safe_dim(x_shape, 2 if x_shape and len(x_shape) >= 3 else 1, 1) if x_shape else 1
#         out_bytes = max(int(in_w) - 16, 0)
#         if out_names:
#             output_overrides[out_names[0]] = out_bytes
#         return op, 0, output_overrides, notes

#     if op in {"Gemm", "Gemm_i8", "Gemm_i16"}:
#         g = _gemm_params_from_node(node, val_map, init_map)
#         if g is None:
#             return op, 0, output_overrides, notes

#         m, n = g["m"], g["n"]
#         if op == "Gemm":
#             if n < 8:
#                 n = 8
#             if out_names:
#                 output_overrides[out_names[0]] = int(m * n)
#             return op, 0, output_overrides, notes

#         if op == "Gemm_i8":
#             us = 16
#             m_pad = ((m + us - 1) // us) * us
#             k_pad = ((g["k"] + us - 1) // us) * us
#             n_pad = ((n + us - 1) // us) * us
#             if out_names:
#                 output_overrides[out_names[0]] = int(m_pad * n_pad)
#             notes.append(f"M padded {m}->{m_pad}, K padded {g['k']}->{k_pad}, N padded {n}->{n_pad}")
#             return op, 0, output_overrides, notes

#         if op == "Gemm_i16":
#             us = 16
#             n_pad = ((n + us - 1) // us) * us
#             if out_names:
#                 output_overrides[out_names[0]] = int(m * n_pad)
#             notes.append(f"N padded {n}->{n_pad}")
#             return op, 0, output_overrides, notes

#     if op == "Gemm_i8_tiny":
#         # malloc(input_blockB) + malloc(output_blockD) + malloc(output_blockD_true)
#         # = K*N + M*N + M*N_i, with N padded to 16.
#         g = _gemm_params_from_node(node, val_map, init_map)
#         if g is None:
#             return op, 0, output_overrides, notes
#         us = 16
#         m, k, n_i = g["m"], g["k"], g["n"]
#         n = ((n_i + us - 1) // us) * us
#         input_blockB = int(k * n)
#         output_blockD = int(m * n)
#         output_blockD_true = int(m * n_i)
#         peak_extra = input_blockB + output_blockD + output_blockD_true
#         if out_names:
#             output_overrides[out_names[0]] = output_blockD_true
#         notes.append(f"N padded {n_i}->{n}; input_blockB={input_blockB}, output_blockD={output_blockD}")
#         return op, peak_extra, output_overrides, notes

#     if op in {"Dwconv", "Pwconv"}:
#         x_name = node.input[0] if len(node.input) > 0 else None
#         x_shape = get_shape_for_name(val_map, x_name) if x_name else None
#         us = 16

#         if op == "Dwconv":
#             # Match the source malloc behavior directly.
#             # Layout expects a depthwise 2D feature map.
#             # has_pad = (padding == 1), stride2 = (Stride == 2)
#             in_c = _safe_dim(x_shape, 0, 1) if x_shape and len(x_shape) == 3 else _safe_dim(x_shape, 1, 1)
#             in_h = _safe_dim(x_shape, 1, 1) if x_shape and len(x_shape) == 3 else _safe_dim(x_shape, 2, 1)
#             in_w = _safe_dim(x_shape, 2, 1) if x_shape and len(x_shape) == 3 else _safe_dim(x_shape, 3, 1)

#             has_pad = get_attr_int(node, "padding", 0) == 1
#             stride = get_attr_int(node, "Stride", get_attr_int(node, "stride", 1))
#             stride2 = (stride == 2)

#             in_w_p = in_w + 16 if has_pad else in_w
#             in_h_p = in_h + 2 if has_pad else in_h

#             if has_pad:
#                 out_h = ((in_h_p - 1) // 2) if stride2 else (in_h_p - 2)
#                 out_w = (in_w // 2) if stride2 else in_w
#                 working_input = int(in_c * in_h_p * in_w_p)
#             else:
#                 out_h = ((in_h - 1) // 2) if stride2 else (in_h - 2)
#                 out_w = (in_w // 2) if stride2 else (((in_w + us - 1) // us) * us)

#             out_h = max(int(out_h), 1)
#             out_w = max(int(out_w), 1)

#             # source: output_blockD = malloc(out_C * out_W * (out_H + us))
#             output_size = int(in_c * out_w * (out_h + us))
#             peak_extra = output_size + (working_input if has_pad else 0)

#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             notes.append("custom 2D depthwise conv malloc profile")
#             return op, peak_extra, output_overrides, notes

#         if op == "Pwconv":
#             in_h = _safe_dim(x_shape, 1, 1) if x_shape and len(x_shape) == 3 else _safe_dim(x_shape, 2, 1)
#             in_w = _safe_dim(x_shape, 2, 1) if x_shape and len(x_shape) == 3 else _safe_dim(x_shape, 3, 1)
#             out_c = _safe_dim(get_shape_for_name(val_map, node.output[0]), 0, 1) if node.output and get_shape_for_name(val_map, node.output[0]) else _safe_dim(x_shape, 0, 1)
#             oc_blocks = (out_c + us - 1) // us
#             ic_blocks = (in_h * in_w + us - 1) // us
#             output_size = int(oc_blocks * ic_blocks * us * us)
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             notes.append("custom pointwise conv output tile malloc")
#             return op, output_size, output_overrides, notes

#     if op in {"Conv1d", "DepthwiseConv1d", "DepthwiseConv1d_vmac", "Conv1d_vmac", "PointwiseConv1d_vmac", "Conv1d_gemm"}:
#         p = _conv1d_params_from_node(node, val_map, init_map)
#         if p is None:
#             return op, 0, output_overrides, notes

#         us = 16
#         in_c = p["in_c"]
#         in_l = p["in_l"]
#         out_c = p["out_c"]
#         kernel_l = p["kernel_l"]
#         pad_total = p["pad_total"]
#         out_l = p["out_l"]
#         stride = p["stride"]
#         groups = p["groups"]

#         has_pad = pad_total > 0
#         padded_l = in_l + pad_total

#         if op == "Conv1d":
#             # plain 1D conv heap:
#             #   padded input if padding > 0
#             #   output buffer
#             # No additional temporaries.
#             input_size = int(in_c * padded_l) if has_pad else 0
#             output_size = int(out_c * out_l)
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             return op, input_size + output_size, output_overrides, notes

#         if op == "DepthwiseConv1d":
#             input_size = int(in_c * padded_l) if has_pad else 0
#             output_size = int(in_c * out_l)
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             return op, input_size + output_size, output_overrides, notes

#         if op == "DepthwiseConv1d_vmac":
#             k_pad = ((kernel_l + 15) // 16) * 16
#             input_size = int(in_c * padded_l) if has_pad else 0
#             ker_aligned = int(in_c * k_pad)
#             output_size = int(in_c * out_l)
#             temp_mac = int(k_pad)
#             temp_scalar = 16
#             win_buf = int(k_pad)
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             peak_extra = input_size + ker_aligned + output_size + temp_mac + temp_scalar + win_buf
#             return op, peak_extra, output_overrides, notes

#         if op == "Conv1d_vmac":
#             k = int(in_c * kernel_l)
#             k_pad = ((k + 15) // 16) * 16
#             input_size = int(in_c * padded_l) if has_pad else 0
#             im2col = int(out_l * k_pad)
#             ker_aligned = int(out_c * k_pad)
#             output_size = int(out_c * out_l)
#             temp_mac = int(k_pad)
#             temp_scalar = 16
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             peak_extra = input_size + im2col + ker_aligned + output_size + temp_mac + temp_scalar
#             return op, peak_extra, output_overrides, notes

#         if op == "PointwiseConv1d_vmac":
#             k_pad = ((in_c + 15) // 16) * 16
#             output_size = int(out_c * in_l)
#             ker_buf = int(k_pad)
#             x_buf0 = int(k_pad)
#             x_buf1 = int(k_pad)
#             temp_mac0 = int(k_pad)
#             temp_mac1 = int(k_pad)
#             sum_buf0 = 16
#             sum_buf1 = 16
#             if out_names:
#                 output_overrides[out_names[0]] = output_size
#             peak_extra = output_size + ker_buf + x_buf0 + x_buf1 + temp_mac0 + temp_mac1 + sum_buf0 + sum_buf1
#             return op, peak_extra, output_overrides, notes

#         if op == "Conv1d_gemm":
#             # Phase-aware peak:
#             #   phase A: padded input + im2col + kernel_T + Gemm_i8 output
#             #   phase B: Gemm_i8 output + final output buffer
#             # Peak is max(A, B).
#             k = int(in_c * kernel_l)
#             k_pad = ((k + 15) // 16) * 16
#             out_l_pad = ((out_l + 15) // 16) * 16
#             out_c_pad = ((out_c + 15) // 16) * 16
#             input_size = int(in_c * padded_l) if has_pad else 0
#             im2col = int(out_l_pad * k_pad)
#             kernel_t = int(k_pad * out_c_pad)
#             gemm_out = int(out_l_pad * out_c_pad)
#             final_output = int(out_c * out_l)
#             peak_a = input_size + im2col + kernel_t + gemm_out
#             peak_b = gemm_out + final_output
#             peak_extra = max(peak_a, peak_b)
#             if out_names:
#                 output_overrides[out_names[0]] = final_output
#             notes.append(
#                 f"phaseA={peak_a} (input+im2col+kernel_T+gemm_out), phaseB={peak_b} (gemm_out+output)"
#             )
#             return op, peak_extra, output_overrides, notes

#     return None, 0, output_overrides, notes


# # -----------------------
# # runtime-style heap simulation
# # -----------------------
# def compute_heap_peak_runtime_style(model, val_map, align=8, heap_scale_factor=1.0, activation_bpe=1):
#     graph_input_names = {vi.name for vi in model.graph.input}
#     graph_output_names = {vo.name for vo in model.graph.output}
#     init_names = {ini.name for ini in model.graph.initializer}

#     consumers = build_consumer_map(model)
#     remaining_uses = {name: len(lst) for name, lst in consumers.items()}

#     live_sizes = {}
#     live_bytes = 0
#     peak_bytes = 0

#     reservation_input_bytes = 0
#     reservation_input_info = []
#     static_outputs_bytes = 0
#     static_outputs_info = []
#     per_node = []

#     init_map = build_initializer_map(model)

#     def get_shape(name):
#         return val_map.get(name, {}).get("shape", None)

#     def get_dtype(name):
#         return val_map.get(name, {}).get("dtype", None)

#     # 1) Allocate graph.inputs first.
#     # Keep the previous alignment-style estimate for graph-level inputs.
#     for vi in model.graph.input:
#         if vi.name in init_names:
#             continue

#         shp = get_shape(vi.name)
#         dtype = get_dtype(vi.name)
#         bytes_aligned, shp_eff, bytes_orig = ifm_bytes_from_shape(
#             shp, activation_bpe, align=align, act_w_pad=16, pads=None
#         )

#         info = {
#             "name": vi.name,
#             "shape": shp_eff,
#             "dtype": dtype,
#             "bpe": int(activation_bpe),
#             "bytes_orig": int(bytes_orig),
#             "bytes_aligned": int(bytes_aligned),
#         }
#         reservation_input_info.append(info)
#         reservation_input_bytes += bytes_aligned

#         live_sizes[vi.name] = bytes_aligned
#         live_bytes += bytes_aligned
#         peak_bytes = max(peak_bytes, live_bytes)

#     # 2) graph.output info for reporting only
#     for vo in model.graph.output:
#         shp = get_shape(vo.name)
#         dtype = get_dtype(vo.name)
#         bytes_aligned, shp_eff, bytes_orig = ofm_bytes_from_shape(shp, activation_bpe, align=align)
#         static_outputs_info.append({
#             "name": vo.name,
#             "shape": shp_eff,
#             "dtype": dtype,
#             "bpe": int(activation_bpe),
#             "bytes_orig": int(bytes_orig),
#             "bytes_aligned": int(bytes_aligned),
#         })
#         static_outputs_bytes += bytes_aligned

#     # 3) node-by-node runtime simulation
#     for idx, node in enumerate(model.graph.node):
#         op = node.op_type
#         live_before = live_bytes

#         # Determine custom heap profile first. If unsupported, fall back to the
#         # previous legacy activation model.
#         profile_name, peak_extra_bytes, output_overrides, notes = custom_heap_profile_for_node(
#             node, val_map, init_map, activation_bpe
#         )

#         if profile_name is None:
#             # Legacy path: approximate IFM/OFM scratch behavior.
#             node_pads = get_node_pads(node) if should_apply_spatial_pad_to_ifm(op) else None

#             inputs_info = []
#             ifm_bytes = 0
#             act_input_seen = 0
#             for inp in node.input:
#                 if not inp or inp in init_names:
#                     continue

#                 shp = get_shape(inp)
#                 dtype = get_dtype(inp)
#                 pads = node_pads if act_input_seen == 0 else None
#                 bytes_aligned, shp_eff, bytes_orig = ifm_bytes_from_shape(
#                     shp, activation_bpe, align=align, act_w_pad=16, pads=pads
#                 )
#                 act_input_seen += 1

#                 inputs_info.append({
#                     "name": inp,
#                     "shape": shp_eff,
#                     "dtype": dtype,
#                     "bpe": int(activation_bpe),
#                     "bytes_orig": int(bytes_orig),
#                     "bytes_aligned": int(bytes_aligned),
#                     "is_initializer": False,
#                     "is_graph_input": (inp in graph_input_names),
#                 })
#                 ifm_bytes += bytes_aligned

#             live_bytes += ifm_bytes
#             peak_bytes = max(peak_bytes, live_bytes)
#             peak_after_ifm = live_bytes

#             outputs_info = []
#             ofm_bytes = 0
#             for out in node.output:
#                 if not out:
#                     continue
#                 shp = get_shape(out)
#                 dtype = get_dtype(out)
#                 bytes_aligned, shp_eff, bytes_orig = ofm_bytes_from_shape(shp, activation_bpe, align=align)
#                 outputs_info.append({
#                     "name": out,
#                     "shape": shp_eff,
#                     "dtype": dtype,
#                     "bpe": int(activation_bpe),
#                     "bytes_orig": int(bytes_orig),
#                     "bytes_aligned": int(bytes_aligned),
#                 })
#                 ofm_bytes += bytes_aligned

#                 live_sizes[out] = bytes_aligned
#                 live_bytes += bytes_aligned
#                 peak_bytes = max(peak_bytes, live_bytes)

#             peak_after_ofm = live_bytes

#             # Free IFM scratch after compute
#             live_bytes -= ifm_bytes

#             # Free consumed activation inputs whose last use ends here,
#             # but do NOT free graph inputs here.
#             for inp in node.input:
#                 if not inp or inp in init_names or inp in graph_input_names:
#                     continue
#                 if inp in live_sizes:
#                     remaining_uses[inp] = remaining_uses.get(inp, 0) - 1
#                     if remaining_uses[inp] <= 0 and inp not in graph_output_names:
#                         live_bytes -= live_sizes.pop(inp)

#             # Free node outputs immediately if they are dead and not graph outputs
#             for out in node.output:
#                 if not out:
#                     continue
#                 if remaining_uses.get(out, 0) <= 0 and out not in graph_output_names:
#                     if out in live_sizes:
#                         live_bytes -= live_sizes.pop(out)

#             per_node.append({
#                 "node_idx": idx,
#                 "op_type": op,
#                 "node_name": node.name if node.name else f"node_{idx}",
#                 "profile": "legacy",
#                 "live_before": int(live_before),
#                 "node_ifm_bytes": int(ifm_bytes),
#                 "node_ofm_bytes": int(ofm_bytes),
#                 "node_temp_bytes": 0,
#                 "peak_after_ifm": int(peak_after_ifm),
#                 "peak_after_ofm": int(peak_after_ofm),
#                 "live_after": int(live_bytes),
#                 "inputs": inputs_info,
#                 "outputs": outputs_info,
#                 "notes": [],
#             })
#             continue

#         # Custom hpp profile path.
#         # We keep graph-level input/output accounting, and add the exact malloc
#         # footprint of the hpp implementation.
#         inputs_info = []
#         input_live_bytes = 0
#         for inp in node.input:
#             if not inp or inp in init_names:
#                 continue
#             shp = get_shape(inp)
#             dtype = get_dtype(inp)
#             inputs_info.append({
#                 "name": inp,
#                 "shape": shp,
#                 "dtype": dtype,
#                 "bpe": int(activation_bpe),
#                 "bytes_orig": int(_shape_numel_or_zero(shp) * activation_bpe),
#                 "bytes_aligned": int(_shape_numel_or_zero(shp) * activation_bpe),
#                 "is_initializer": False,
#                 "is_graph_input": (inp in graph_input_names),
#             })
#             # Input tensor itself is already live in the graph; no extra malloc here.
#             # The hpp-specific input scratch is modeled as part of the custom profile.

#         # Determine persistent output sizes.
#         outputs_info = []
#         output_live_bytes = 0
#         for out in node.output:
#             if not out:
#                 continue
#             shp = get_shape(out)
#             dtype = get_dtype(out)
#             out_bytes = output_overrides.get(out, None)
#             if out_bytes is None:
#                 out_bytes = tensor_size_from_shape(shp, activation_bpe, pad_w_multiple=None)
#             outputs_info.append({
#                 "name": out,
#                 "shape": shp,
#                 "dtype": dtype,
#                 "bpe": int(activation_bpe),
#                 "bytes_orig": int(out_bytes),
#                 "bytes_aligned": int(out_bytes),
#             })
#             output_live_bytes += int(out_bytes)

#         # Peak addition is the hpp-specific peak over live_before.
#         peak_after_custom = int(live_before + peak_extra_bytes)
#         peak_bytes = max(peak_bytes, peak_after_custom)

#         # Update persistent outputs.
#         for out_info in outputs_info:
#             out_name = out_info["name"]
#             out_bytes = int(out_info["bytes_aligned"])
#             live_sizes[out_name] = out_bytes
#             live_bytes += out_bytes

#         # Custom temporaries are not kept after the node.
#         # Since peak_extra_bytes already included them, only persistent outputs stay live.
#         peak_bytes = max(peak_bytes, live_bytes)

#         # Release consumed activation inputs whose last use ends here.
#         for inp in node.input:
#             if not inp or inp in init_names or inp in graph_input_names:
#                 continue
#             if inp in live_sizes:
#                 remaining_uses[inp] = remaining_uses.get(inp, 0) - 1
#                 if remaining_uses[inp] <= 0 and inp not in graph_output_names:
#                     live_bytes -= live_sizes.pop(inp)

#         # Free node outputs immediately if they are dead and not graph outputs
#         for out in node.output:
#             if not out:
#                 continue
#             if remaining_uses.get(out, 0) <= 0 and out not in graph_output_names:
#                 if out in live_sizes:
#                     live_bytes -= live_sizes.pop(out)

#         per_node.append({
#             "node_idx": idx,
#             "op_type": op,
#             "node_name": node.name if node.name else f"node_{idx}",
#             "profile": profile_name,
#             "live_before": int(live_before),
#             "node_ifm_bytes": 0,
#             "node_ofm_bytes": int(output_live_bytes),
#             "node_temp_bytes": int(max(0, peak_extra_bytes - output_live_bytes)),
#             "peak_after_ifm": int(peak_after_custom),
#             "peak_after_ofm": int(live_bytes),
#             "live_after": int(live_bytes),
#             "inputs": inputs_info,
#             "outputs": outputs_info,
#             "notes": notes,
#         })

#     final_cleanup_bytes = live_bytes
#     live_bytes = 0

#     raw_heap_bytes = int(peak_bytes)
#     heap_peak_scaled = int(raw_heap_bytes * float(heap_scale_factor))

#     return {
#         "reservation_input_bytes": int(reservation_input_bytes),
#         "reservation_input_info": reservation_input_info,
#         "static_outputs_bytes": int(static_outputs_bytes),
#         "static_outputs_info": static_outputs_info,
#         "raw_heap_bytes": int(raw_heap_bytes),
#         "heap_peak_scaled": int(heap_peak_scaled),
#         "scale_factor": float(heap_scale_factor),
#         "final_cleanup_bytes": int(final_cleanup_bytes),
#         "per_node": per_node,
#     }


# def estimate_ins_bytes(base_ins_size=16384, ins_scale=0.0):
#     return int(float(base_ins_size) * float(ins_scale))


# def peak_total_from_onnx(
#     onnx_path,
#     sections_path=None,   # kept for compatibility; currently unused
#     verbose=False,
#     align=8,
#     heap_scale_factor=1.0,
#     assume_dtype="int8",
#     base_ins_size=16384,
#     ins_scale=0.0,
# ):
#     model = onnx.load(onnx_path)
#     model = infer_shapes_safe(model)
#     val_map = get_value_shape_and_dtype_map(model)

#     activation_bpe = assume_dtype_to_bpe(assume_dtype)
#     weight_bpe = activation_bpe

#     weight_total_bytes, weights_info = compute_weight_bytes(model, weight_bpe=weight_bpe)

#     heap_info = compute_heap_peak_runtime_style(
#         model,
#         val_map,
#         align=align,
#         heap_scale_factor=heap_scale_factor,
#         activation_bpe=activation_bpe,
#     )

#     ins_bytes = estimate_ins_bytes(
#         base_ins_size=base_ins_size,
#         ins_scale=ins_scale,
#     )

#     total_estimate = int(weight_total_bytes + ins_bytes + heap_info["heap_peak_scaled"])

#     if verbose:
#         human = lambda b: (
#             f"{b / (1 << 20):.3f} MB"
#             if b >= (1 << 20)
#             else (f"{b / (1 << 10):.2f} KB" if b >= 1024 else f"{b} B")
#         )

#         print("=== BASIC MODEL INFO ===")
#         print("onnx:", onnx_path)
#         print("num_nodes:", len(model.graph.node), "num_initializers:", len(model.graph.initializer))
#         print("assume_dtype:", assume_dtype, "activation_bpe:", activation_bpe)
#         print()

#         print("=== GRAPH INPUTS/VALUES ===")
#         for k, v in val_map.items():
#             shp = v.get("shape")
#             dt = v.get("dtype")
#             if shp is not None:
#                 print(
#                     "value:", k,
#                     " shape=", shp,
#                     " dtype=", dt,
#                     " bytes=", tensor_size_from_shape(shp, activation_bpe, pad_w_multiple=16)
#                 )
#         print()

#         print("=== PER-NODE SHAPE / SIZE REPORT (runtime-style) ===")
#         for n in heap_info["per_node"]:
#             print(
#                 f"node[{n['node_idx']}] {n['op_type']} name={n['node_name']} profile={n.get('profile','?')}\n"
#                 f"  live_before={n['live_before']}  ifm={n['node_ifm_bytes']}  ofm={n['node_ofm_bytes']}  "
#                 f"temp={n.get('node_temp_bytes', 0)}  peak_after={n['peak_after_ifm']}  live_after={n['live_after']}"
#             )
#             for inp in n["inputs"]:
#                 print(
#                     "  in :",
#                     inp.get("name"),
#                     " shape=",
#                     inp.get("shape"),
#                     " bytes_orig=",
#                     inp.get("bytes_orig"),
#                     " bytes_aligned=",
#                     inp.get("bytes_aligned"),
#                 )
#             for out in n["outputs"]:
#                 print(
#                     "  out:",
#                     out.get("name"),
#                     " shape=",
#                     out.get("shape"),
#                     " bytes_orig=",
#                     out.get("bytes_orig"),
#                     " bytes_aligned=",
#                     out.get("bytes_aligned"),
#                 )
#             if n.get("notes"):
#                 for note in n["notes"]:
#                     print("  note:", note)
#             print()

#         print("=== WEIGHT ESTIMATE ===")
#         print("weight_total_bytes:", weight_total_bytes, human(weight_total_bytes))
#         print()

#         print("=== HEAP ESTIMATE ===")
#         print("reservation_input_bytes:", heap_info["reservation_input_bytes"], human(heap_info["reservation_input_bytes"]))
#         print("static_outputs_bytes:", heap_info["static_outputs_bytes"], human(heap_info["static_outputs_bytes"]))
#         print("raw_heap_bytes (peak live bytes):", heap_info["raw_heap_bytes"], human(heap_info["raw_heap_bytes"]))
#         print("heap_scale_factor:", heap_info["scale_factor"])
#         print("heap_peak_scaled:", heap_info["heap_peak_scaled"], human(heap_info["heap_peak_scaled"]))
#         print("final_cleanup_bytes:", heap_info["final_cleanup_bytes"], human(heap_info["final_cleanup_bytes"]))
#         print()

#         print("=== INS ESTIMATE ===")
#         print("base_ins_size:", base_ins_size)
#         print("ins_scale:", ins_scale)
#         print("ins_bytes:", ins_bytes, human(ins_bytes))
#         print()

#         print("=== FINAL ===")
#         print("total_estimate (weight + ins + heap):", total_estimate, human(total_estimate))

#     return {
#         "total_estimate": int(total_estimate),
#         "weight": {
#             "weight_total_bytes": int(weight_total_bytes),
#             "weights_info": weights_info,
#         },
#         "ins": {
#             "base_ins_size": int(base_ins_size),
#             "ins_scale": float(ins_scale),
#             "ins_bytes": int(ins_bytes),
#         },
#         "heap": heap_info,
#         # backward-compatible alias; old callers can still read elf_total_bytes
#         "elf": {
#             "elf_total_bytes": int(weight_total_bytes + ins_bytes),
#             "weight_bytes": int(weight_total_bytes),
#             "ins_bytes": int(ins_bytes),
#         },
#     }


# # ---------------- CLI -------------
# if __name__ == "__main__":
#     p = argparse.ArgumentParser()
#     p.add_argument("--onnx", required=True)
#     p.add_argument("--sections", required=False)
#     p.add_argument("--verbose", action="store_true")
#     p.add_argument("--align", type=int, default=8)
#     p.add_argument("--heap-scale", type=float, default=1.0)
#     p.add_argument("--assume-dtype", choices=["int8", "float32"], default="int8")
#     p.add_argument("--base-ins", type=float, default=16384.0)
#     p.add_argument("--ins-scale", type=float, default=0.0)
#     args = p.parse_args()

#     res = peak_total_from_onnx(
#         args.onnx,
#         sections_path=args.sections,
#         verbose=args.verbose,
#         align=args.align,
#         heap_scale_factor=args.heap_scale,
#         assume_dtype=args.assume_dtype,
#         base_ins_size=args.base_ins,
#         ins_scale=args.ins_scale,
#     )

#     if args.verbose:
#         pprint.pprint(res)



#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ONNX peak memory estimator (runtime-style SRAM peak).

This version uses only real ONNX op types plus feature-based recognition:
  - Conv / ConvTranspose: 1D vs 2D by input rank
  - Conv2D: depthwise / pointwise / standard recognized by groups + kernel shape
  - Gemm / MatMul: matrix-shape based Gemm_i8_tiny-style heap profile

It distinguishes:
  - graph-resident activation buffers
  - node-internal malloc buffers from the runtime/hpp profile
  - parameter bytes (weight bucket) computed from assumed dtype and consumer-aware padding

Buckets returned:
  - weight: parameter bytes
  - ins: instruction reserve bytes
  - heap: activation peak bytes
"""

import argparse
import pprint
from collections import defaultdict
from typing import Dict, List

import onnx
import numpy as np
from onnx import TensorProto, helper, mapping, numpy_helper, shape_inference


# -----------------------
# helpers
# -----------------------
def align_up(x, align):
    if align == 0:
        return x
    return ((x + align - 1) // align) * align


def pad_dim_to_multiple(x, mult):
    if mult is None or mult <= 1:
        return x
    if x is None:
        return x
    x = int(x)
    return int(((x + mult - 1) // mult) * mult)


def assume_dtype_to_bpe(assume_dtype: str) -> int:
    dt = str(assume_dtype).strip().lower()
    if dt in ("int8", "uint8"):
        return 1
    if dt in ("float32", "fp32", "float"):
        return 4
    raise ValueError(f"Unsupported assume_dtype: {assume_dtype}")


def _dim_to_int(d):
    try:
        if d is None:
            return None
        if hasattr(d, "dim_value"):
            return d.dim_value if d.dim_value > 0 else None
        return int(d)
    except Exception:
        return None


def shape_numel(shape):
    if not shape:
        return 0
    prod = 1
    for d in shape:
        prod *= int(d if d is not None and int(d) > 0 else 1)
    return int(prod)


def tensor_size_from_shape(shape, bpe, pad_w_multiple=None):
    """
    shape: list/tuple, may contain None
    pad_w_multiple: if provided and len(shape) >= 2, pad the last dimension to this multiple
    """
    if not shape:
        return 0

    shp = list(shape)
    if pad_w_multiple and len(shp) >= 2:
        w = shp[-1] if shp[-1] is not None else 1
        shp[-1] = pad_dim_to_multiple(w, pad_w_multiple)

    prod = 1
    for d in shp:
        prod *= int(d if d is not None else 1)

    return int(prod * int(bpe))


def infer_shapes_safe(model):
    try:
        return shape_inference.infer_shapes(model)
    except Exception:
        return model


def get_value_shape_and_dtype_map(model):
    """
    Build a map name -> {shape: [...], dtype: TensorProto.*}
    Covers graph inputs / outputs / value_info / initializers where possible.
    """
    info = {}

    def record(vi):
        try:
            tensor_type = vi.type.tensor_type
            elem = tensor_type.elem_type
            shape = [d.dim_value if d.dim_value > 0 else None for d in tensor_type.shape.dim]
            info[vi.name] = {"shape": shape, "dtype": elem}
        except Exception:
            pass

    for vi in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        record(vi)

    for ini in model.graph.initializer:
        try:
            arr = numpy_helper.to_array(ini)
            info.setdefault(ini.name, {})["shape"] = list(arr.shape)
            info.setdefault(ini.name, {})["dtype"] = mapping.NP_TYPE_TO_TENSOR_TYPE.get(arr.dtype, None)
        except Exception:
            pass

    return info


def build_initializer_map(model):
    init_map = {}
    for ini in model.graph.initializer:
        try:
            arr = numpy_helper.to_array(ini)
            init_map[ini.name] = {"shape": list(arr.shape), "dtype": arr.dtype}
        except Exception:
            init_map[ini.name] = {"shape": list(ini.dims), "dtype": None}
    return init_map


def build_consumer_map(model):
    """
    consumers[name] = list of (node_idx, node_obj)
    """
    consumers = defaultdict(list)
    for idx, node in enumerate(model.graph.node):
        for inp in node.input:
            if inp:
                consumers[inp].append((idx, node))
    return consumers


def get_attr(node, name, default=None):
    for a in node.attribute:
        if a.name == name:
            try:
                return onnx.helper.get_attribute_value(a)
            except Exception:
                return default
    return default


def get_attr_int(node, name, default=0):
    val = get_attr(node, name, default)
    if isinstance(val, (list, tuple)):
        if len(val) == 0:
            return default
        return int(val[0])
    try:
        return int(val)
    except Exception:
        return default


def get_attr_ints(node, name, default=None):
    val = get_attr(node, name, default)
    if val is None:
        return default
    if isinstance(val, np.ndarray):
        return [int(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [int(x) for x in val]
    try:
        return [int(val)]
    except Exception:
        return default


def get_shape_for_name(val_map, name):
    return val_map.get(name, {}).get("shape", None)


def get_dtype_for_name(val_map, name):
    return val_map.get(name, {}).get("dtype", None)


def get_first_activation_input(node, init_names):
    for inp in node.input:
        if inp and inp not in init_names:
            return inp
    return None


def get_node_pads(node):
    pads = get_attr_ints(node, "pads", None)
    if pads is not None and len(pads) > 0:
        return [int(x) for x in pads]
    return None


def apply_spatial_pads(shape, pads):
    """
    Apply spatial pads to shape.
    For NCHW-like tensors:
      pads = [pad_top, pad_left, pad_bottom, pad_right]  -> H/W
    More generally:
      pads length = 2 * spatial_rank, applied to the last spatial_rank dims.
    """
    if shape is None:
        return None

    shp = list(shape)
    if not pads:
        return shp

    pads = [int(x) for x in pads]
    spatial_rank = len(pads) // 2
    if spatial_rank <= 0 or len(shp) < spatial_rank + 2:
        return shp

    beg = pads[:spatial_rank]
    end = pads[spatial_rank:]

    for i in range(spatial_rank):
        idx = len(shp) - spatial_rank + i
        dim = shp[idx] if shp[idx] is not None else 1
        shp[idx] = int(dim) + beg[i] + end[i]

    return shp


def ifm_bytes_from_shape(shape, bpe, align=8, act_w_pad=16, pads=None):
    """
    Legacy IFM rule used by the previous 2D estimator:
      - apply op pads first
      - then pad W / last spatial dim to a multiple
      - align total bytes
    """
    shp = apply_spatial_pads(shape, pads)
    bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=act_w_pad)
    bytes_aligned = align_up(int(bytes_orig), align)
    return int(bytes_aligned), shp, int(bytes_orig)


def ofm_bytes_from_shape(shape, bpe, align=8):
    """
    Legacy OFM rule:
      - for 4D tensors in NCHW, pad C dimension to 16
      - otherwise, pad last dimension to 16 as fallback
    """
    if shape is None:
        return 0, None, 0

    shp = list(shape)
    if len(shp) >= 4:
        c = shp[1] if shp[1] is not None else 1
        shp[1] = pad_dim_to_multiple(c, 16)
    elif len(shp) >= 2:
        last = shp[-1] if shp[-1] is not None else 1
        shp[-1] = pad_dim_to_multiple(last, 16)

    bytes_orig = tensor_size_from_shape(shp, bpe, pad_w_multiple=None)
    bytes_aligned = align_up(int(bytes_orig), align)
    return int(bytes_aligned), shp, int(bytes_orig)


def should_apply_spatial_pad_to_ifm(op_type):
    return op_type in {"Conv", "ConvTranspose", "MaxPool", "AveragePool"}


# -----------------------
# parameter / weight bytes
# -----------------------
def _initializer_bytes_for_consumer(arr, consumer_node, weight_bpe=1, weight_pad=16):
    """
    Consumer-aware padding:
      - Conv: pad dim0
      - ConvTranspose: pad dim1 if present, else dim0
      - Gemm: pad output dimension (depends on transB)
      - MatMul: pad last dimension
      - 1-D bias: pad length
    """
    size_elems = int(arr.size)
    if not weight_pad or weight_pad <= 1:
        return size_elems

    op = consumer_node.op_type

    # 1-D bias-like
    if getattr(arr, "ndim", 0) == 1:
        L = int(arr.shape[0]) if arr.shape[0] is not None else 1
        padded_L = pad_dim_to_multiple(L, weight_pad)
        if L > 0:
            return int((size_elems // L) * padded_L)
        return size_elems

    # Conv family
    if op == "Conv":
        O = int(arr.shape[0]) if arr.shape and len(arr.shape) >= 1 and arr.shape[0] is not None else 1
        padded_O = pad_dim_to_multiple(O, weight_pad)
        if O > 0:
            return int((size_elems // O) * padded_O)
        return size_elems

    if op == "ConvTranspose":
        # ConvTranspose weight layout in ONNX is [C_in, C_out/groups, ...]
        dim = 1 if len(arr.shape) >= 2 else 0
        O = int(arr.shape[dim]) if arr.shape and len(arr.shape) > dim and arr.shape[dim] is not None else 1
        padded_O = pad_dim_to_multiple(O, weight_pad)
        if O > 0:
            return int((size_elems // O) * padded_O)
        return size_elems

    # Gemm
    if op == "Gemm":
        trans_b = get_attr_int(consumer_node, "transB", 0)
        if len(arr.shape) >= 2:
            align_dim = 0 if trans_b else 1
            if align_dim >= len(arr.shape):
                align_dim = len(arr.shape) - 1
            D = int(arr.shape[align_dim]) if arr.shape[align_dim] is not None else 1
            padded_D = pad_dim_to_multiple(D, weight_pad)
            if D > 0:
                return int((size_elems // D) * padded_D)
        return size_elems

    # MatMul
    if op == "MatMul":
        if len(arr.shape) >= 2:
            D = int(arr.shape[-1]) if arr.shape[-1] is not None else 1
            padded_D = pad_dim_to_multiple(D, weight_pad)
            if D > 0:
                return int((size_elems // D) * padded_D)
        return size_elems

    # generic fallback: pad last dim
    last = int(arr.shape[-1]) if len(arr.shape) > 0 and arr.shape[-1] is not None else 1
    padded_last = pad_dim_to_multiple(last, weight_pad)
    if last > 0:
        return int((size_elems // last) * padded_last)
    return size_elems


def compute_weight_bytes(model, weight_bpe=1, weight_pad=16):
    """
    Sum parameter bytes using assumed dtype, with consumer-aware padding.
    Returns total bytes and per-initializer info.
    """
    consumers = build_consumer_map(model)

    total = 0
    infos = []
    for ini in model.graph.initializer:
        arr = numpy_helper.to_array(ini)
        cons = consumers.get(ini.name, [])
        if cons:
            cand_sizes = []
            for _, node in cons:
                numel = _initializer_bytes_for_consumer(arr, node, weight_bpe=weight_bpe, weight_pad=weight_pad)
                cand_sizes.append(int(numel * int(weight_bpe)))
            assumed_bytes = max(cand_sizes) if cand_sizes else int(arr.size * int(weight_bpe))
        else:
            assumed_bytes = int(arr.size * int(weight_bpe))

        total += assumed_bytes
        infos.append({
            "name": ini.name,
            "shape": list(arr.shape),
            "raw_dtype": mapping.NP_TYPE_TO_TENSOR_TYPE.get(arr.dtype, None),
            "raw_nbytes": int(arr.nbytes),
            "assumed_bpe": int(weight_bpe),
            "bytes": int(assumed_bytes),
        })

    return int(total), infos


# -----------------------
# feature-based hpp profiles
# -----------------------
def _safe_dim(shape, idx, default=1):
    if shape is None or len(shape) <= idx:
        return default
    v = shape[idx]
    if v is None:
        return default
    try:
        v = int(v)
        return v if v > 0 else default
    except Exception:
        return default


def _classify_conv2d_kind(node, val_map, init_map):
    """
    Returns: 'conv1d', 'depthwise', 'pointwise', 'standard', or 'unknown'
    """
    x_name = get_first_activation_input(node, set(init_map.keys()))
    x_shape = get_shape_for_name(val_map, x_name) if x_name else None
    w_shape = get_shape_for_name(
        val_map, node.input[1] if len(node.input) > 1 else None
    )
    if w_shape is None:
        return "unknown"

    rank = len(x_shape) if x_shape is not None else None
    if rank in (2, 3):
        return "conv1d"

    if rank == 4 and len(w_shape) >= 4:
        groups = get_attr_int(node, "group", 1)
        in_c = _safe_dim(x_shape, 1, 1)
        out_c = _safe_dim(w_shape, 0, 1)
        k_h = _safe_dim(w_shape, -2, 1)
        k_w = _safe_dim(w_shape, -1, 1)

        # Depthwise: groups == in_channels, output channels are channel-multiplied
        if groups == in_c and in_c > 0 and out_c % in_c == 0:
            return "depthwise"

        # Pointwise: 1x1 kernel with groups=1
        if groups == 1 and k_h == 1 and k_w == 1:
            return "pointwise"

        return "standard"

    return "standard"


def _conv_profile(node, val_map, init_map, activation_bpe, align=8):
    """
    Real ONNX Conv/ConvTranspose profile:
      - Conv rank-2/3: treated as 1D conv behavior
      - Conv rank-4: recognized as depthwise / pointwise / standard
      - ConvTranspose: standard 2D-style profile
    """
    op = node.op_type
    out_names = [o for o in node.output if o]
    output_overrides: Dict[str, int] = {}
    notes: List[str] = []

    x_name = get_first_activation_input(node, set(init_map.keys()))
    x_shape = get_shape_for_name(val_map, x_name) if x_name else None
    out_name = out_names[0] if out_names else None
    out_shape = get_shape_for_name(val_map, out_name) if out_name else None

    if x_shape is None or out_shape is None:
        return None, 0, output_overrides, notes

    kind = "standard"
    if op == "Conv":
        kind = _classify_conv2d_kind(node, val_map, init_map)
    elif op == "ConvTranspose":
        kind = "transpose"

    # input scratch: apply op pads first, then last-dim pad to 16
    node_pads = get_node_pads(node) if op in {"Conv", "ConvTranspose"} else None
    input_bytes, _, _ = ifm_bytes_from_shape(
        x_shape, activation_bpe, align=align, act_w_pad=16, pads=node_pads
    )

    # output malloc size
    if kind == "conv1d":
        output_bytes, _, _ = ofm_bytes_from_shape(out_shape, activation_bpe, align=align)
        # For 1D output, fallback to last-dim padding rather than C-pad.
        if len(out_shape) <= 3:
            output_bytes = align_up(tensor_size_from_shape(out_shape, activation_bpe, pad_w_multiple=16), align)
    else:
        if len(out_shape) >= 4:
            output_bytes, _, _ = ofm_bytes_from_shape(out_shape, activation_bpe, align=align)
        else:
            output_bytes = align_up(tensor_size_from_shape(out_shape, activation_bpe, pad_w_multiple=16), align)

    output_overrides[out_name] = int(output_bytes)
    peak_extra = int(input_bytes + output_bytes)

    notes.append(f"{op} profile kind={kind}")
    return op, peak_extra, output_overrides, notes


def _matmul_like_profile(node, val_map, init_map, activation_bpe, align=8):
    """
    Gemm / MatMul profile based on matrix dimensions only.

    Heap model:
      input_blockB    = K * N_padded
      output_blockD   = M * N_padded
      output_true     = M * N
      peak_extra      = input_blockB + output_blockD + output_true

    This mirrors the Gemm_i8_tiny-style peak with N padded to 16,
    without relying on any pseudo-op name.
    """
    op = node.op_type
    out_names = [o for o in node.output if o]
    output_overrides: Dict[str, int] = {}
    notes: List[str] = []

    a_name = node.input[0] if len(node.input) > 0 else None
    b_name = node.input[1] if len(node.input) > 1 else None

    a_shape = get_shape_for_name(val_map, a_name) if a_name else None
    b_shape = get_shape_for_name(val_map, b_name) if b_name else None
    if a_shape is None or b_shape is None:
        return None, 0, output_overrides, notes

    # Only support true 2D cases here; otherwise fallback to legacy path.
    if len(a_shape) < 2 or len(b_shape) < 2:
        return None, 0, output_overrides, notes

    # Gemm honors transA/transB; MatMul does not.
    trans_a = get_attr_int(node, "transA", 0) if op == "Gemm" else 0
    trans_b = get_attr_int(node, "transB", 0) if op == "Gemm" else 0

    m = _safe_dim(a_shape, 1 if trans_a else 0, 1)
    k_a = _safe_dim(a_shape, 0 if trans_a else 1, 1)
    if op == "Gemm" and trans_b:
        n = _safe_dim(b_shape, 0, 1)
        k_b = _safe_dim(b_shape, 1, 1)
    else:
        n = _safe_dim(b_shape, 1, 1)
        k_b = _safe_dim(b_shape, 0, 1)

    if k_a <= 0 or k_b <= 0:
        return None, 0, output_overrides, notes

    k = min(int(k_a), int(k_b))
    n = max(int(n), 1)
    m = max(int(m), 1)

    us = 16
    n_pad = ((n + us - 1) // us) * us

    input_blockB = int(k * n_pad * activation_bpe)
    output_blockD = int(m * n_pad * activation_bpe)
    output_true = int(m * n * activation_bpe)

    if out_names:
        output_overrides[out_names[0]] = output_true

    peak_extra = int(input_blockB + output_blockD + output_true)
    notes.append(f"{op} uses Gemm_i8_tiny-style profile; N padded {n}->{n_pad}")
    return op, peak_extra, output_overrides, notes


def custom_heap_profile_for_node(node, val_map, init_map, activation_bpe, align=8):
    """
    Returns:
      (profile_name, peak_extra_bytes, output_size_overrides, notes)

    If None is returned, caller should use legacy activation accounting.
    """
    op = node.op_type

    if op in {"Conv", "ConvTranspose"}:
        return _conv_profile(node, val_map, init_map, activation_bpe, align=align)

    if op in {"Gemm", "MatMul"}:
        return _matmul_like_profile(node, val_map, init_map, activation_bpe, align=align)

    return None, 0, {}, []


# -----------------------
# runtime-style heap simulation
# -----------------------
def compute_heap_peak_runtime_style(model, val_map, align=8, heap_scale_factor=1.0, activation_bpe=1):
    graph_input_names = {vi.name for vi in model.graph.input}
    graph_output_names = {vo.name for vo in model.graph.output}
    init_names = {ini.name for ini in model.graph.initializer}

    consumers = build_consumer_map(model)
    remaining_uses = {name: len(lst) for name, lst in consumers.items()}

    live_sizes = {}
    live_bytes = 0
    peak_bytes = 0

    reservation_input_bytes = 0
    reservation_input_info = []
    static_outputs_bytes = 0
    static_outputs_info = []
    per_node = []

    def get_shape(name):
        return val_map.get(name, {}).get("shape", None)

    def get_dtype(name):
        return val_map.get(name, {}).get("dtype", None)

    # 1) Allocate graph.inputs first (legacy-style)
    for vi in model.graph.input:
        if vi.name in init_names:
            continue

        shp = get_shape(vi.name)
        dtype = get_dtype(vi.name)
        bytes_aligned, shp_eff, bytes_orig = ifm_bytes_from_shape(
            shp, activation_bpe, align=align, act_w_pad=16, pads=None
        )

        info = {
            "name": vi.name,
            "shape": shp_eff,
            "dtype": dtype,
            "bpe": int(activation_bpe),
            "bytes_orig": int(bytes_orig),
            "bytes_aligned": int(bytes_aligned),
        }
        reservation_input_info.append(info)
        reservation_input_bytes += bytes_aligned

        live_sizes[vi.name] = bytes_aligned
        live_bytes += bytes_aligned
        peak_bytes = max(peak_bytes, live_bytes)

    # 2) graph.output info for reporting only
    for vo in model.graph.output:
        shp = get_shape(vo.name)
        dtype = get_dtype(vo.name)
        bytes_aligned, shp_eff, bytes_orig = ofm_bytes_from_shape(shp, activation_bpe, align=align)
        static_outputs_info.append({
            "name": vo.name,
            "shape": shp_eff,
            "dtype": dtype,
            "bpe": int(activation_bpe),
            "bytes_orig": int(bytes_orig),
            "bytes_aligned": int(bytes_aligned),
        })
        static_outputs_bytes += bytes_aligned

    # 3) node-by-node runtime simulation
    for idx, node in enumerate(model.graph.node):
        op = node.op_type
        live_before = live_bytes

        profile_name, peak_extra_bytes, output_overrides, notes = custom_heap_profile_for_node(
            node, val_map, build_initializer_map(model), activation_bpe, align=align
        )

        if profile_name is None:
            # Legacy path: approximate IFM/OFM scratch behavior.
            node_pads = get_node_pads(node) if should_apply_spatial_pad_to_ifm(op) else None

            inputs_info = []
            ifm_bytes = 0
            act_input_seen = 0
            for inp in node.input:
                if not inp or inp in init_names:
                    continue

                shp = get_shape(inp)
                dtype = get_dtype(inp)
                pads = node_pads if act_input_seen == 0 else None
                bytes_aligned, shp_eff, bytes_orig = ifm_bytes_from_shape(
                    shp, activation_bpe, align=align, act_w_pad=16, pads=pads
                )
                act_input_seen += 1

                inputs_info.append({
                    "name": inp,
                    "shape": shp_eff,
                    "dtype": dtype,
                    "bpe": int(activation_bpe),
                    "bytes_orig": int(bytes_orig),
                    "bytes_aligned": int(bytes_aligned),
                    "is_initializer": False,
                    "is_graph_input": (inp in graph_input_names),
                })
                ifm_bytes += bytes_aligned

            live_bytes += ifm_bytes
            peak_bytes = max(peak_bytes, live_bytes)
            peak_after_ifm = live_bytes

            outputs_info = []
            ofm_bytes = 0
            for out in node.output:
                if not out:
                    continue
                shp = get_shape(out)
                dtype = get_dtype(out)
                bytes_aligned, shp_eff, bytes_orig = ofm_bytes_from_shape(shp, activation_bpe, align=align)
                outputs_info.append({
                    "name": out,
                    "shape": shp_eff,
                    "dtype": dtype,
                    "bpe": int(activation_bpe),
                    "bytes_orig": int(bytes_orig),
                    "bytes_aligned": int(bytes_aligned),
                })
                ofm_bytes += bytes_aligned

                live_sizes[out] = bytes_aligned
                live_bytes += bytes_aligned
                peak_bytes = max(peak_bytes, live_bytes)

            peak_after_ofm = live_bytes

            # Free IFM scratch after compute
            live_bytes -= ifm_bytes

            # Free consumed activation inputs whose last use ends here,
            # but do NOT free graph inputs here.
            for inp in node.input:
                if not inp or inp in init_names or inp in graph_input_names:
                    continue
                if inp in live_sizes:
                    remaining_uses[inp] = remaining_uses.get(inp, 0) - 1
                    if remaining_uses[inp] <= 0 and inp not in graph_output_names:
                        live_bytes -= live_sizes.pop(inp)

            # Free node outputs immediately if they are dead and not graph outputs
            for out in node.output:
                if not out:
                    continue
                if remaining_uses.get(out, 0) <= 0 and out not in graph_output_names:
                    if out in live_sizes:
                        live_bytes -= live_sizes.pop(out)

            per_node.append({
                "node_idx": idx,
                "op_type": op,
                "node_name": node.name if node.name else f"node_{idx}",
                "profile": "legacy",
                "live_before": int(live_before),
                "node_ifm_bytes": int(ifm_bytes),
                "node_ofm_bytes": int(ofm_bytes),
                "node_temp_bytes": 0,
                "peak_after_ifm": int(peak_after_ifm),
                "peak_after_ofm": int(peak_after_ofm),
                "live_after": int(live_bytes),
                "inputs": inputs_info,
                "outputs": outputs_info,
                "notes": [],
            })
            continue

        # Custom hpp profile path.
        inputs_info = []
        for inp in node.input:
            if not inp or inp in init_names:
                continue
            shp = get_shape(inp)
            dtype = get_dtype(inp)
            inputs_info.append({
                "name": inp,
                "shape": shp,
                "dtype": dtype,
                "bpe": int(activation_bpe),
                "bytes_orig": int(shape_numel(shp) * activation_bpe if shp is not None else 0),
                "bytes_aligned": int(shape_numel(shp) * activation_bpe if shp is not None else 0),
                "is_initializer": False,
                "is_graph_input": (inp in graph_input_names),
            })

        outputs_info = []
        output_live_bytes = 0
        for out in node.output:
            if not out:
                continue
            shp = get_shape(out)
            dtype = get_dtype(out)
            out_bytes = output_overrides.get(out, None)
            if out_bytes is None:
                out_bytes = tensor_size_from_shape(shp, activation_bpe, pad_w_multiple=None)
            outputs_info.append({
                "name": out,
                "shape": shp,
                "dtype": dtype,
                "bpe": int(activation_bpe),
                "bytes_orig": int(out_bytes),
                "bytes_aligned": int(out_bytes),
            })
            output_live_bytes += int(out_bytes)

        peak_after_custom = int(live_before + max(peak_extra_bytes, output_live_bytes))
        peak_bytes = max(peak_bytes, peak_after_custom)

        # Persistent outputs stay live.
        for out_info in outputs_info:
            out_name = out_info["name"]
            out_bytes = int(out_info["bytes_aligned"])
            live_sizes[out_name] = out_bytes
            live_bytes += out_bytes

        # Release consumed activation inputs whose last use ends here.
        for inp in node.input:
            if not inp or inp in init_names or inp in graph_input_names:
                continue
            if inp in live_sizes:
                remaining_uses[inp] = remaining_uses.get(inp, 0) - 1
                if remaining_uses[inp] <= 0 and inp not in graph_output_names:
                    live_bytes -= live_sizes.pop(inp)

        # Free node outputs immediately if they are dead and not graph outputs
        for out in node.output:
            if not out:
                continue
            if remaining_uses.get(out, 0) <= 0 and out not in graph_output_names:
                if out in live_sizes:
                    live_bytes -= live_sizes.pop(out)

        per_node.append({
            "node_idx": idx,
            "op_type": op,
            "node_name": node.name if node.name else f"node_{idx}",
            "profile": profile_name,
            "live_before": int(live_before),
            "node_ifm_bytes": 0,
            "node_ofm_bytes": int(output_live_bytes),
            "node_temp_bytes": int(max(0, peak_extra_bytes - output_live_bytes)),
            "peak_after_ifm": int(peak_after_custom),
            "peak_after_ofm": int(live_bytes),
            "live_after": int(live_bytes),
            "inputs": inputs_info,
            "outputs": outputs_info,
            "notes": notes,
        })

    final_cleanup_bytes = live_bytes
    live_bytes = 0

    raw_heap_bytes = int(peak_bytes)
    heap_peak_scaled = int(raw_heap_bytes * float(heap_scale_factor))

    return {
        "reservation_input_bytes": int(reservation_input_bytes),
        "reservation_input_info": reservation_input_info,
        "static_outputs_bytes": int(static_outputs_bytes),
        "static_outputs_info": static_outputs_info,
        "raw_heap_bytes": int(raw_heap_bytes),
        "heap_peak_scaled": int(heap_peak_scaled),
        "scale_factor": float(heap_scale_factor),
        "final_cleanup_bytes": int(final_cleanup_bytes),
        "per_node": per_node,
    }


def estimate_ins_bytes(base_ins_size=16384, ins_scale=0.0):
    return int(float(base_ins_size) * float(ins_scale))


def peak_total_from_onnx(
    onnx_path,
    sections_path=None,   # kept for compatibility; currently unused
    verbose=False,
    align=8,
    heap_scale_factor=1.0,
    assume_dtype="int8",
    base_ins_size=16384,
    ins_scale=0.0,
):
    model = onnx.load(onnx_path)
    model = infer_shapes_safe(model)
    val_map = get_value_shape_and_dtype_map(model)

    activation_bpe = assume_dtype_to_bpe(assume_dtype)
    weight_bpe = activation_bpe

    weight_total_bytes, weights_info = compute_weight_bytes(
        model, weight_bpe=weight_bpe, weight_pad=16
    )

    heap_info = compute_heap_peak_runtime_style(
        model,
        val_map,
        align=align,
        heap_scale_factor=heap_scale_factor,
        activation_bpe=activation_bpe,
    )

    ins_bytes = estimate_ins_bytes(
        base_ins_size=base_ins_size,
        ins_scale=ins_scale,
    )

    total_estimate = int(weight_total_bytes + ins_bytes + heap_info["heap_peak_scaled"])

    if verbose:
        human = lambda b: (
            f"{b / (1 << 20):.3f} MB"
            if b >= (1 << 20)
            else (f"{b / (1 << 10):.2f} KB" if b >= 1024 else f"{b} B")
        )

        print("=== BASIC MODEL INFO ===")
        print("onnx:", onnx_path)
        print("num_nodes:", len(model.graph.node), "num_initializers:", len(model.graph.initializer))
        print("assume_dtype:", assume_dtype, "activation_bpe:", activation_bpe)
        print()

        print("=== GRAPH INPUTS/VALUES ===")
        for k, v in val_map.items():
            shp = v.get("shape")
            dt = v.get("dtype")
            if shp is not None:
                print(
                    "value:", k,
                    " shape=", shp,
                    " dtype=", dt,
                    " bytes=", tensor_size_from_shape(shp, activation_bpe, pad_w_multiple=16)
                )
        print()

        print("=== PER-NODE SHAPE / SIZE REPORT (runtime-style) ===")
        for n in heap_info["per_node"]:
            print(
                f"node[{n['node_idx']}] {n['op_type']} name={n['node_name']} profile={n.get('profile', '?')}\n"
                f"  live_before={n['live_before']}  ifm={n['node_ifm_bytes']}  ofm={n['node_ofm_bytes']}  "
                f"temp={n.get('node_temp_bytes', 0)}  peak_after={n['peak_after_ifm']}  live_after={n['live_after']}"
            )
            for inp in n["inputs"]:
                print(
                    "  in :",
                    inp.get("name"),
                    " shape=",
                    inp.get("shape"),
                    " bytes_orig=",
                    inp.get("bytes_orig"),
                    " bytes_aligned=",
                    inp.get("bytes_aligned"),
                )
            for out in n["outputs"]:
                print(
                    "  out:",
                    out.get("name"),
                    " shape=",
                    out.get("shape"),
                    " bytes_orig=",
                    out.get("bytes_orig"),
                    " bytes_aligned=",
                    out.get("bytes_aligned"),
                )
            if n.get("notes"):
                for note in n["notes"]:
                    print("  note:", note)
            print()

        print("=== WEIGHT ESTIMATE ===")
        print("weight_total_bytes:", weight_total_bytes, human(weight_total_bytes))
        print()

        print("=== HEAP ESTIMATE ===")
        print("reservation_input_bytes:", heap_info["reservation_input_bytes"], human(heap_info["reservation_input_bytes"]))
        print("static_outputs_bytes:", heap_info["static_outputs_bytes"], human(heap_info["static_outputs_bytes"]))
        print("raw_heap_bytes (peak live bytes):", heap_info["raw_heap_bytes"], human(heap_info["raw_heap_bytes"]))
        print("heap_scale_factor:", heap_info["scale_factor"])
        print("heap_peak_scaled:", heap_info["heap_peak_scaled"], human(heap_info["heap_peak_scaled"]))
        print("final_cleanup_bytes:", heap_info["final_cleanup_bytes"], human(heap_info["final_cleanup_bytes"]))
        print()

        print("=== INS ESTIMATE ===")
        print("base_ins_size:", base_ins_size)
        print("ins_scale:", ins_scale)
        print("ins_bytes:", ins_bytes, human(ins_bytes))
        print()

        print("=== FINAL ===")
        print("total_estimate (weight + ins + heap):", total_estimate, human(total_estimate))

    return {
        "total_estimate": int(total_estimate),
        "weight": {
            "weight_total_bytes": int(weight_total_bytes),
            "weights_info": weights_info,
        },
        "ins": {
            "base_ins_size": int(base_ins_size),
            "ins_scale": float(ins_scale),
            "ins_bytes": int(ins_bytes),
        },
        "heap": heap_info,
        # backward-compatible alias
        "elf": {
            "elf_total_bytes": int(weight_total_bytes + ins_bytes),
            "weight_bytes": int(weight_total_bytes),
            "ins_bytes": int(ins_bytes),
        },
    }


# ---------------- CLI -------------
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", required=True)
    p.add_argument("--sections", required=False)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--align", type=int, default=8)
    p.add_argument("--heap-scale", type=float, default=1.0)
    p.add_argument("--assume-dtype", choices=["int8", "float32"], default="int8")
    p.add_argument("--base-ins", type=float, default=16384.0)
    p.add_argument("--ins-scale", type=float, default=0.0)
    args = p.parse_args()

    res = peak_total_from_onnx(
        args.onnx,
        sections_path=args.sections,
        verbose=args.verbose,
        align=args.align,
        heap_scale_factor=args.heap_scale,
        assume_dtype=args.assume_dtype,
        base_ins_size=args.base_ins,
        ins_scale=args.ins_scale,
    )

    if args.verbose:
        pprint.pprint(res)