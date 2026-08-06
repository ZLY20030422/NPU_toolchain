# # slicer_multi_io.py
# import argparse
# import onnx
# from onnx import helper, TensorProto
# from collections import deque, defaultdict
# import re
# import sys
#
# # ============================================================
# # Utils (kept from original)
# # ============================================================
# def safe(name: str) -> str:
#     return re.sub(r'[^0-9A-Za-z_]', '_', name)
#
# def safe_model(model):
#     for n in model.graph.node:
#         n.name = safe(n.name)
#         n.input[:] = [safe(i) for i in n.input]
#         n.output[:] = [safe(o) for o in n.output]
#     for t in model.graph.initializer:
#         t.name = safe(t.name)
#     for seq in (model.graph.input, model.graph.output, model.graph.value_info):
#         for vi in seq:
#             vi.name = safe(vi.name)
#
# def build_adjacency(graph):
#     prod = {}
#     cons = defaultdict(list)
#     for n in graph.node:
#         for o in n.output:
#             prod[o] = n.name
#         for i in n.input:
#             cons[i].append(n.name)
#     return prod, cons
#
# # ============================================================
# # Helpers for ValueInfo creation
# # ============================================================
# def _dim_to_int_or_none(d):
#     try:
#         if d.HasField('dim_value') and d.dim_value > 0:
#             return int(d.dim_value)
#     except Exception:
#         pass
#     try:
#         if d.dim_param:
#             s = str(d.dim_param)
#             if s.isdigit():
#                 return int(s)
#     except Exception:
#         pass
#     return None
#
# def make_vi_from_map(name, vi_map):
#     if name in vi_map and vi_map[name].type.HasField("tensor_type"):
#         t = vi_map[name].type.tensor_type
#         shape = None
#         try:
#             if t.HasField("shape"):
#                 dims = []
#                 for d in t.shape.dim:
#                     dims.append(_dim_to_int_or_none(d))
#                 shape = dims if len(dims) > 0 else None
#         except Exception:
#             shape = None
#         return helper.make_tensor_value_info(name=name, elem_type=t.elem_type, shape=shape)
#     else:
#         return helper.make_tensor_value_info(name=name, elem_type=TensorProto.FLOAT, shape=None)
#
# # ============================================================
# # Graph traversal (node-name based)
# # ============================================================
# def forward_reachable(graph, start_node_name):
#     node_map = {n.name: n for n in graph.node}
#     _, cons = build_adjacency(graph)
#     if start_node_name not in node_map:
#         return set()
#     seen = set([start_node_name])
#     q = deque([start_node_name])
#     while q:
#         cur = q.popleft()
#         for out in node_map[cur].output:
#             for nxt in cons.get(out, []):
#                 if nxt not in seen:
#                     seen.add(nxt)
#                     q.append(nxt)
#     return seen
#
# def backward_reachable(graph, end_node_name):
#     node_map = {n.name: n for n in graph.node}
#     prod, _ = build_adjacency(graph)
#     if end_node_name not in node_map:
#         return set()
#     seen = set([end_node_name])
#     q = deque([end_node_name])
#     while q:
#         cur = q.popleft()
#         for inp in node_map[cur].input:
#             p = prod.get(inp)
#             if p and p not in seen:
#                 seen.add(p)
#                 q.append(p)
#     return seen
#
# # ============================================================
# # Apply rename map to whole model (nodes, inits, value_info, io)
# # ============================================================
# def apply_rename_map_to_model(model, rename_map, verbose=False):
#     if not rename_map:
#         if verbose:
#             print("[apply_rename_map] empty map, nothing to do")
#         return model
#
#     if verbose:
#         print("[apply_rename] rename_map:", rename_map)
#
#     def rn(n):
#         return rename_map.get(n, n)
#
#     # rename graph inputs
#     for vi in list(model.graph.input):
#         if vi.name in rename_map:
#             if verbose:
#                 print(f"  rename graph.input {vi.name} -> {rename_map[vi.name]}")
#             vi.name = rn(vi.name)
#
#     # rename graph outputs
#     for vi in list(model.graph.output):
#         if vi.name in rename_map:
#             if verbose:
#                 print(f"  rename graph.output {vi.name} -> {rename_map[vi.name]}")
#             vi.name = rn(vi.name)
#
#     # rename value_info
#     for vi in list(model.graph.value_info):
#         if vi.name in rename_map:
#             if verbose:
#                 print(f"  rename value_info {vi.name} -> {rename_map[vi.name]}")
#             vi.name = rn(vi.name)
#
#     # rename initializers
#     for init in list(model.graph.initializer):
#         if init.name in rename_map:
#             if verbose:
#                 print(f"  rename initializer {init.name} -> {rename_map[init.name]}")
#             init.name = rn(init.name)
#
#     # rename in nodes inputs/outputs
#     for n in model.graph.node:
#         for i, inp in enumerate(list(n.input)):
#             if inp in rename_map:
#                 if verbose:
#                     print(f"  rename node {n.name} input {inp} -> {rename_map[inp]}")
#                 n.input[i] = rn(inp)
#         for j, out in enumerate(list(n.output)):
#             if out in rename_map:
#                 if verbose:
#                     print(f"  rename node {n.name} output {out} -> {rename_map[out]}")
#                 n.output[j] = rn(out)
#
#     return model
#
# # ============================================================
# # helpers to resolve provided names to node names (supports node.name or tensor(output) name)
# # ============================================================
# def resolve_to_node_name(graph, name):
#     # if directly a node name, return it
#     node_map = {n.name: n for n in graph.node}
#     if name in node_map:
#         return name
#     # else try to find node that has this name as one of its outputs
#     for n in graph.node:
#         if name in n.output:
#             return n.name
#     # not found
#     return None
#
# # ============================================================
# # Subgraph extraction (updated to support multiple starts/ends)
# # ============================================================
# def extract_subgraph(model, starts, ends, start_only=False, end_only=False, verbose=False):
#     """
#     starts, ends: lists of node-names (or None/empty)
#     start_only / end_only: booleans
#     Behavior:
#       - start+end: keep = union_{s in starts, e in ends} ( forward(s) & backward(e) )
#       - start_only: keep = union_{s in starts} forward(s)
#       - end_only: keep = union_{e in ends} backward(e)
#     """
#     graph = model.graph
#     node_map = {n.name: n for n in graph.node}
#     prod, _ = build_adjacency(graph)
#
#     if verbose:
#         print("[extract_subgraph] total nodes:", len(graph.node))
#         print("[extract_subgraph] total initializers:", len(graph.initializer))
#         print("[extract_subgraph] inputs:", [vi.name for vi in graph.input])
#         print("[extract_subgraph] outputs:", [vi.name for vi in graph.output])
#
#     # normalize starts/ends: resolve tensor names -> node names
#     starts_list = []
#     if starts:
#         for s in starts:
#             rn = resolve_to_node_name(graph, s)
#             if rn is None:
#                 if verbose:
#                     print(f"[warn] start identifier '{s}' not found as node or node-output; skipping")
#             else:
#                 starts_list.append(rn)
#     ends_list = []
#     if ends:
#         for e in ends:
#             rn = resolve_to_node_name(graph, e)
#             if rn is None:
#                 if verbose:
#                     print(f"[warn] end identifier '{e}' not found as node or node-output; skipping")
#             else:
#                 ends_list.append(rn)
#
#     if verbose:
#         print("[extract_subgraph] resolved starts:", starts_list, "resolved ends:", ends_list)
#
#     # -------- node selection --------
#     if starts_list and ends_list and not (start_only or end_only):
#         # start+end mode (at least one each)
#         keep = set()
#         for s in starts_list:
#             f = forward_reachable(graph, s)
#             for e in ends_list:
#                 b = backward_reachable(graph, e)
#                 keep.update(f & b)
#         if verbose:
#             print(f"[select] mode=multi start+end starts={starts_list} ends={ends_list} -> keep {len(keep)} nodes")
#     elif start_only and starts_list:
#         # union of forward reachable from each start
#         keep = set()
#         for s in starts_list:
#             keep.update(forward_reachable(graph, s))
#         if verbose:
#             print(f"[select] mode=start_only starts={starts_list} -> keep {len(keep)} nodes")
#     elif end_only and ends_list:
#         # union of backward reachable from each end
#         keep = set()
#         for e in ends_list:
#             keep.update(backward_reachable(graph, e))
#         if verbose:
#             print(f"[select] mode=end_only ends={ends_list} -> keep {len(keep)} nodes")
#     else:
#         raise ValueError("Invalid slicing mode or missing start/end identifiers")
#
#     nodes = [n for n in graph.node if n.name in keep]
#     node_set = set(n.name for n in nodes)
#
#     if verbose:
#         print("[select] selected node names:", [n.name for n in nodes])
#
#     # -------- tensor sets --------
#     internal = set()
#     for n in nodes:
#         internal.update(n.input)
#         internal.update(n.output)
#     if verbose:
#         print("[select] internal tensors count:", len(internal))
#
#     # -------- initializers --------
#     new_inits = [t for t in graph.initializer if t.name in internal]
#     if verbose:
#         print("[select] initializers kept:", [t.name for t in new_inits])
#
#     # -------- value_info map --------
#     vi_map = {}
#     for seq in (graph.input, graph.output, graph.value_info):
#         for vi in seq:
#             vi_map[vi.name] = vi
#
#     # ========================================================
#     # graph.input candidates (tensors whose producer is outside node_set)
#     # ========================================================
#     sub_inputs = []
#     for n in nodes:
#         for inp in n.input:
#             p = prod.get(inp)
#             if p is None or p not in node_set:
#                 if inp not in sub_inputs:
#                     sub_inputs.append(inp)
#
#     # If start_only: ensure inputs of specified start nodes are included
#     if start_only and starts_list:
#         for s in starts_list:
#             node = node_map.get(s)
#             if node:
#                 for inp in node.input:
#                     if inp not in sub_inputs:
#                         sub_inputs.append(inp)
#
#     # If end_only: ensure inputs of specified end nodes are included (so end nodes can be computed)
#     if end_only and ends_list:
#         for e in ends_list:
#             node = node_map.get(e)
#             if node:
#                 for inp in node.input:
#                     if inp not in sub_inputs:
#                         sub_inputs.append(inp)
#
#     if verbose:
#         print("[select] sub_inputs (original names):", sub_inputs)
#
#     # ========================================================
#     # graph.output candidates (tensors produced by nodes that are consumed outside node_set)
#     # ========================================================
#     sub_outputs = []
#     for n in nodes:
#         for out in n.output:
#             consumers = [c for c in graph.node if out in c.input]
#             if any(c.name not in node_set for c in consumers):
#                 if out not in sub_outputs:
#                     sub_outputs.append(out)
#
#     # If end_only with multiple ends: include outputs of each specified end node
#     if end_only and ends_list:
#         for e in ends_list:
#             node = node_map.get(e)
#             if node:
#                 for out in node.output:
#                     if out not in sub_outputs:
#                         sub_outputs.append(out)
#
#     # If start_only with multiple starts: include outputs of each specified start node as outputs
#     # (user requested feature: --start_only --multi_inputs input1,input2 -> make those node outputs also be outputs)
#     if start_only and starts_list:
#         for s in starts_list:
#             node = node_map.get(s)
#             if node:
#                 for out in node.output:
#                     if out not in sub_outputs:
#                         sub_outputs.append(out)
#
#     # Preserve original model outputs (if they are internal) — keep them in outputs as well
#     if start_only:
#         for go in graph.output:
#             name = go.name
#             if name in internal and name not in sub_outputs:
#                 sub_outputs.append(name)
#
#     if verbose:
#         print("[select] sub_outputs (original names):", sub_outputs)
#
#     # ========================================================
#     # Build initial new graph IO value_info objects (names are original for now)
#     # ========================================================
#     inputs_vi = [make_vi_from_map(n, vi_map) for n in sub_inputs]
#     outputs_vi = [make_vi_from_map(n, vi_map) for n in sub_outputs]
#     new_value_info = [vi for vi in graph.value_info if vi.name in internal]
#
#     new_graph = helper.make_graph(
#         nodes=nodes,
#         name=graph.name + "_slice",
#         inputs=inputs_vi,
#         outputs=outputs_vi,
#         initializer=new_inits,
#         value_info=new_value_info
#     )
#
#     new_model = helper.make_model(new_graph)
#
#     if verbose:
#         print("[new_model] graph inputs (before rename):", [vi.name for vi in new_model.graph.input])
#         print("[new_model] graph outputs (before rename):", [vi.name for vi in new_model.graph.output])
#         print("[new_model] value_info (before rename):", [vi.name for vi in new_model.graph.value_info])
#         print("[new_model] initializers (before rename):", [init.name for init in new_model.graph.initializer])
#
#     # ========================================================
#     # sanitize names -> underscores, then remove leading underscores carefully
#     # ========================================================
#     safe_model(new_model)
#
#     if verbose:
#         print("[after_safe_model] graph inputs:", [vi.name for vi in new_model.graph.input])
#         print("[after_safe_model] graph outputs:", [vi.name for vi in new_model.graph.output])
#         print("[after_safe_model] initializers:", [init.name for init in new_model.graph.initializer])
#         print("[after_safe_model] value_info:", [vi.name for vi in new_model.graph.value_info])
#
#     def strip_leading_underscores(s: str) -> str:
#         if s is None:
#             return s
#         ns = s.lstrip('_')
#         return ns if ns != '' else s
#
#     rename_map2 = {}
#     used = set()
#
#     # collect used names after sanitization to avoid collisions
#     for n in new_model.graph.node:
#         for o in n.output:
#             used.add(o)
#         for i in n.input:
#             used.add(i)
#     for init in new_model.graph.initializer:
#         used.add(init.name)
#     for vi in list(new_model.graph.input) + list(new_model.graph.output) + list(new_model.graph.value_info):
#         used.add(vi.name)
#
#     if verbose:
#         print("[post_safe] used names count:", len(used))
#
#     # inputs
#     for vi in list(new_model.graph.input):
#         orig = vi.name
#         if orig.startswith('_'):
#             candidate = strip_leading_underscores(orig)
#             base = candidate
#             idx = 1
#             while candidate in used:
#                 candidate = f"{base}_{idx}"
#                 idx += 1
#             rename_map2[orig] = candidate
#             used.add(candidate)
#             if verbose:
#                 print(f"[post_safe] schedule rename input {orig} -> {candidate}")
#
#     # outputs
#     for vi in list(new_model.graph.output):
#         orig = vi.name
#         if orig.startswith('_'):
#             candidate = strip_leading_underscores(orig)
#             base = candidate
#             idx = 1
#             while candidate in used:
#                 candidate = f"{base}_{idx}"
#                 idx += 1
#             rename_map2[orig] = candidate
#             used.add(candidate)
#             if verbose:
#                 print(f"[post_safe] schedule rename output {orig} -> {candidate}")
#
#     # value_info entries
#     for vi in list(new_model.graph.value_info):
#         orig = vi.name
#         if orig.startswith('_') and orig not in rename_map2:
#             candidate = strip_leading_underscores(orig)
#             base = candidate
#             idx = 1
#             while candidate in used:
#                 candidate = f"{base}_{idx}"
#                 idx += 1
#             rename_map2[orig] = candidate
#             used.add(candidate)
#             if verbose:
#                 print(f"[post_safe] schedule rename value_info {orig} -> {candidate}")
#
#     # initializers
#     for init in list(new_model.graph.initializer):
#         orig = init.name
#         if orig.startswith('_') and orig not in rename_map2:
#             candidate = strip_leading_underscores(orig)
#             base = candidate
#             idx = 1
#             while candidate in used:
#                 candidate = f"{base}_{idx}"
#                 idx += 1
#             rename_map2[orig] = candidate
#             used.add(candidate)
#             if verbose:
#                 print(f"[post_safe] schedule rename init {orig} -> {candidate}")
#
#     if verbose:
#         print("[post_safe] rename_map2:", rename_map2)
#
#     # apply rename_map2 across model
#     if rename_map2:
#         new_model = apply_rename_map_to_model(new_model, rename_map2, verbose=verbose)
#
#     # final safe normalization
#     safe_model(new_model)
#
#     if verbose:
#         print("[final] graph inputs (after final rename):", [vi.name for vi in new_model.graph.input])
#         print("[final] graph outputs (after final rename):", [vi.name for vi in new_model.graph.output])
#         print("[final] value_info (after final rename):", [vi.name for vi in new_model.graph.value_info])
#         print("[final] initializers (after final rename):", [init.name for init in new_model.graph.initializer])
#
#         unders_inputs = [vi.name for vi in new_model.graph.input if vi.name.startswith('_')]
#         unders_outputs = [vi.name for vi in new_model.graph.output if vi.name.startswith('_')]
#         print("[final] inputs still with leading underscore:", unders_inputs)
#         print("[final] outputs still with leading underscore:", unders_outputs)
#
#         nodes_using_underscore = []
#         for n in new_model.graph.node:
#             for name in list(n.input) + list(n.output):
#                 if name.startswith('_'):
#                     nodes_using_underscore.append((n.name, name))
#         print("[final] nodes referencing underscore-names (node, tensor):", nodes_using_underscore)
#
#     return new_model
#
# # ============================================================
# # CLI
# # ============================================================
# def main():
#     parser = argparse.ArgumentParser("ONNX multi IO slicer")
#     parser.add_argument("-i", "--input", required=True)
#     parser.add_argument("-o", "--output", required=True)
#
#     parser.add_argument("--start", help="single start node-name (or tensor name equal to a node's output)")
#     parser.add_argument("--end", help="single end node-name (or tensor name equal to a node's output)")
#     parser.add_argument("--multi_inputs", help="comma-separated start node-names (or tensor names)", default=None)
#     parser.add_argument("--multi_outputs", help="comma-separated end node-names (or tensor names)", default=None)
#
#     parser.add_argument("--start_only", action="store_true")
#     parser.add_argument("--end_only", action="store_true")
#     parser.add_argument("--verbose", action="store_true", help="print debug logs")
#
#     args = parser.parse_args()
#
#     # Build lists for starts/ends: combine single and multi if both provided
#     starts = []
#     ends = []
#     if args.start:
#         starts.append(args.start)
#     if args.end:
#         ends.append(args.end)
#     if args.multi_inputs:
#         starts += [s.strip() for s in args.multi_inputs.split(',') if s.strip()]
#     if args.multi_outputs:
#         ends += [s.strip() for s in args.multi_outputs.split(',') if s.strip()]
#
#     # Determine mode validity:
#     mode_cnt = sum([
#         bool(starts) and bool(ends) and not (args.start_only or args.end_only),
#         args.start_only and bool(starts),
#         args.end_only and bool(ends)
#     ])
#     if mode_cnt != 1:
#         raise ValueError(
#             "Specify exactly one mode with appropriate identifiers:\n"
#             "  --start & --end (or use --multi_inputs & --multi_outputs)\n"
#             "  --start_only (requires --start or --multi_inputs)\n"
#             "  --end_only (requires --end or --multi_outputs)"
#         )
#
#     model = onnx.load(args.input)
#     new_model = extract_subgraph(
#         model,
#         starts if starts else None,
#         ends if ends else None,
#         start_only=args.start_only,
#         end_only=args.end_only,
#         verbose=args.verbose
#     )
#     onnx.save(new_model, args.output)
#     print(f"[OK] Sliced ONNX saved to {args.output}")
#
# if __name__ == "__main__":
#     main()


#!/usr/bin/env python3
# slicer_multi_io.py  (patched)
import argparse
import onnx
from onnx import helper, TensorProto
from collections import deque, defaultdict
import re
import sys

# ============================================================
# Utils (kept from original)
# ============================================================
def safe(name: str) -> str:
    return re.sub(r'[^0-9A-Za-z_]', '_', name)

def safe_model(model):
    for n in model.graph.node:
        n.name = safe(n.name)
        n.input[:] = [safe(i) for i in n.input]
        n.output[:] = [safe(o) for o in n.output]
    for t in model.graph.initializer:
        t.name = safe(t.name)
    for seq in (model.graph.input, model.graph.output, model.graph.value_info):
        for vi in seq:
            vi.name = safe(vi.name)

def build_adjacency(graph):
    prod = {}
    cons = defaultdict(list)
    for n in graph.node:
        for o in n.output:
            prod[o] = n.name
        for i in n.input:
            cons[i].append(n.name)
    return prod, cons

# ============================================================
# Helpers for ValueInfo creation
# ============================================================
def _dim_to_int_or_none(d):
    try:
        if d.HasField('dim_value') and d.dim_value > 0:
            return int(d.dim_value)
    except Exception:
        pass
    try:
        if d.dim_param:
            s = str(d.dim_param)
            if s.isdigit():
                return int(s)
    except Exception:
        pass
    return None

def make_vi_from_map(name, vi_map):
    """
    vi_map should contain entries for:
      - graph.input / graph.output / graph.value_info (ValueInfoProto)
      - AND we now add graph.initializer entries as ValueInfo-like entries (so initializers get correct dtype/shape)
    If name not found -> return a value_info with unknown shape but do NOT silently assume float if we can avoid it.
    """
    if not name:
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)
    if name in vi_map:
        vi = vi_map[name]
        # if it's a real ValueInfoProto, reuse its type/shape
        try:
            if vi.type and vi.type.HasField("tensor_type"):
                t = vi.type.tensor_type
                elem_type = t.elem_type if t.elem_type else TensorProto.FLOAT
                shape = None
                if t.HasField("shape"):
                    dims = []
                    for d in t.shape.dim:
                        dims.append(_dim_to_int_or_none(d))
                    shape = dims
                return helper.make_tensor_value_info(name, elem_type, shape)
        except Exception:
            pass
    # fallback: unknown -> preserve as unknown-shape but do not assume wrong dtype; use FLOAT as best-effort
    return helper.make_tensor_value_info(name, TensorProto.FLOAT, None)

# ============================================================
# Graph traversal (node-name based)
# ============================================================
def forward_reachable(graph, start_node_name):
    node_map = {n.name: n for n in graph.node}
    _, cons = build_adjacency(graph)
    if start_node_name not in node_map:
        return set()
    seen = set([start_node_name])
    q = deque([start_node_name])
    while q:
        cur = q.popleft()
        for out in node_map[cur].output:
            for nxt in cons.get(out, []):
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
    return seen

def backward_reachable(graph, end_node_name):
    node_map = {n.name: n for n in graph.node}
    prod, _ = build_adjacency(graph)
    if end_node_name not in node_map:
        return set()
    seen = set([end_node_name])
    q = deque([end_node_name])
    while q:
        cur = q.popleft()
        for inp in node_map[cur].input:
            p = prod.get(inp)
            if p and p not in seen:
                seen.add(p)
                q.append(p)
    return seen

# ============================================================
# Apply rename map to whole model (nodes, inits, value_info, io)
# ============================================================
def apply_rename_map_to_model(model, rename_map, verbose=False):
    if not rename_map:
        if verbose:
            print("[apply_rename_map] empty map, nothing to do")
        return model

    if verbose:
        print("[apply_rename] rename_map:", rename_map)

    def rn(n):
        return rename_map.get(n, n)

    # rename graph inputs
    for vi in list(model.graph.input):
        if vi.name in rename_map:
            if verbose:
                print(f"  rename graph.input {vi.name} -> {rename_map[vi.name]}")
            vi.name = rn(vi.name)

    # rename graph outputs
    for vi in list(model.graph.output):
        if vi.name in rename_map:
            if verbose:
                print(f"  rename graph.output {vi.name} -> {rename_map[vi.name]}")
            vi.name = rn(vi.name)

    # rename value_info
    for vi in list(model.graph.value_info):
        if vi.name in rename_map:
            if verbose:
                print(f"  rename value_info {vi.name} -> {rename_map[vi.name]}")
            vi.name = rn(vi.name)

    # rename initializers
    for init in list(model.graph.initializer):
        if init.name in rename_map:
            if verbose:
                print(f"  rename initializer {init.name} -> {rename_map[init.name]}")
            init.name = rn(init.name)

    # rename in nodes inputs/outputs
    for n in model.graph.node:
        for i, inp in enumerate(list(n.input)):
            if inp in rename_map:
                if verbose:
                    print(f"  rename node {n.name} input {inp} -> {rename_map[inp]}")
                n.input[i] = rn(inp)
        for j, out in enumerate(list(n.output)):
            if out in rename_map:
                if verbose:
                    print(f"  rename node {n.name} output {out} -> {rename_map[out]}")
                n.output[j] = rn(out)

    return model

# ============================================================
# helpers to resolve provided names to node names (supports node.name or tensor(output) name)
# ============================================================
def resolve_to_node_name(graph, name):
    # if directly a node name, return it
    node_map = {n.name: n for n in graph.node}
    if name in node_map:
        return name
    # else try to find node that has this name as one of its outputs
    for n in graph.node:
        if name in n.output:
            return n.name
    # not found
    return None

# ============================================================
# Subgraph extraction (updated to support multiple starts/ends)
# ============================================================
def extract_subgraph(model, starts, ends, start_only=False, end_only=False, verbose=False):
    """
    starts, ends: lists of node-names (or None/empty)
    start_only / end_only: booleans
    Behavior:
      - start+end: keep = union_{s in starts, e in ends} ( forward(s) & backward(e) )
      - start_only: keep = union_{s in starts} forward(s)
      - end_only: keep = union_{e in ends} backward(e)
    """
    graph = model.graph
    node_map = {n.name: n for n in graph.node}
    prod, _ = build_adjacency(graph)

    if verbose:
        print("[extract_subgraph] total nodes:", len(graph.node))
        print("[extract_subgraph] total initializers:", len(graph.initializer))
        print("[extract_subgraph] inputs:", [vi.name for vi in graph.input])
        print("[extract_subgraph] outputs:", [vi.name for vi in graph.output])

    # normalize starts/ends: resolve tensor names -> node names
    starts_list = []
    if starts:
        for s in starts:
            rn = resolve_to_node_name(graph, s)
            if rn is None:
                if verbose:
                    print(f"[warn] start identifier '{s}' not found as node or node-output; skipping")
            else:
                starts_list.append(rn)
    ends_list = []
    if ends:
        for e in ends:
            rn = resolve_to_node_name(graph, e)
            if rn is None:
                if verbose:
                    print(f"[warn] end identifier '{e}' not found as node or node-output; skipping")
            else:
                ends_list.append(rn)

    if verbose:
        print("[extract_subgraph] resolved starts:", starts_list, "resolved ends:", ends_list)

    # -------- node selection (same logic as original) --------
    if starts_list and ends_list and not (start_only or end_only):
        # start+end mode (at least one each)
        keep = set()
        for s in starts_list:
            f = forward_reachable(graph, s)
            for e in ends_list:
                b = backward_reachable(graph, e)
                keep.update(f & b)
        if verbose:
            print(f"[select] mode=multi start+end starts={starts_list} ends={ends_list} -> keep {len(keep)} nodes")
    elif start_only and starts_list:
        # union of forward reachable from each start
        keep = set()
        for s in starts_list:
            keep.update(forward_reachable(graph, s))
        if verbose:
            print(f"[select] mode=start_only starts={starts_list} -> keep {len(keep)} nodes")
    elif end_only and ends_list:
        # union of backward reachable from each end
        keep = set()
        for e in ends_list:
            keep.update(backward_reachable(graph, e))
        if verbose:
            print(f"[select] mode=end_only ends={ends_list} -> keep {len(keep)} nodes")
    else:
        raise ValueError("Invalid slicing mode or missing start/end identifiers")

    nodes = [n for n in graph.node if n.name in keep]
    node_set = set(n.name for n in nodes)

    if verbose:
        print("[select] selected node names:", [n.name for n in nodes])

    # -------- tensor sets --------
    internal = set()
    for n in nodes:
        internal.update(n.input)
        internal.update(n.output)
    if verbose:
        print("[select] internal tensors count:", len(internal))

    # -------- initializers (keep only those referenced by internal tensors) --------
    new_inits = [t for t in graph.initializer if t.name in internal]
    if verbose:
        print("[select] initializers kept:", [t.name for t in new_inits])

    # -------- value_info map (INPUT/OUTPUT/VALUE_INFO) --------
    vi_map = {}
    for seq in (graph.input, graph.output, graph.value_info):
        for vi in seq:
            vi_map[vi.name] = vi

    # --- IMPORTANT FIX: include initializers in vi_map with correct dtype/shape so we don't fallback to FLOAT ---
    # This prevents "mysterious float32 inputs" when an initializer name appears in sub_inputs.
    init_map = {ini.name: ini for ini in graph.initializer}
    for iname, ini in init_map.items():
        try:
            # construct a ValueInfo-like entry for the initializer (so make_vi_from_map can reuse dtype/shape)
            shape = list(ini.dims) if hasattr(ini, "dims") and ini.dims else None
            vi_map.setdefault(iname, helper.make_tensor_value_info(iname, ini.data_type if hasattr(ini, "data_type") else TensorProto.FLOAT, shape))
        except Exception:
            # ignore errors here, fallback will still exist
            pass

    # ========================================================
    # graph.input candidates (tensors whose producer is outside node_set)
    # ========================================================
    sub_inputs = []
    for n in nodes:
        for inp in n.input:
            # filter out empty names
            if not inp:
                continue
            p = prod.get(inp)
            if p is None or p not in node_set:
                if inp not in sub_inputs:
                    sub_inputs.append(inp)

    # If start_only: ensure inputs of specified start nodes are included
    if start_only and starts_list:
        for s in starts_list:
            node = node_map.get(s)
            if node:
                for inp in node.input:
                    if inp and inp not in sub_inputs:
                        sub_inputs.append(inp)

    # If end_only: ensure inputs of specified end nodes are included (so end nodes can be computed)
    if end_only and ends_list:
        for e in ends_list:
            node = node_map.get(e)
            if node:
                for inp in node.input:
                    if inp and inp not in sub_inputs:
                        sub_inputs.append(inp)

    if verbose:
        print("[select] sub_inputs (original names):", sub_inputs)

    # ========================================================
    # graph.output candidates (tensors produced by nodes that are consumed outside node_set)
    # ========================================================
    sub_outputs = []
    for n in nodes:
        for out in n.output:
            consumers = [c for c in graph.node if out in c.input]
            if any(c.name not in node_set for c in consumers):
                if out not in sub_outputs:
                    sub_outputs.append(out)

    # If end_only with multiple ends: include outputs of each specified end node
    if end_only and ends_list:
        for e in ends_list:
            node = node_map.get(e)
            if node:
                for out in node.output:
                    if out not in sub_outputs:
                        sub_outputs.append(out)

    # If start_only with multiple starts: include outputs of each specified start node as outputs
    if start_only and starts_list:
        for s in starts_list:
            node = node_map.get(s)
            if node:
                for out in node.output:
                    if out not in sub_outputs:
                        sub_outputs.append(out)

    # Preserve original model outputs (if they are internal) — keep them in outputs as well
    if start_only:
        for go in graph.output:
            name = go.name
            if name in internal and name not in sub_outputs:
                sub_outputs.append(name)

    if verbose:
        print("[select] sub_outputs (original names):", sub_outputs)

    # ========================================================
    # Build initial new graph IO value_info objects (names are original for now)
    # IMPORTANT: do NOT add initializers to inputs_vi (they will be in initializer list).
    # ========================================================
    # Build a set of initializer names to avoid adding them as graph inputs
    new_init_names = {t.name for t in new_inits}

    inputs_vi = []
    for n in sub_inputs:
        if n in new_init_names:
            # it's an initializer: do NOT make it a graph input
            continue
        inputs_vi.append(make_vi_from_map(n, vi_map))

    outputs_vi = [make_vi_from_map(n, vi_map) for n in sub_outputs]

    new_value_info = [vi for vi in graph.value_info if vi.name in internal]

    new_graph = helper.make_graph(
        nodes=nodes,
        name=(graph.name or "slice") + "_slice",
        inputs=inputs_vi,
        outputs=outputs_vi,
        initializer=new_inits,
        value_info=new_value_info
    )

    new_model = helper.make_model(new_graph)

    if verbose:
        print("[new_model] graph inputs (before rename):", [vi.name for vi in new_model.graph.input])
        print("[new_model] graph outputs (before rename):", [vi.name for vi in new_model.graph.output])
        print("[new_model] value_info (before rename):", [vi.name for vi in new_model.graph.value_info])
        print("[new_model] initializers (before rename):", [init.name for init in new_model.graph.initializer])

    # ========================================================
    # sanitize names -> underscores, then remove leading underscores carefully
    # ========================================================
    safe_model(new_model)

    if verbose:
        print("[after_safe_model] graph inputs:", [vi.name for vi in new_model.graph.input])
        print("[after_safe_model] graph outputs:", [vi.name for vi in new_model.graph.output])
        print("[after_safe_model] initializers:", [init.name for init in new_model.graph.initializer])
        print("[after_safe_model] value_info:", [vi.name for vi in new_model.graph.value_info])

    def strip_leading_underscores(s: str) -> str:
        if s is None:
            return s
        ns = s.lstrip('_')
        return ns if ns != '' else s

    rename_map2 = {}
    used = set()

    # collect used names after sanitization to avoid collisions
    for n in new_model.graph.node:
        for o in n.output:
            used.add(o)
        for i in n.input:
            used.add(i)
    for init in new_model.graph.initializer:
        used.add(init.name)
    for vi in list(new_model.graph.input) + list(new_model.graph.output) + list(new_model.graph.value_info):
        used.add(vi.name)

    if verbose:
        print("[post_safe] used names count:", len(used))

    # inputs
    for vi in list(new_model.graph.input):
        orig = vi.name
        if orig.startswith('_'):
            candidate = strip_leading_underscores(orig)
            base = candidate
            idx = 1
            while candidate in used:
                candidate = f"{base}_{idx}"
                idx += 1
            rename_map2[orig] = candidate
            used.add(candidate)
            if verbose:
                print(f"[post_safe] schedule rename input {orig} -> {candidate}")

    # outputs
    for vi in list(new_model.graph.output):
        orig = vi.name
        if orig.startswith('_'):
            candidate = strip_leading_underscores(orig)
            base = candidate
            idx = 1
            while candidate in used:
                candidate = f"{base}_{idx}"
                idx += 1
            rename_map2[orig] = candidate
            used.add(candidate)
            if verbose:
                print(f"[post_safe] schedule rename output {orig} -> {candidate}")

    # value_info entries
    for vi in list(new_model.graph.value_info):
        orig = vi.name
        if orig.startswith('_') and orig not in rename_map2:
            candidate = strip_leading_underscores(orig)
            base = candidate
            idx = 1
            while candidate in used:
                candidate = f"{base}_{idx}"
                idx += 1
            rename_map2[orig] = candidate
            used.add(candidate)
            if verbose:
                print(f"[post_safe] schedule rename value_info {orig} -> {candidate}")

    # initializers
    for init in list(new_model.graph.initializer):
        orig = init.name
        if orig.startswith('_') and orig not in rename_map2:
            candidate = strip_leading_underscores(orig)
            base = candidate
            idx = 1
            while candidate in used:
                candidate = f"{base}_{idx}"
                idx += 1
            rename_map2[orig] = candidate
            used.add(candidate)
            if verbose:
                print(f"[post_safe] schedule rename init {orig} -> {candidate}")

    if verbose:
        print("[post_safe] rename_map2:", rename_map2)

    # apply rename_map2 across model
    if rename_map2:
        new_model = apply_rename_map_to_model(new_model, rename_map2, verbose=verbose)

    # final safe normalization
    safe_model(new_model)

    if verbose:
        print("[final] graph inputs (after final rename):", [vi.name for vi in new_model.graph.input])
        print("[final] graph outputs (after final rename):", [vi.name for vi in new_model.graph.output])
        print("[final] value_info (after final rename):", [vi.name for vi in new_model.graph.value_info])
        print("[final] initializers (after final rename):", [init.name for init in new_model.graph.initializer])

        unders_inputs = [vi.name for vi in new_model.graph.input if vi.name.startswith('_')]
        unders_outputs = [vi.name for vi in new_model.graph.output if vi.name.startswith('_')]
        print("[final] inputs still with leading underscore:", unders_inputs)
        print("[final] outputs still with leading underscore:", unders_outputs)

        nodes_using_underscore = []
        for n in new_model.graph.node:
            for name in list(n.input) + list(n.output):
                if name.startswith('_'):
                    nodes_using_underscore.append((n.name, name))
        print("[final] nodes referencing underscore-names (node, tensor):", nodes_using_underscore)

    return new_model

# ============================================================
# CLI
# ============================================================
def main():
    parser = argparse.ArgumentParser("ONNX multi IO slicer")
    parser.add_argument("-i", "--input", required=True)
    parser.add_argument("-o", "--output", required=True)

    parser.add_argument("--start", help="single start node-name (or tensor name equal to a node's output)")
    parser.add_argument("--end", help="single end node-name (or tensor name equal to a node's output)")
    parser.add_argument("--multi_inputs", help="comma-separated start node-names (or tensor names)", default=None)
    parser.add_argument("--multi_outputs", help="comma-separated end node-names (or tensor names)", default=None)

    parser.add_argument("--start_only", action="store_true")
    parser.add_argument("--end_only", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="print debug logs")

    args = parser.parse_args()

    # Build lists for starts/ends: combine single and multi if both provided
    starts = []
    ends = []
    if args.start:
        starts.append(args.start)
    if args.end:
        ends.append(args.end)
    if args.multi_inputs:
        starts += [s.strip() for s in args.multi_inputs.split(',') if s.strip()]
    if args.multi_outputs:
        ends += [s.strip() for s in args.multi_outputs.split(',') if s.strip()]

    # Determine mode validity:
    mode_cnt = sum([
        bool(starts) and bool(ends) and not (args.start_only or args.end_only),
        args.start_only and bool(starts),
        args.end_only and bool(ends)
    ])
    if mode_cnt != 1:
        raise ValueError(
            "Specify exactly one mode with appropriate identifiers:\n"
            "  --start & --end (or use --multi_inputs & --multi_outputs)\n"
            "  --start_only (requires --start or --multi_inputs)\n"
            "  --end_only (requires --end or --multi_outputs)"
        )

    model = onnx.load(args.input)
    new_model = extract_subgraph(
        model,
        starts if starts else None,
        ends if ends else None,
        start_only=args.start_only,
        end_only=args.end_only,
        verbose=args.verbose
    )
    onnx.save(new_model, args.output)
    print(f"[OK] Sliced ONNX saved to {args.output}")

if __name__ == "__main__":
    main()