
#!/usr/bin/env python3
"""
Minimal ONNX slice exporter + TOML with parallel_groups detection
and optional post-processing peak-memory-aware splitting of linear slices.

- Outputs slice files named slice1.onnx, slice2.onnx, ...
- Writes slice_order.toml with fields:
    slice_order, slice_inputs, slice_outputs, parallel_groups (optional),
    [slice_dependency] mapping (inputs mapped to input_tensorN labels)
- If --peak_mem_elf and --peak_mem_heap are provided (>0), it will attempt peak-mem-aware
  splitting of linear slices by exporting candidate chunk ONNX files into
  out_dir/temp_onnx and measuring them with onnx_peak_mem_cal.peak_total_from_onnx.

New: add --export_temp to control whether the temp folder is persisted (default: False).
"""
import os
import argparse
from collections import defaultdict, deque
import re
import onnx
import toml
from onnx import helper, TensorProto
import shutil
import tempfile

# import peak measure helper (used only if splitting enabled)
try:
    from onnx_peak_mem_cal import peak_total_from_onnx
except Exception:
    peak_total_from_onnx = None

SIMPLE_CONTINUATION = {"Unsqueeze", "Reshape", "Identity", "Cast", "Expand"}

# ---------------------------
# measure wrapper (returns tuple: elf_bytes, heap_bytes)
# ---------------------------
def _measure_peak_bytes(candidate_path, **kwargs):
    if peak_total_from_onnx is None:
        raise RuntimeError("peak_total_from_onnx not available (onnx_peak_mem_cal import failed).")
    res = peak_total_from_onnx(candidate_path, **kwargs)
    if isinstance(res, dict):
        # weight_bytes = int(res.get('weight', {}).get('weight_bytes', 0))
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

        raise ValueError("peak_total_from_onnx returned dict without usable fields")
    raise TypeError(f"unexpected return type from peak_total_from_onnx: {type(res)}")

# ---------------------------
def safe(name: str) -> str:
    return re.sub(r'[^0-9A-Za-z_./-]', '_', name)

def load_model(path):
    return onnx.load(path)

def build_indexes(model):
    graph = model.graph
    nodes = list(graph.node)
    node_display = {}
    for i, n in enumerate(nodes):
        display = n.name if n.name else f"{n.op_type}__{i}"
        node_display[i] = display

    graph_inputs = [i.name for i in graph.input]  # keep order
    graph_inputs_set = set(graph_inputs)
    initializers = {i.name for i in graph.initializer}
    tensor_producer = {}
    for inp in graph_inputs_set:
        tensor_producer[inp] = f"INPUT:{inp}"
    for init in initializers:
        tensor_producer[init] = f"INIT:{init}"

    for i, n in enumerate(nodes):
        disp = node_display[i]
        if n.op_type == "Constant":
            for out in n.output:
                if out:
                    tensor_producer[out] = f"INIT:{out}"
            continue
        for out in n.output:
            if out:
                tensor_producer[out] = disp

    consumers_of = defaultdict(list)
    for i, n in enumerate(nodes):
        for inp in n.input:
            if inp:
                consumers_of[inp].append(i)

    node_all_producers = {}
    node_noninit_producers = {}
    for i, n in enumerate(nodes):
        prods = []
        seen = set()
        for inp in n.input:
            pl = tensor_producer.get(inp, f"UNKNOWN:{inp}")
            if pl not in seen:
                seen.add(pl)
                prods.append(pl)
        node_all_producers[i] = tuple(prods)
        noninit = [p for p in prods if not (isinstance(p, str) and p.startswith("INIT:"))]
        node_noninit_producers[i] = tuple(noninit)

    node_outputs = {i: [o for o in nodes[i].output if o] for i in range(len(nodes))}
    node_noninit_consumers = defaultdict(list)
    for i in range(len(nodes)):
        for out in node_outputs[i]:
            for c in consumers_of.get(out, []):
                node_noninit_consumers[i].append(c)

    return {
        "graph": graph,
        "nodes": nodes,
        "node_display": node_display,
        "display_to_idx": {v:k for k,v in node_display.items()},
        "tensor_producer": tensor_producer,
        "consumers_of": consumers_of,
        "node_all_producers": node_all_producers,
        "node_noninit_producers": node_noninit_producers,
        "node_outputs": node_outputs,
        "node_noninit_consumers": node_noninit_consumers,
        "graph_inputs": graph_inputs,      # ordered list
        "graph_inputs_set": graph_inputs_set,
        "initializers": initializers,
    }

def topo_nodes(indexes):
    nodes = indexes["nodes"]
    node_noninit_producers = indexes["node_noninit_producers"]
    node_noninit_consumers = indexes["node_noninit_consumers"]
    indeg = [len(node_noninit_producers[i]) for i in range(len(nodes))]
    q = deque([i for i in range(len(nodes)) if indeg[i] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in node_noninit_consumers.get(u, []):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        seen = set(order)
        for i in range(len(nodes)):
            if i not in seen:
                order.append(i)
    return order

def build_initial_acts(indexes):
    nodes = indexes["nodes"]
    node_display = indexes["node_display"]
    node_noninit_producers = indexes["node_noninit_producers"]
    node_outputs = indexes["node_outputs"]
    node_noninit_consumers = indexes["node_noninit_consumers"]

    topo = topo_nodes(indexes)
    assigned = set()
    linear_acts = []
    merge_acts = []

    merge_nodes = {i for i in range(len(nodes)) if len(node_noninit_producers[i]) >= 2}

    for u in topo:
        if u in assigned:
            continue
        if u in merge_nodes:
            merge_acts.append({
                "type": "merge",
                "node_display": node_display[u],
                "orig_idx": u,
                "producers": [p for p in indexes["node_all_producers"][u] if not (isinstance(p, str) and p.startswith("INIT:"))]
            })
            assigned.add(u)
            continue

        cur = u
        seq = []
        while True:
            if cur in assigned:
                break
            seq.append(node_display[cur])
            assigned.add(cur)

            outs = node_outputs.get(cur, [])
            if len(outs) > 1:
                break
            consumers = indexes["node_noninit_consumers"].get(cur, [])
            if len(consumers) != 1:
                break
            nxt = consumers[0]
            if nxt in merge_nodes:
                break
            if len(indexes["node_noninit_producers"].get(nxt, ())) >= 2:
                break
            cur = nxt

        linear_acts.append({
            "type": "linear",
            "nodes": seq
        })

    initial_acts = linear_acts + merge_acts
    for i, a in enumerate(initial_acts):
        a['orig_idx'] = i
    return initial_acts

def build_act_dependencies(initial_acts, indexes):
    display_to_act = {}
    for ai, act in enumerate(initial_acts):
        produced = set()
        if act['type'] == 'linear':
            produced.update([d for d in act['nodes']])
        else:
            produced.add(act['node_display'])
        for d in produced:
            display_to_act[d] = ai

    n = len(initial_acts)
    deps = [[] for _ in range(n)]
    indeg = [0]*n

    for j, act in enumerate(initial_acts):
        required = set()
        if act['type'] == 'linear':
            for lab in act['nodes']:
                di = indexes['display_to_idx'].get(lab)
                if di is None:
                    continue
                prods = indexes['node_all_producers'].get(di, ())
                for p in prods:
                    if isinstance(p, str) and (p.startswith("INPUT:") or p.startswith("INIT:")):
                        continue
                    if p not in act.get('nodes', []) and p != lab:
                        required.add(p)
        else:
            for p in act.get('producers', ()):
                if isinstance(p, str) and (p.startswith("INPUT:") or p.startswith("INIT:")):
                    continue
                required.add(p)

        for p in required:
            src_act = display_to_act.get(p)
            if src_act is None:
                continue
            if src_act != j:
                deps[src_act].append(j)
                indeg[j] += 1

    for i in range(len(deps)):
        deps[i] = sorted(set(deps[i]))
    return deps, indeg

def topo_sort_acts(deps, indeg):
    n = len(deps)
    q = deque([i for i in range(n) if indeg[i] == 0])
    order = []
    indeg = indeg[:]
    while q:
        u = q.popleft()
        order.append(u)
        for v in deps[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != n:
        return list(range(n)), False
    return order, True

# resolve continuation nodes
def resolve_producer_display(prod_label, display_to_idx, nodes, node_all_producers):
    visited = set()
    cur = prod_label
    while True:
        if not isinstance(cur, str):
            return prod_label
        if cur.startswith("INPUT:") or cur.startswith("INIT:") or cur.startswith("UNKNOWN:"):
            return cur
        if cur in visited:
            return cur
        visited.add(cur)
        idx = display_to_idx.get(cur)
        if idx is None:
            return cur
        nd = nodes[idx]
        if nd.op_type not in SIMPLE_CONTINUATION:
            return cur
        upstreams = [p for p in node_all_producers.get(idx, []) if not str(p).startswith("INIT:")]
        if not upstreams:
            upstreams = [p for p in node_all_producers.get(idx, [])]
        if len(upstreams) != 1:
            return cur
        cur = upstreams[0]

def find_nodes_between_by_display(indexes, start_display, end_display):
    disp_to_idx = indexes['display_to_idx']
    if start_display not in disp_to_idx or end_display not in disp_to_idx:
        raise ValueError("start or end display not found")
    sidx = disp_to_idx[start_display]
    eidx = disp_to_idx[end_display]

    prod = {}
    cons = defaultdict(list)
    for i, n in enumerate(indexes['nodes']):
        for out in n.output:
            prod[out] = i
        for inp in n.input:
            cons[inp].append(i)

    reachable_from_start = set([sidx])
    q = deque([sidx])
    while q:
        cur = q.popleft()
        for out in indexes['nodes'][cur].output:
            for succ in cons.get(out, []):
                if succ not in reachable_from_start:
                    reachable_from_start.add(succ)
                    q.append(succ)

    reachable_to_end = set([eidx])
    q = deque([eidx])
    while q:
        cur = q.popleft()
        for inp in indexes['nodes'][cur].input:
            p = prod.get(inp)
            if p is not None and p not in reachable_to_end:
                reachable_to_end.add(p)
                q.append(p)

    keep = reachable_from_start & reachable_to_end
    ordered = [n for i,n in enumerate(indexes['nodes']) if i in keep]
    return ordered

# shape/value_info helpers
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

# export kept nodes into an ONNX model, preserving shapes where possible
def export_act_model(kept_nodes, original_graph, outpath):
    internal = set()
    for n in kept_nodes:
        internal.update(n.input)
        internal.update(n.output)
    initializers = [t for t in original_graph.initializer if t.name in internal]

    prod = {}
    for n in original_graph.node:
        for out in n.output:
            prod[out] = n

    inputs = []
    outputs = []
    value_infos = []

    init_names = {t.name for t in original_graph.initializer}

    if kept_nodes:
        for inp in kept_nodes[0].input:
            pnode = prod.get(inp)
            if (pnode is None) or (pnode not in kept_nodes):
                if inp in init_names:
                    pass
                else:
                    inputs.append(make_vi_from_graph(inp, original_graph))
        for out in kept_nodes[-1].output:
            outputs.append(make_vi_from_graph(out, original_graph))

    for vi in original_graph.value_info:
        if vi.name in internal:
            value_infos.append(make_vi_from_graph(vi.name, original_graph))

    for vi in list(original_graph.input) + list(original_graph.output):
        if vi.name in internal and vi.name not in [v.name for v in value_infos]:
            value_infos.append(make_vi_from_graph(vi.name, original_graph))

    import re
    from collections import defaultdict
    rename_map = {}
    used = set(list(internal))
    counter_dup = defaultdict(int)
    for name in list(internal):
        if name and name.startswith('_'):
            cleaned = re.sub(r'^_+', '', name)
            if cleaned == '':
                cleaned = 'tensor'
            base = cleaned
            while cleaned in used:
                counter_dup[base] += 1
                cleaned = f"{base}_dup{counter_dup[base]}"
            rename_map[name] = cleaned
            used.add(cleaned)

    new_graph = helper.make_graph(
        nodes=[n for n in kept_nodes],
        name=(original_graph.name or "act") + "_act",
        inputs=inputs,
        outputs=outputs,
        initializer=initializers,
        value_info=value_infos
    )
    new_model = helper.make_model(new_graph, producer_name="act_subgraph")

    if rename_map:
        def _rename_str(s):
            return rename_map.get(s, s)
        for n in new_model.graph.node:
            n.input[:] = [_rename_str(x) for x in n.input]
            n.output[:] = [_rename_str(x) for x in n.output]
        for init in new_model.graph.initializer:
            init.name = _rename_str(init.name)
        for seq in (new_model.graph.input, new_model.graph.output, new_model.graph.value_info):
            for vi in seq:
                vi.name = _rename_str(vi.name)

    for n in new_model.graph.node:
        if not n.name:
            n.name = safe(n.op_type)
        n.input[:] = [safe(x) for x in n.input]
        n.output[:] = [safe(x) for x in n.output]
    for t in new_model.graph.initializer:
        t.name = safe(t.name)
    for seq in (new_model.graph.input, new_model.graph.output, new_model.graph.value_info):
        for vi in seq:
            vi.name = safe(vi.name)

    onnx.save(new_model, outpath)

# helper: initializer bytes fallback
def _elem_size_bytes(data_type):
    mapping = {
        TensorProto.FLOAT: 4,
        TensorProto.UINT8: 1,
        TensorProto.INT8: 1,
        TensorProto.UINT16: 2,
        TensorProto.INT16: 2,
        TensorProto.INT32: 4,
        TensorProto.INT64: 8,
        TensorProto.BOOL: 1,
        TensorProto.FLOAT16: 2,
        TensorProto.DOUBLE: 8,
        TensorProto.BFLOAT16: 2,
    }
    return mapping.get(data_type, 4)

def initializer_bytes(init):
    if init.raw_data:
        return len(init.raw_data)
    dims = list(init.dims) if init.dims else []
    if len(dims) == 0:
        numel = 1
    else:
        numel = 1
        for d in dims:
            numel *= d
    return numel * _elem_size_bytes(init.data_type)


def reorder_nonprimary_input_components(order, slice_inputs_map, graph_input_names, verbose=False):
    """
    将只依赖“非第一个 graph input”的 slice 连通块，整体往后挪，
    直到它第一次被外部 slice 直接消费的位置之前。

    说明：
    - 第一个 graph input 视为主输入；
    - 其余 graph input 视为额外输入；
    - 只把“输入依赖里包含额外输入、且不包含主输入”的 slice 作为候选；
    - 候选之间如果通过 slice 依赖连成块，就按块移动；
    - 采用稳定迭代方式，直到不再发生变化。
    """
    order = list(order)
    if len(graph_input_names) <= 1:
        return order

    primary_input = graph_input_names[0]
    extra_inputs = set(graph_input_names[1:])

    def parse_deps(key):
        ups = slice_inputs_map.get(key, [])
        slice_deps = {u for typ, u in ups if typ == "SLICE"}
        input_deps = {u for typ, u in ups if typ == "INPUT"}
        return slice_deps, input_deps

    def is_eligible(key):
        slice_deps, input_deps = parse_deps(key)
        return (primary_input not in input_deps) and bool(input_deps & extra_inputs)

    current = order[:]
    changed = True

    while changed:
        changed = False
        eligible_set = {k for k in current if is_eligible(k)}
        if not eligible_set:
            break

        # 仅在 eligible_set 内，按 slice 依赖建立无向连通块
        adj = defaultdict(set)
        for k in eligible_set:
            sdeps, _ = parse_deps(k)
            for u in sdeps:
                if u in eligible_set:
                    adj[k].add(u)
                    adj[u].add(k)

        # 连通块
        components = []
        seen = set()
        for k in current:
            if k not in eligible_set or k in seen:
                continue
            stack = [k]
            comp = []
            seen.add(k)
            while stack:
                u = stack.pop()
                comp.append(u)
                for v in adj.get(u, ()):
                    if v not in seen:
                        seen.add(v)
                        stack.append(v)
            components.append(comp)

        # 计算每个块的最早外部 consumer 位置
        comp_infos = []
        for comp in components:
            comp_set = set(comp)
            consumer_positions = []
            for idx, k in enumerate(current):
                if k in comp_set:
                    continue
                sdeps, _ = parse_deps(k)
                if sdeps & comp_set:
                    consumer_positions.append(idx)
            if consumer_positions:
                comp_infos.append((min(consumer_positions), comp))

        # 从右往左处理，减少位置扰动
        comp_infos.sort(key=lambda x: x[0], reverse=True)

        for target_pos, comp in comp_infos:
            comp_set = set(comp)
            comp_order = [k for k in current if k in comp_set]
            if not comp_order:
                continue

            last_pos = max(i for i, k in enumerate(current) if k in comp_set)
            if target_pos <= last_pos:
                continue

            remaining = [k for k in current if k not in comp_set]
            insert_at = sum(1 for k in current[:target_pos] if k not in comp_set)

            new_order = remaining[:insert_at] + comp_order + remaining[insert_at:]
            if new_order != current:
                if verbose:
                    print(f"[info] moved extra-input block {comp_order} -> before {current[target_pos]}")
                current = new_order
                changed = True

    return current


def produce_outputs(model, indexes, final_acts, out_dir, verbose=False, parallel_tol=0.05, peak_mem_elf_bytes=0, peak_mem_heap_bytes=0, peak_mem_weight_bytes=0, export_temp=False):
    """
    Produce initial slices, optionally perform peak-mem-aware splitting (if both peak_mem_elf_bytes>0 and peak_mem_heap_bytes>0),
    and write final numbered slice files + TOML.

    Returns dict with paths (slice_dir, slice_order_toml, parallel_groups, temp_dir)
    """
    os.makedirs(out_dir, exist_ok=True)
    filenames = [f"slice{i+1}.onnx" for i in range(len(final_acts))]

    # prepare temp_dir: persistent if export_temp True else temporary and auto-deleted
    tmpdir_obj = None
    if export_temp:
        temp_dir = os.path.join(out_dir, "temp_onnx")
        os.makedirs(temp_dir, exist_ok=True)
        if verbose:
            print(f"Candidates directory (export_temp enabled): {temp_dir}")
    else:
        tmpdir_obj = tempfile.TemporaryDirectory()
        temp_dir = tmpdir_obj.name
        if verbose:
            print("[info] Candidates will be generated in a temporary directory and removed after processing (export_temp disabled).")

    # tracking exported
    seen = set()
    saved = []
    exported_node_lists = []
    display_to_slicefile = {}

    for ai, act in enumerate(final_acts):
        fname = filenames[ai]
        outpath = os.path.join(out_dir, fname)
        if act['type'] == 'linear':
            nodes_list = [n for n in act['nodes'] if n not in seen]
        else:
            nd = act.get('node_display')
            nodes_list = [nd] if (nd and nd not in seen) else []

        if not nodes_list:
            empty_g = helper.make_graph([], name=f"empty_slice_{ai+1}", inputs=list(model.graph.input), outputs=list(model.graph.output))
            empty_m = helper.make_model(empty_g)
            onnx.save(empty_m, outpath)
            saved.append(fname)
            exported_node_lists.append([])
            if verbose:
                print(f"Saved placeholder slice {ai+1} -> {outpath}")
            continue

        start = nodes_list[0]
        end = nodes_list[-1]
        try:
            kept_nodes = find_nodes_between_by_display(indexes, start, end)
            # filter to only display labels in nodes_list
            kept = []
            existing_disp = set(nodes_list)
            for n in kept_nodes:
                idx = None
                for i, nn in enumerate(indexes['nodes']):
                    if nn is n:
                        idx = i
                        break
                if idx is None:
                    continue
                disp = indexes['node_display'].get(idx)
                if disp in existing_disp:
                    kept.append(n)
            if not kept:
                idx = indexes['display_to_idx'].get(end)
                if idx is not None:
                    kept = [indexes['nodes'][idx]]
            export_act_model(kept, model.graph, outpath)
            saved.append(fname)
            exported_node_lists.append(nodes_list)
            if verbose:
                print(f"Saved slice {ai+1} -> {outpath} (start {start} / end {end})")
            for lab in nodes_list:
                seen.add(lab)
                display_to_slicefile[lab] = fname
        except Exception as e:
            idx = indexes['display_to_idx'].get(end)
            if idx is not None:
                try:
                    new_graph = helper.make_graph(nodes=[indexes['nodes'][idx]], name=f"slice_fragment_{ai+1}", inputs=list(model.graph.input), outputs=list(model.graph.output), initializer=list(model.graph.initializer))
                    new_model = helper.make_model(new_graph)
                    onnx.save(new_model, outpath)
                    saved.append(fname)
                    exported_node_lists.append(nodes_list)
                    for lab in nodes_list:
                        seen.add(lab)
                        display_to_slicefile[lab] = fname
                    print(f"Warning: partial export for slice{ai+1} saved; error: {e}")
                    continue
                except Exception:
                    pass
            empty_g = helper.make_graph([], name=f"empty_slice_{ai+1}", inputs=list(model.graph.input), outputs=list(model.graph.output))
            empty_m = helper.make_model(empty_g)
            onnx.save(empty_m, outpath)
            saved.append(fname)
            exported_node_lists.append([])
            print(f"Warning: saved placeholder for slice{ai+1} due to error: {e}")

    # build slice_inputs mapping (dependencies), now including model inputs
    slice_inputs_map = {}
    for i, fname in enumerate(saved):
        nodes_list = exported_node_lists[i]
        upstream = []
        seen_up = set()
        internal_tensors = set()
        for lab in nodes_list:
            di = indexes['display_to_idx'].get(lab)
            if di is None:
                continue
            node = indexes['nodes'][di]
            for out in node.output:
                internal_tensors.add(out)
        for lab in nodes_list:
            di = indexes['display_to_idx'].get(lab)
            if di is None:
                continue
            node = indexes['nodes'][di]
            for inp in node.input:
                if inp in internal_tensors:
                    continue
                producer = indexes['tensor_producer'].get(inp)
                if not producer:
                    continue
                # producer may be "INPUT:name" or "INIT:name" or a display label
                if isinstance(producer, str) and producer.startswith("INPUT:"):
                    input_name = producer.split("INPUT:", 1)[1]
                    if input_name not in seen_up:
                        seen_up.add(input_name)
                        upstream.append(('INPUT', input_name))
                    continue
                if isinstance(producer, str) and producer in indexes.get('display_to_idx', {}):
                    producer = resolve_producer_display(producer, indexes['display_to_idx'], indexes['nodes'], indexes['node_all_producers'])
                if isinstance(producer, str) and producer in display_to_slicefile:
                    pf = display_to_slicefile[producer]
                    if pf != fname and pf not in seen_up:
                        seen_up.add(pf)
                        upstream.append(('SLICE', pf))
        slice_inputs_map[fname] = upstream

    # build downstream map (slice->set of slices that depend on it)
    downstream_map = defaultdict(set)
    for act, ups in slice_inputs_map.items():
        for typ, u in ups:
            if typ == 'SLICE':
                downstream_map[u].add(act)

    model_output_names = set(o.name for o in model.graph.output)

    # detect which saved slices are model-output slices
    is_output_slice = {}
    for i, fname in enumerate(saved):
        nodes_list = exported_node_lists[i]
        out_flag = False
        for lab in nodes_list:
            di = indexes['display_to_idx'].get(lab)
            if di is None:
                continue
            outs = indexes['node_outputs'].get(di, [])
            if any(o in model_output_names for o in outs):
                out_flag = True
                break
        is_output_slice[fname] = out_flag

    # helper: compute initializer bytes used by a slice
    init_by_name = {t.name: t for t in model.graph.initializer}
    slice_param_bytes = {}
    for i, fname in enumerate(saved):
        nodes_list = exported_node_lists[i]
        init_set = set()
        for lab in nodes_list:
            di = indexes['display_to_idx'].get(lab)
            if di is None:
                continue
            node = indexes['nodes'][di]
            for inp in node.input:
                if inp in indexes.get('initializers', set()):
                    init_set.add(inp)
        s = 0
        for iname in init_set:
            init_tensor = init_by_name.get(iname)
            if init_tensor is not None:
                s += initializer_bytes(init_tensor)
        slice_param_bytes[fname] = s

    # candidates: not input (upstream!=[]), not output slice
    candidates = [a for a in saved if any(True for _ in slice_inputs_map.get(a, [])) and not is_output_slice.get(a, False)]

    # group by upstream (only consider upstream SLICE entries for grouping parity)
    groups_by_up = defaultdict(list)
    for a in candidates:
        ups = frozenset([u for typ,u in slice_inputs_map.get(a, []) if typ == 'SLICE'])
        groups_by_up[ups].append(a)

    parallel_groups = []

    for ups, group in groups_by_up.items():
        if len(group) < 2:
            continue
        # filter pairwise-independent (no direct upstream/downstream relation among group members)
        independent = []
        for a in group:
            bad = False
            for b in group:
                if a == b:
                    continue
                if b in [u for typ,u in slice_inputs_map.get(a, []) if typ=='SLICE']:
                    bad = True
                    break
                if b in downstream_map.get(a, set()):
                    bad = True
                    break
            if not bad:
                independent.append(a)
        if len(independent) < 2:
            continue

        # parameter similarity check
        sizes = [slice_param_bytes.get(a, 0) for a in independent]
        max_s = max(sizes) if sizes else 0
        min_s = min(sizes) if sizes else 0

        # if all zero (no params) accept whole independent set
        if max_s == 0:
            ordered = sorted(independent, key=lambda x: saved.index(x))
            parallel_groups.append(", ".join(ordered))
            continue

        # check global tolerance first
        if (max_s - min_s) / max_s <= parallel_tol:
            ordered = sorted(independent, key=lambda x: saved.index(x))
            parallel_groups.append(", ".join(ordered))
            continue

        # size check failed -> attempt clustering by size
        items = sorted(independent, key=lambda a: slice_param_bytes.get(a, 0))
        clusters = []
        cur = [items[0]]
        cur_min = slice_param_bytes.get(items[0], 0)
        cur_max = cur_min
        for x in items[1:]:
            s = slice_param_bytes.get(x, 0)
            new_min = min(cur_min, s)
            new_max = max(cur_max, s)
            if new_max == 0 or (new_max - new_min) / new_max <= parallel_tol:
                cur.append(x)
                cur_min = new_min
                cur_max = new_max
            else:
                clusters.append(cur)
                cur = [x]
                cur_min = s
                cur_max = s
        clusters.append(cur)

        for cl in clusters:
            if len(cl) < 2:
                continue
            cl_sizes = [slice_param_bytes.get(a,0) for a in cl]
            cl_max = max(cl_sizes)
            cl_min = min(cl_sizes)
            if cl_max == 0 or (cl_max - cl_min) / cl_max <= parallel_tol:
                ordered = sorted(cl, key=lambda x: saved.index(x))
                parallel_groups.append(", ".join(ordered))

    # --- At this point we have initial saved/exported_node_lists/slice_inputs_map ---
    # Optionally perform peak-memory-aware splitting of linear slices if requested.

    # file_source_map: maps a temporary key (current saved name or newly created chunk name)
    # to a physical on-disk file path that contains that slice's model
    file_source_map = {}
    for name in saved:
        file_source_map[name] = os.path.join(out_dir, name)

    # Splitting enabled only when both elf and heap thresholds provided (>0) and measurement func available
    do_splitting = (peak_mem_weight_bytes > 0) and (peak_mem_elf_bytes > 0) and (peak_mem_heap_bytes > 0) and (peak_total_from_onnx is not None)

    if do_splitting:
        orig_saved = saved[:]
        for orig_fname in orig_saved:
            try:
                curr_idx = saved.index(orig_fname)
            except ValueError:
                continue
            nodes_list = exported_node_lists[curr_idx]
            # Skip empty or single-node slices
            if not nodes_list or len(nodes_list) <= 1:
                continue
            # Skip multi-input slices
            ups = slice_inputs_map.get(orig_fname, [])
            if ups and len([t for t in ups if t[0] == 'SLICE'] + [t for t in ups if t[0] == 'INPUT'] ) > 1:
                # multi-input detected; leave as-is
                if verbose:
                    print(f"Skipping splitting for {orig_fname} (multi-input detected: {ups})")
                continue

            base = os.path.splitext(orig_fname)[0]
            parts = []
            part_no = 1
            cur_node_idx = 0

            # prefix closure helpers (token boundary)
            n_nodes = len(nodes_list)
            last_index_for_prefix = [i for i in range(n_nodes)]
            for i in range(n_nodes):
                name_i = nodes_list[i]
                last = i
                for k in range(i, n_nodes):
                    nk = nodes_list[k]
                    if nk == name_i:
                        last = k
                        continue
                    ni_len = len(name_i)
                    if nk.startswith(name_i) and len(nk) > ni_len:
                        ch = nk[ni_len]
                        if ch == '_' or ch == '.':
                            last = k
                last_index_for_prefix[i] = last
            def closure_end(s, j):
                end = j
                changed = True
                while changed:
                    changed = False
                    for t in range(s, end + 1):
                        if last_index_for_prefix[t] > end:
                            end = last_index_for_prefix[t]
                            changed = True
                return end

            # greedy expand with measurement
            while cur_node_idx < len(nodes_list):
                prev_accepted = None
                j = cur_node_idx
                while j < len(nodes_list):
                    actual_end = closure_end(cur_node_idx, j)
                    sub_nodes = nodes_list[cur_node_idx: actual_end + 1]
                    candidate_name = f"{base}_part{part_no}.onnx"
                    candidate_path = os.path.join(temp_dir, candidate_name)
                    start = sub_nodes[0]
                    end_label = sub_nodes[-1]
                    try:
                        cand_kept_nodes = find_nodes_between_by_display(indexes, start, end_label)
                        # filter to only display labels in sub_nodes
                        kept = []
                        existing_disp = set(sub_nodes)
                        for n in cand_kept_nodes:
                            idx = None
                            for ii, nn in enumerate(indexes['nodes']):
                                if nn is n:
                                    idx = ii
                                    break
                            if idx is None:
                                continue
                            disp = indexes['node_display'].get(idx)
                            if disp in existing_disp:
                                kept.append(n)
                        if not kept:
                            idx = indexes['display_to_idx'].get(end_label)
                            if idx is not None:
                                kept = [indexes['nodes'][idx]]
                        export_act_model(kept, model.graph, candidate_path)
                    except Exception:
                        # fallback: try exporting single node at actual_end
                        idx_single = indexes['display_to_idx'].get(sub_nodes[-1])
                        if idx_single is not None:
                            try:
                                new_graph = helper.make_graph(nodes=[indexes['nodes'][idx_single]], name=f"frag_{base}_{part_no}", inputs=list(model.graph.input), outputs=list(model.graph.output), initializer=list(model.graph.initializer))
                                new_model = helper.make_model(new_graph)
                                onnx.save(new_model, candidate_path)
                            except Exception:
                                break
                        else:
                            break

                    # measure peak -> now returns (elf_bytes, heap_bytes)
                    try:
                        # elf_b, heap_b = _measure_peak_bytes(candidate_path, verbose=verbose,
                        #                                    heap_scale_factor=1.0, act_pad=16, weight_pad=16, base_ins_size=0, a_bits=8, w_bits=8, b_bits=8)
                        weight_b, elf_b, heap_b = _measure_peak_bytes(
                            candidate_path,
                            verbose=verbose,
                            align=8,
                            heap_scale_factor=1.0,
                            base_ins_size=0,
                            ins_scale=0,
                        )
                    except Exception as e:
                        if verbose:
                            print(f"Warning: peak measurement failed for {candidate_path}: {e}")
                        # treat as exceeding both limits
                        weight_b = peak_mem_weight_bytes + 1
                        elf_b = peak_mem_elf_bytes + 1
                        heap_b = peak_mem_heap_bytes + 1

                    if verbose:
                        print(f"Trying nodes [{cur_node_idx}:{actual_end}] -> {sub_nodes[0]} ... {sub_nodes[-1]} ; "f"weight={weight_b} bytes, heap={heap_b} bytes")

                    # acceptance: BOTH elf and heap must be within their respective limits
                    if (weight_b <= peak_mem_weight_bytes) and (elf_b <= peak_mem_elf_bytes) and (heap_b <= peak_mem_heap_bytes):
                        prev_accepted = (actual_end - cur_node_idx + 1, candidate_path, candidate_name, list(sub_nodes))
                        j = j + 1
                        part_no += 1
                        continue
                    else:
                        if prev_accepted:
                            try:
                                os.remove(candidate_path)
                            except Exception:
                                pass
                            count, p_path, p_name, p_nodes = prev_accepted
                            parts.append((p_name, p_nodes, p_path))
                            cur_node_idx += count
                            break
                        else:
                            parts.append((candidate_name, sub_nodes, candidate_path))
                            cur_node_idx = actual_end + 1
                            part_no += 1
                            break
                else:
                    # reached end
                    if prev_accepted:
                        count, p_path, p_name, p_nodes = prev_accepted
                        parts.append((p_name, p_nodes, p_path))
                        cur_node_idx += count
                    else:
                        actual_end = closure_end(cur_node_idx, cur_node_idx)
                        sub_nodes = nodes_list[cur_node_idx: actual_end + 1]
                        single_name = f"{base}_part{part_no}.onnx"
                        single_path = os.path.join(temp_dir, single_name)
                        idx_single = indexes['display_to_idx'].get(nodes_list[cur_node_idx])
                        try:
                            if idx_single is not None:
                                new_graph = helper.make_graph(nodes=[indexes['nodes'][idx_single]], name=f"frag_{base}_{part_no}", inputs=list(model.graph.input), outputs=list(model.graph.output), initializer=list(model.graph.initializer))
                                new_model = helper.make_model(new_graph)
                                onnx.save(new_model, single_path)
                            parts.append((single_name, sub_nodes, single_path))
                        except Exception:
                            pass
                        cur_node_idx = actual_end + 1
                        part_no += 1

            # If we created only 1 part identical to original, skip replacement
            if len(parts) <= 1:
                if verbose:
                    print(f"No splitting needed for {orig_fname} (parts={len(parts)})")
                continue

            # shift existing files on disk for indices > curr_idx to the right by delta
            new_part_keys = [p[0] for p in parts]
            new_part_node_lists = [p[1] for p in parts]
            delta = len(new_part_keys) - 1
            if delta > 0:
                for i in range(len(saved) - 1, curr_idx, -1):
                    key = saved[i]
                    old_path = file_source_map.get(key, os.path.join(out_dir, key))
                    new_idx_1based = (i + 1) + delta
                    new_name = f"slice{new_idx_1based}.onnx"
                    new_path = os.path.join(out_dir, new_name)
                    try:
                        if os.path.exists(old_path) and os.path.abspath(old_path) != os.path.abspath(new_path):
                            if os.path.exists(new_path):
                                bak = new_path + ".bak"
                                try:
                                    os.rename(new_path, bak)
                                except Exception:
                                    pass
                            os.rename(old_path, new_path)
                    except Exception as e:
                        if verbose:
                            print(f"Warning: failed to shift file {old_path} -> {new_path}: {e}")
                    file_source_map[key] = new_path

            # register new parts (they already exist in temp_dir)
            for p_name, p_nodes, p_path in parts:
                file_source_map[p_name] = p_path

            # replace in saved/exported_node_lists
            saved[curr_idx:curr_idx+1] = new_part_keys
            exported_node_lists[curr_idx:curr_idx+1] = new_part_node_lists

            # update display_to_slicefile mapping
            for idx_p, p_key in enumerate(new_part_keys):
                p_nodes = new_part_node_lists[idx_p]
                for lab in p_nodes:
                    display_to_slicefile[lab] = p_key

            # update slice_inputs_map:
            original_upstream = slice_inputs_map.get(orig_fname, [])
            for idx_p, p_key in enumerate(new_part_keys):
                if idx_p == 0:
                    slice_inputs_map[p_key] = original_upstream.copy()
                else:
                    slice_inputs_map[p_key] = [( 'SLICE', new_part_keys[idx_p - 1])]
            if orig_fname in slice_inputs_map:
                del slice_inputs_map[orig_fname]

            # update other slices' upstreams that referenced original: replace original with last part key
            last_part_key = new_part_keys[-1]
            for a, ups in list(slice_inputs_map.items()):
                changed = False
                new_ups = []
                for typ,u in ups:
                    if typ == 'SLICE' and u == orig_fname:
                        new_ups.append(('SLICE', last_part_key))
                        changed = True
                    else:
                        new_ups.append((typ,u))
                if changed:
                    slice_inputs_map[a] = new_ups

            if verbose:
                print(f"Split {orig_fname} -> {len(new_part_keys)} parts: {new_part_keys}")

        # After splitting (or skipping), determine final slice order first.
    # Then stage the final ONNX files in a temp dir, remove old slice*.onnx in out_dir,
    # and move the staged files back in one shot.
    old_saved = saved[:]
    final_saved = reorder_nonprimary_input_components(
        old_saved,
        slice_inputs_map,
        indexes.get("graph_inputs", []),
        verbose=verbose,
    )

    final_filenames = [f"slice{i+1}.onnx" for i in range(len(final_saved))]

    if verbose:
        print("[info] old slice order:", old_saved)
        print("[info] new slice order:", final_saved)

    stage_obj = tempfile.TemporaryDirectory(prefix="slice_final_stage_")
    stage_dir = stage_obj.name

    try:
        staged_paths = []

        # 1) 先把最终顺序对应的 ONNX 全部复制到临时目录
        for i, key in enumerate(final_saved):
            src = file_source_map.get(key)
            staged = os.path.join(stage_dir, final_filenames[i])

            if src is None or not os.path.exists(src):
                empty_g = helper.make_graph(
                    [],
                    name=f"empty_slice_final_{i+1}",
                    inputs=list(model.graph.input),
                    outputs=list(model.graph.output),
                )
                empty_m = helper.make_model(empty_g)
                onnx.save(empty_m, staged)
                if verbose:
                    print(f"Warning: missing source for {key}; staged placeholder -> {staged}")
            else:
                shutil.copyfile(src, staged)

            staged_paths.append(staged)

        # 2) 临时目录完整后，再删除 out_dir 中旧的 slice*.onnx
        for fn in os.listdir(out_dir):
            if re.fullmatch(r"slice\d+\.onnx", fn):
                try:
                    os.remove(os.path.join(out_dir, fn))
                except Exception as e:
                    raise RuntimeError(f"failed to remove old output {fn}: {e}")

        # 3) 把临时目录里的文件搬回 out_dir，使用最终文件名
        for staged, fn in zip(staged_paths, final_filenames):
            dst = os.path.join(out_dir, fn)
            shutil.move(staged, dst)

        if verbose:
            print("[info] Replaced out_dir slice files via temp staging successfully.")

    finally:
        try:
            stage_obj.cleanup()
        except Exception:
            pass

    # Rebuild exported_node_lists aligned to final_saved
    key_to_nodes = {}
    for idx, k in enumerate(saved):
        key_to_nodes[k] = exported_node_lists[idx] if idx < len(exported_node_lists) else []
    final_exported_node_lists = [key_to_nodes.get(k, []) for k in final_saved]

    # Build final slice_inputs mapping with final filenames
    key_to_finalname = {key: final_filenames[i] for i, key in enumerate(final_saved)}
    final_slice_inputs = {}
    for i, key in enumerate(final_saved):
        ups = slice_inputs_map.get(key, [])
        mapped = []
        for typ,u in ups:
            if typ == 'SLICE':
                mapped.append(key_to_finalname.get(u, u))
            else:  # INPUT
                mapped.append(u)
        final_slice_inputs[key_to_finalname[key]] = mapped

    # final parallel_groups: map detected groups to final filenames
    final_parallel_groups = []
    for pg in parallel_groups:
        members = [m.strip() for m in pg.split(",")]
        mapped = []
        for m in members:
            if m in key_to_finalname:
                mapped.append(key_to_finalname[m])
            else:
                found = [k for k in final_saved if k.startswith(os.path.splitext(m)[0])]
                if found:
                    mapped.append(key_to_finalname[found[-1]])
        if len(mapped) >= 2:
            final_parallel_groups.append(", ".join(mapped))

    # Map model.graph.input names -> input_tensor labels (order preserved)
    graph_input_names = indexes.get('graph_inputs', [])
    input_name_to_label = {}
    for idx, iname in enumerate(graph_input_names, start=1):
        input_name_to_label[iname] = f"input_tensor{idx}"

    # Build final slice_dependency mapping (INPUT -> input_tensor labels)
    slice_dependency = {}
    # Build slice_inputs_list as all graph input labels (order preserved)
    slice_inputs_list = [input_name_to_label[iname] for iname in graph_input_names]

    for fname, ups in final_slice_inputs.items():
        mapped = []
        for u in ups:
            if u in final_filenames:
                mapped.append(u)
            else:
                label = input_name_to_label.get(u, f"input_tensor_unknown_{u}")
                mapped.append(label)
        slice_dependency[fname] = mapped

    # slice_order (final filenames)
    final_filenames_out = final_filenames[:]

    # slice_outputs
    # slice_outputs = [fname for fname, flag in is_output_slice.items() if flag and fname in final_filenames_out]
    # slice_outputs: recompute after final renumbering
    slice_outputs = []
    for fname, nodes_list in zip(final_filenames_out, final_exported_node_lists):
        is_output_act = False
        for lab in nodes_list:
            di = indexes['display_to_idx'].get(lab)
            if di is None:
                continue
            outs = indexes['node_outputs'].get(di, [])
            if any(o in model_output_names for o in outs):
                is_output_act = True
                break
        if is_output_act:
            slice_outputs.append(fname)

    # assemble TOML object
    toml_obj = {
        "slice_order": final_filenames_out,
        "slice_inputs": slice_inputs_list,
        "slice_outputs": slice_outputs
    }
    if final_parallel_groups:
        toml_obj["parallel_groups"] = final_parallel_groups

    toml_obj["slice_dependency"] = slice_dependency

    toml_path = os.path.join(out_dir, "slice_order.toml")
    with open(toml_path, "w", encoding="utf-8") as tf:
        toml.dump(toml_obj, tf)

    if verbose:
        print("Wrote final slice-order TOML:", toml_path)
        if final_parallel_groups:
            print("Detected parallel groups (mapped):")
            for pg in final_parallel_groups:
                print("  ", pg)
        else:
            print("No parallel groups detected (final).")

    # cleanup temporary dir if used and export_temp is False
    if not export_temp and tmpdir_obj is not None:
        try:
            tmpdir_obj.cleanup()
            if verbose:
                print("[info] Temporary candidates were removed (export_temp disabled).")
        except Exception:
            pass

    return {"slice_dir": out_dir, "slice_order_toml": toml_path, "parallel_groups": final_parallel_groups, "temp_dir": temp_dir}

def analyze_minimal(onnx_path, out_dir, verbose=False, parallel_tol=0.05, peak_mem_elf_mb=1.0, peak_mem_heap_mb=1.0, peak_mem_weight_mb=1.0, export_temp=False):
    model = load_model(onnx_path)
    indexes = build_indexes(model)
    initial_acts = build_initial_acts(indexes)
    deps, indeg = build_act_dependencies(initial_acts, indexes)
    order, ok = topo_sort_acts(deps, indeg)
    final_acts = [initial_acts[i] for i in order]
    if verbose:
        print(f"Built {len([a for a in initial_acts if a['type']=='linear'])} linear acts and "
              f"{len([a for a in initial_acts if a['type']=='merge'])} merge acts (total {len(initial_acts)}).")
        print("\nDetected slices (reordered to satisfy inter-act dependencies):\n")
        for new_idx, original_idx in enumerate(order, 1):
            act = initial_acts[original_idx]
            if act['type'] == 'linear':
                desc = " -> ".join(act['nodes'])
            else:
                prods = act.get('producers', [])
                desc = f"({', '.join(prods)}) ---- {act.get('node_display')}"
            print(f"slice{new_idx} (orig_idx={original_idx}): {desc}")

    # ensure merge nodes isolated
    merge_displays = set(a['node_display'] for a in initial_acts if a.get('type') == 'merge')
    if merge_displays:
        sanitized = []
        for act in final_acts:
            if act['type'].startswith('linear'):
                new_nodes = [n for n in act['nodes'] if n not in merge_displays]
                new_nodes = [n for n in new_nodes if not (isinstance(n, str) and n.strip() == '')]
                if new_nodes:
                    act_copy = act.copy()
                    act_copy['nodes'] = new_nodes
                    sanitized.append(act_copy)
            else:
                sanitized.append(act)
        final_acts = sanitized

    # move outputs to end
    model_output_names = set(o.name for o in model.graph.output)
    final_output_flags = []
    for act in final_acts:
        is_output_act = False
        if act['type'].startswith('linear'):
            for lab in act['nodes']:
                if lab.startswith("outputs"):
                    import re
                    m = re.search(r'outputs \((.*)\)', lab)
                    if m:
                        outs = [x.strip() for x in m.group(1).split(',')]
                        if any(o in model_output_names for o in outs):
                            is_output_act = True
                            break
                else:
                    di = indexes['display_to_idx'].get(lab)
                    if di is not None:
                        outs = indexes['node_outputs'].get(di, [])
                        if any(o in model_output_names for o in outs):
                            is_output_act = True
                            break
        else:
            disp = act.get('node_display')
            if disp:
                di = indexes['display_to_idx'].get(disp)
                if di is not None:
                    outs = indexes['node_outputs'].get(di, [])
                    if any(o in model_output_names for o in outs):
                        is_output_act = True
        final_output_flags.append(is_output_act)

    non_outputs = [a for a, flag in zip(final_acts, final_output_flags) if not flag]
    outputs = [a for a, flag in zip(final_acts, final_output_flags) if flag]
    final_acts = non_outputs + outputs

    # convert MB to bytes for both thresholds
    peak_mem_elf_bytes = int(peak_mem_elf_mb * 1024.0 * 1024.0) if peak_mem_elf_mb and peak_mem_elf_mb > 0 else 0
    peak_mem_heap_bytes = int(peak_mem_heap_mb * 1024.0 * 1024.0) if peak_mem_heap_mb and peak_mem_heap_mb > 0 else 0
    peak_mem_weight_bytes = int(peak_mem_weight_mb * 1024.0 * 1024.0) if peak_mem_weight_mb and peak_mem_weight_mb > 0 else 0

    res = produce_outputs(model, indexes, final_acts, out_dir, verbose=verbose, parallel_tol=parallel_tol, peak_mem_elf_bytes=peak_mem_elf_bytes, peak_mem_heap_bytes=peak_mem_heap_bytes, peak_mem_weight_bytes=peak_mem_weight_bytes, export_temp=export_temp)
    return res

def main():
    p = argparse.ArgumentParser(description="Minimal ONNX slice exporter + TOML (with optional peak-mem splitting)")
    p.add_argument("-i", "--input", required=True, help="Input ONNX model")
    p.add_argument("-o", "--out", required=True, help="Output directory for slice files")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--parallel_tol", type=float, default=0.05, help="Parameter size tolerance for parallel grouping (fraction, default 0.05)")
    p.add_argument("--peak_mem_elf", type=float, default=1.0, help="If >0: ELF memory limit per chunk in MB (splitting enabled when both ELF and HEAP thresholds >0 and onnx_peak_mem_cal available).")
    p.add_argument("--peak_mem_heap", type=float, default=1.0, help="If >0: HEAP memory limit per chunk in MB (splitting enabled when both ELF and HEAP thresholds >0 and onnx_peak_mem_cal available).")
    p.add_argument("--peak_mem_weight", type=float, default=1.0, help="Parameter memory limit per chunk in MB; if <=0, weight limit is disabled")
    p.add_argument("--export_temp", action="store_true", help="If set, keep the temporary candidate folder out_dir/temp_onnx. Default: disabled (use a transient temp dir that is removed).")
    args = p.parse_args()

    if (args.peak_mem_elf > 0 and args.peak_mem_heap > 0) and peak_total_from_onnx is None:
        print("Warning: peak_total_from_onnx not available (onnx_peak_mem_cal import failed). Splitting disabled.")
    res = analyze_minimal(args.input, args.out, verbose=args.verbose, parallel_tol=args.parallel_tol, peak_mem_elf_mb=args.peak_mem_elf, peak_mem_heap_mb=args.peak_mem_heap, peak_mem_weight_mb=args.peak_mem_weight, export_temp=args.export_temp)
    print("Done. Outputs:", res)

if __name__ == '__main__':
    main()


