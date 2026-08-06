#!/usr/bin/env python3
import argparse
import onnx
from onnx import helper, TensorProto
from collections import deque, defaultdict
import re

def safe(name: str) -> str:
    return re.sub(r'[^0-9A-Za-z_]', '_', name)

def safe_model(model):
    for n in model.graph.node:
        n.name = safe(n.name)
        n.input[:]  = [safe(i)  for i in n.input]
        n.output[:] = [safe(o) for o in n.output]
    for t in model.graph.initializer:
        t.name = safe(t.name)
    for seq in (model.graph.input, model.graph.output, model.graph.value_info):
        for vi in seq:
            vi.name = safe(vi.name)
    if hasattr(model.graph, "quantization_annotation"):
        for q in model.graph.quantization_annotation:
            q.tensor_name = safe(q.tensor_name)

def build_adjacency(graph):
    prod = {}
    cons = defaultdict(list)
    for n in graph.node:
        for out in n.output:
            prod[out] = n.name
        for inp in n.input:
            cons[inp].append(n.name)
    return prod, cons

def find_successor_nodes(graph, start_name):
    prod_map, cons_map = build_adjacency(graph)
    name2node = {n.name: n for n in graph.node}
    start_node = name2node.get(start_name)
    if start_node is None:
        raise ValueError(f"Start node '{start_name}' not found.")
    reachable = set([start_name])
    q = deque([start_node])
    while q:
        node = q.popleft()
        for out_tensor in node.output:
            for succ in cons_map[out_tensor]:
                if succ not in reachable:
                    reachable.add(succ)
                    q.append(name2node[succ])
    sub_nodes = [n for n in graph.node if n.name in reachable]
    indeg = defaultdict(int)
    for node in sub_nodes:
        for inp in node.input:
            pred = prod_map.get(inp)
            if pred in reachable:
                indeg[node.name] += 1
    zero_in = deque([n.name for n in sub_nodes if indeg[n.name] == 0])
    topo = []
    while zero_in:
        name = zero_in.popleft()
        node = name2node[name]
        topo.append(node)
        for out in node.output:
            for succ in cons_map[out]:
                if succ in reachable:
                    indeg[succ] -= 1
                    if indeg[succ] == 0:
                        zero_in.append(succ)
    return topo

# ---------- shape inference heuristics ----------
def get_initializer_map(graph):
    return {init.name: init for init in graph.initializer}

def shape_from_value_info(vi):
    # Return list where dims are either int (known) or string (symbolic).
    shape = []
    tt = vi.type.tensor_type
    if not tt or not tt.shape:
        return None
    for i, d in enumerate(tt.shape.dim):
        if d.HasField('dim_value'):
            shape.append(int(d.dim_value))
        elif d.HasField('dim_param') and d.dim_param:
            shape.append(d.dim_param)
        else:
            # symbolic unknown: use placeholder name
            shape.append(f"unk_{i}")
    return shape if shape else None

def infer_input_shape_for_node(node, graph, init_map, vi_map, input_name):
    """
    Try to infer a reasonable shape (list of dims) for the external tensor 'input_name'
    based on the op type and initializers present at this node.
    Return list of dims where each dim is either int (known) or a string (symbolic).
    """
    op = node.op_type
    # convenience: get initializer arrays shapes if present
    def init_shape(nm):
        init = init_map.get(nm)
        if init is None:
            return None
        return tuple(init.dims)

    # 1) If value_info exists for this tensor, use that directly
    if input_name in vi_map:
        s = shape_from_value_info(vi_map[input_name])
        if s:
            return s

    # 2) op-specific heuristics
    if op in ("Gemm",):
        # Gemm inputs: A, B, C
        # Y = alpha * A * B + beta * C
        # A: (M x K), B: (K x N) if transB=0
        transB = 0
        transA = 0
        for a in node.attribute:
            if a.name == "transB":
                transB = int(a.i)
            if a.name == "transA":
                transA = int(a.i)
        # find indexes
        inp_list = list(node.input)
        # identify which input is our target
        # if input is A (idx 0)
        if len(inp_list) >= 2 and inp_list[0] == input_name:
            B_shape = init_shape(inp_list[1])
            if B_shape and len(B_shape) == 2:
                # B is (Kb, Nb) in storage
                if transB == 0:
                    K = int(B_shape[0])
                else:
                    K = int(B_shape[1])
                # return [M (unknown), K]
                return [f"{input_name}_d0", K]
            else:
                return [f"{input_name}_d0", f"{input_name}_d1"]
        # if input is B (idx1)
        if len(inp_list) >= 2 and inp_list[1] == input_name:
            A_shape = init_shape(inp_list[0])
            if A_shape and len(A_shape) == 2:
                # A is (M,K)
                if transB == 0:
                    # B is (K,N)
                    K = int(A_shape[1])
                    return [K, f"{input_name}_d1"]
            # fallback: 2D
            return [f"{input_name}_d0", f"{input_name}_d1"]

    if op in ("MatMul",):
        # MatMul A x B
        inp_list = list(node.input)
        if len(inp_list) >= 2 and inp_list[1] == input_name:
            B_shape = init_shape(inp_list[1])
            if B_shape and len(B_shape) == 2:
                # B is (K,N) => A is (M,K)
                # so B shape known -> B rank 2 -> use that knowledge to set its shape
                return [int(B_shape[0]), int(B_shape[1])]
            return [f"{input_name}_d0", f"{input_name}_d1"]
        if len(inp_list) >= 2 and inp_list[0] == input_name:
            B_shape = init_shape(inp_list[1])
            if B_shape and len(B_shape) == 2:
                # infer A as [None, K]
                K = int(B_shape[0])
                return [f"{input_name}_d0", K]
            return [f"{input_name}_d0", f"{input_name}_d1"]

    if op in ("Conv", "ConvTranspose"):
        # Conv inputs: X, W, (B)
        # W: [C_out, C_in/group, kH, kW]
        inp_list = list(node.input)
        if len(inp_list) >= 2 and inp_list[1] == input_name:
            # weight itself -> we can return its own shape
            W_shape = init_shape(inp_list[1])
            if W_shape:
                return list(W_shape)
            else:
                return [f"{input_name}_d0", f"{input_name}_d1", f"{input_name}_d2", f"{input_name}_d3"]
        # if input is X
        if len(inp_list) >= 2 and inp_list[0] == input_name:
            W_shape = init_shape(inp_list[1])
            group = 1
            for a in node.attribute:
                if a.name == "group":
                    group = int(a.i)
            if W_shape and len(W_shape) >= 2:
                C_in_per_group = int(W_shape[1])
                C_in = C_in_per_group * group
                # produce [N, C_in, H, W] with H/W symbolic
                return [f"{input_name}_N", C_in, f"{input_name}_H", f"{input_name}_W"]
            else:
                return [f"{input_name}_N", f"{input_name}_C", f"{input_name}_H", f"{input_name}_W"]

    # If op is Reshape and the second input is a shape-constant initializer, we can take its rank
    if op == "Reshape":
        # Reshape inputs: data, shape_tensor
        inp_list = list(node.input)
        if len(inp_list) >= 2:
            shape_init = init_map.get(inp_list[1])
            if shape_init is not None:
                # shape_init contains ints for new shape
                shape_vals = tuple(shape_init.dims)
                # use symbolic names for non-positive (0 means copy) but record length
                return [f"{input_name}_d{i}" for i in range(len(shape_vals))]

    # Fallback: if there is value_info for outputs of this node, try to infer rank
    # look through node.output and see if any has value_info
    for out in node.output:
        if out in vi_map:
            s = shape_from_value_info(vi_map[out])
            if s:
                # assume input has similar rank: if ranks equal, map input dims to same rank; else fallback to s rank
                return [f"{input_name}_d{i}" for i in range(len(s))]

    # Final fallback: assume 2D (matrix)
    return [f"{input_name}_d0", f"{input_name}_d1"]

def extract_subgraph_from_start(model, start_name, verbose=False):
    graph = model.graph
    nodes = find_successor_nodes(graph, start_name)

    # collect tensors used
    tensors = set()
    for n in nodes:
        tensors.update(n.input)
        tensors.update(n.output)

    init_map = get_initializer_map(graph)
    vi_map = {vi.name: vi for vi in graph.value_info}
    vi_map.update({vi.name: vi for vi in graph.input})
    vi_map.update({vi.name: vi for vi in graph.output})

    # initializers for this subgraph
    new_inits = [t for t in graph.initializer if t.name in tensors]
    init_names = {t.name for t in new_inits}

    prod_map, _ = build_adjacency(graph)
    node_names = {n.name for n in nodes}

    # determine external inputs of the subgraph
    sub_inputs = []
    for inp in nodes[0].input:
        prod = prod_map.get(inp)
        if prod is None or prod not in node_names:
            sub_inputs.append(inp)

    # compute outputs: outputs produced by subgraph nodes that are not consumed inside subgraph
    consumed = set()
    for n in nodes:
        consumed.update(n.input)
    sub_outputs = [t for n in nodes for t in n.output if t not in consumed]

    # For each external non-initializer, infer shape
    # We'll create one graph.input per external tensor that is not initializer.
    # Names: first -> "input", others "input_1", "input_2", ...
    external_non_init = [nm for nm in sub_inputs if nm not in init_names]

    input_name_map = {}  # orig tensor name -> new graph input name
    created_inputs = []  # list of ValueInfoProto

    for idx, orig in enumerate(external_non_init):
        new_name = "input" if idx == 0 else f"input_{idx}"
        # ensure no collision with existing names
        i = 0
        while new_name in tensors or new_name in prod_map or any(inp.name == new_name for inp in graph.input):
            i += 1
            new_name = f"input_{idx}_{i}"

        # find the node among nodes which consumes this external tensor earliest (prefer the start node)
        # We'll inspect the start node (nodes[0]) first; if not present, search nodes for first consumer.
        consumer_node = None
        if orig in nodes[0].input:
            consumer_node = nodes[0]
        else:
            for n in nodes:
                if orig in n.input:
                    consumer_node = n
                    break

        # infer shape using heuristics
        shape = None
        if consumer_node is not None:
            shape = infer_input_shape_for_node(consumer_node, graph, init_map, vi_map, orig)
        if shape is None:
            # fallback to create rank-1 symbolic
            shape = [f"{new_name}_d0"]

        # convert shape entries to either ints or symbolic strings acceptable to make_tensor_value_info
        shapedims = []
        for d_i, d in enumerate(shape):
            if isinstance(d, int):
                shapedims.append(int(d))
            elif isinstance(d, str):
                # use a reasonable dim_param name
                # avoid illegal chars
                dp = safe(str(d))
                # make it unique per input
                dp = f"{new_name}_{dp}"
                shapedims.append(dp)
            else:
                # fallback symbolic
                shapedims.append(f"{new_name}_d{d_i}")

        # create the input value_info with inferred rank (symbolic dims)
        vi = helper.make_tensor_value_info(new_name, TensorProto.FLOAT, shapedims)
        created_inputs.append(vi)
        input_name_map[orig] = new_name
        if verbose:
            print(f"[INFER] external '{orig}' -> new input '{new_name}' shape {shapedims}")

    # Now, replace occurrences of these external names in subgraph nodes to use the created input names
    if input_name_map:
        for n in nodes:
            n.input[:] = [input_name_map.get(inp, inp) for inp in n.input]

    # Build outputs value_info preserving original vi when available; otherwise create symbolic dims
    def make_vi_list(names):
        ret = []
        for name in names:
            if name in vi_map:
                ret.append(vi_map[name])
            else:
                # create generic output with unknown rank: try to give it same rank as an existing input if logical,
                # else fallback to 1D symbolic
                ret.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, []))
        return ret

    new_inputs = created_inputs if created_inputs else [helper.make_tensor_value_info("input", TensorProto.FLOAT, [])]
    new_outputs = make_vi_list(sub_outputs)

    # value_info: keep original ones inside tensors if present
    new_value_info = [vi for vi in graph.value_info if vi.name in tensors]
    # make sure outputs are included
    existing_vi_names = {vi.name for vi in new_value_info}
    for vi in new_outputs:
        if vi.name not in existing_vi_names:
            new_value_info.append(vi)
            existing_vi_names.add(vi.name)

    # Build new graph with nodes (topological order)
    new_graph = helper.make_graph(
        nodes=nodes,
        name=(graph.name or "subgraph") + "_from_" + safe(start_name),
        inputs=new_inputs,
        outputs=new_outputs,
        initializer=new_inits,
        value_info=new_value_info
    )

    new_model = helper.make_model(new_graph, producer_name="onnx_extract_from_start")
    new_model.opset_import.extend(model.opset_import)
    safe_model(new_model)
    return new_model

# ---------- CLI ----------
def main():
    parser = argparse.ArgumentParser(description="Extract ONNX subgraph from start node and infer input ranks.")
    parser.add_argument("--input", required=True, help="Input ONNX model path")
    parser.add_argument("--start", required=True, help="Start node name")
    parser.add_argument("--output", required=True, help="Output ONNX model path")
    parser.add_argument("--verbose", action="store_true", help="Verbose prints")
    args = parser.parse_args()

    model = onnx.load(args.input)
    new_model = extract_subgraph_from_start(model, args.start, verbose=args.verbose)
    onnx.save(new_model, args.output)
    print(f"Saved subgraph from '{args.start}' -> {args.output}")

if __name__ == "__main__":
    main()
