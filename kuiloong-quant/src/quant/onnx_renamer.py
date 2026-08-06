#!/usr/bin/env python3
"""
Rename nodes and suffix nearest downstream multiplicative node after Softmax.

Behavior (exactly):
 1) Rename every node to: {model_name}_{OpType}_{N} (global counter starting at 1).
    NodeProto.name is overwritten with this string.
 2) For each Softmax node (after renaming), search downstream along dataflow.
    - BFS starting from Softmax outputs' consumers.
    - You MAY traverse through nodes whose op_type is in PASS_THROUGH_OPS.
    - If you encounter a multiplicative node (op_type in MULT_OPS) reachable
      by a path that only goes through PASS_THROUGH_OPS, take the first (nearest)
      such multiplicative node and append "_softmax" to its name (if not already).
    - If no such path exists (all paths blocked by non-pass-through / non-mult ops),
      do nothing for that Softmax.
 3) Do NOT modify tensors, initializers, graph inputs/outputs, attributes, or do any cleanup.
    Only node.name fields may be changed.

PASS_THROUGH_OPS  currently = {"Unsqueeze","Identity","Cast","Transpose","Expand","Squeeze","Concat"}
MULT_OPS = {"Mul", "MatMul", "Gemm"}

This script intentionally avoids any other transformations.
"""
import argparse
import onnx
from collections import deque, defaultdict

PASS_THROUGH_OPS = {"Unsqueeze", "Identity", "Cast", "Transpose", "Expand", "Squeeze", "Concat"}
MULT_OPS = {"Mul", "MatMul", "Gemm"}

def rename_all_nodes(model: onnx.ModelProto, model_name: str, verbose: bool=False):
    graph = model.graph
    cnt = 0
    # assign new names
    for node in graph.node:
        cnt += 1
        new_name = f"{model_name}_{node.op_type}_{cnt}"
        # Overwrite node.name
        old = node.name if node.name else "(unnamed)"
        node.name = new_name
        if verbose:
            print(f"[RENAME] {old:30s} -> {new_name}")
    return

def build_tensor_maps(graph):
    # Map tensor -> producer node index (only producers from nodes)
    tensor_producer = {}
    # Map tensor -> list of consumer node indices
    tensor_consumers = defaultdict(list)
    # Build node index map
    node_list = list(graph.node)
    name_to_idx = {node.name: idx for idx, node in enumerate(node_list)}
    for idx, node in enumerate(node_list):
        for out_t in node.output:
            if out_t:
                tensor_producer[out_t] = idx
        for in_t in node.input:
            if in_t:
                tensor_consumers[in_t].append(idx)
    return tensor_producer, tensor_consumers, node_list, name_to_idx

def find_nearest_mult_node_from_softmax(soft_idx, node_list, tensor_consumers, verbose=False):
    """
    BFS starting from softmax node outputs' consumers; only allow traversing through PASS_THROUGH_OPS.
    Return the index of the first multiplicative node found, or None.
    """
    visited = set()
    q = deque()

    soft_node = node_list[soft_idx]
    # seed queue with consumers of softmax outputs
    for out_t in soft_node.output:
        for cidx in tensor_consumers.get(out_t, []):
            if cidx not in visited:
                visited.add(cidx)
                q.append(cidx)

    while q:
        cur_idx = q.popleft()
        cur_node = node_list[cur_idx]
        op = cur_node.op_type

        if verbose:
            print(f"  [BFS] visiting node idx={cur_idx}, name={cur_node.name}, op={op}")

        if op in MULT_OPS:
            # found nearest multiplicative node via allowed traversal so far
            return cur_idx

        # if current node is pass-through, enqueue its consumers
        if op in PASS_THROUGH_OPS:
            # add consumers of each output tensor
            for out_t in cur_node.output:
                for cidx in tensor_consumers.get(out_t, []):
                    if cidx not in visited:
                        visited.add(cidx)
                        q.append(cidx)
            # continue BFS
            continue
        else:
            # This path is blocked by a non-pass-through, non-mult op.
            # We *do not* traverse beyond this node on this path.
            if verbose:
                print(f"    [BFS] blocked by op {op} (not pass-through and not multiplicative).")
            continue

    return None

def suffix_multiplicative_nodes_after_softmax(model: onnx.ModelProto, verbose: bool=False):
    graph = model.graph
    tensor_producer, tensor_consumers, node_list, name_to_idx = build_tensor_maps(graph)

    renamed_count = 0
    # iterate nodes to find Softmax (use enumerate on current node_list)
    for soft_idx, node in enumerate(node_list):
        if node.op_type != "Softmax":
            continue
        if verbose:
            print(f"[SOFTMAX] Found Softmax node idx={soft_idx}, name={node.name}")
        mult_idx = find_nearest_mult_node_from_softmax(soft_idx, node_list, tensor_consumers, verbose=verbose)
        if mult_idx is None:
            if verbose:
                print(f"  [SOFTMAX] No eligible multiplicative node reachable through pass-through ops -> skip")
            continue
        mult_node = node_list[mult_idx]
        old_name = mult_node.name if mult_node.name else "(unnamed_mult)"
        if old_name.endswith("_softmax"):
            if verbose:
                print(f"  [SOFTMAX] Multiplicative node already suffixed ({old_name}) -> skip")
            continue
        new_name = old_name + "_softmax"
        # ensure uniqueness: if new_name collides with an existing node name, append numeric suffix
        existing_names = {n.name for n in node_list if n.name}
        if new_name in existing_names:
            # choose a unique variant
            i = 1
            cand = f"{new_name}_{i}"
            while cand in existing_names:
                i += 1
                cand = f"{new_name}_{i}"
            new_name = cand
        # set new name
        mult_node.name = new_name
        renamed_count += 1
        if verbose:
            print(f"  [SOFTMAX] Suffixing multiplicative node idx={mult_idx}: {old_name} -> {new_name}")

    if verbose:
        print(f"[SUMMARY] Total multiplicative nodes suffixed: {renamed_count}")
    return renamed_count

def main():
    p = argparse.ArgumentParser(description="Rename nodes and suffix multiplicative node after Softmax")
    p.add_argument("-i", "--input", required=True, help="Input ONNX file")
    p.add_argument("-o", "--output", required=True, help="Output ONNX file")
    p.add_argument("--model-name", default="model", help="Prefix for renamed nodes (default: model)")
    p.add_argument("--verbose", action="store_true", help="Verbose debug prints")
    args = p.parse_args()

    if args.verbose:
        print(f"Loading model: {args.input}")
    model = onnx.load(args.input)

    if args.verbose:
        print("Step 1: rename all nodes")
    rename_all_nodes(model, args.model_name, verbose=args.verbose)

    if args.verbose:
        print("Step 2: find Softmax nodes and suffix nearest multiplicative nodes (if reachable)")
        print(f"  PASS_THROUGH_OPS = {sorted(PASS_THROUGH_OPS)}")
        print(f"  MULT_OPS = {sorted(MULT_OPS)}")

    suffix_multiplicative_nodes_after_softmax(model, verbose=args.verbose)

    if args.verbose:
        print(f"Saving modified model to: {args.output}")
    onnx.save(model, args.output)
    if args.verbose:
        print("Done.")

if __name__ == "__main__":
    main()
