import os
import shutil
import onnx
import numpy as np
from onnx import numpy_helper, helper, TensorProto

# constants
CONV_LIKE = {"Conv", "Gemm", "MatMul", "FC", "ConvTranspose", "MatMulInteger", "GemmInteger"}
INT8 = onnx.TensorProto.INT8
INT16 = onnx.TensorProto.INT16
INT8_MIN, INT8_MAX = -128, 127
INT16_MIN, INT16_MAX = -32768, 32767


def clamp_and_cast(arr: np.ndarray, target):
    if np.issubdtype(arr.dtype, np.floating):
        arr = np.rint(arr)
    if target == np.int8 or target is np.int8:
        arr = np.clip(arr, INT8_MIN, INT8_MAX).astype(np.int8)
    elif target == np.int16 or target is np.int16:
        arr = np.clip(arr, INT16_MIN, INT16_MAX).astype(np.int16)
    else:
        if target == INT8:
            arr = np.clip(arr, INT8_MIN, INT8_MAX).astype(np.int8)
        elif target == INT16:
            arr = np.clip(arr, INT16_MIN, INT16_MAX).astype(np.int16)
        else:
            arr = arr.astype(target)
    return arr


def convert_tensorproto(tp: onnx.TensorProto, target_np):
    arr = numpy_helper.to_array(tp)
    arr = clamp_and_cast(arr, target_np)
    new_tp = numpy_helper.from_array(arr, name=tp.name)
    return new_tp


def collect_conv_names(model):
    names = []
    for node in model.graph.node:
        if node.op_type in CONV_LIKE and node.name:
            names.append(node.name)
    return names


def detect_bias_add_initializers_strict(model):
    init_names = {init.name for init in model.graph.initializer}
    conv_names = collect_conv_names(model)
    bias_inits = set()
    mapping = {}
    for node in model.graph.node:
        if node.op_type != "Add":
            continue
        add_name = node.name
        if not add_name:
            continue
        matched = []
        for conv_name in conv_names:
            if conv_name and conv_name in add_name:
                inits = [inp for inp in node.input if inp in init_names]
                if inits:
                    matched.append((conv_name, inits))
                    for i in inits:
                        bias_inits.add(i)
        if matched:
            mapping[add_name] = matched
    return bias_inits, mapping


def detect_div_initializers(model):
    init_names = {init.name for init in model.graph.initializer}
    div_inits = set()
    mapping = {}
    for node in model.graph.node:
        if node.op_type != "Div":
            continue
        inits = [inp for inp in node.input if inp in init_names]
        if inits:
            nodename = node.name if node.name else f"Div_unamed_at_idx_{len(mapping)}"
            mapping[nodename] = inits
            for i in inits:
                div_inits.add(i)
    return div_inits, mapping


def update_elem_types(model, name_to_elemtype):
    for vi in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if vi.name in name_to_elemtype and vi.type and vi.type.tensor_type:
            vi.type.tensor_type.elem_type = name_to_elemtype[vi.name]


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def main(dirpath, bak_dir=None, backup=True, dry_run=False, verbose=False):
    files = [f for f in os.listdir(dirpath) if f.endswith(".onnx")]
    if not files:
        print("No .onnx files found in", dirpath)
        return

    if bak_dir is None:
        bak_dir = os.path.join(os.path.dirname(os.path.abspath(dirpath)), "onnx_float_bak")
    if backup and not dry_run:
        ensure_dir(bak_dir)
        if verbose:
            print(f"Backup directory: {bak_dir}")

    for fname in sorted(files):
        path = os.path.join(dirpath, fname)
        if verbose:
            print(f"\n--- Processing {path} ---")
        model = onnx.load(path)
        init_map = {init.name: init for init in model.graph.initializer}

        bias_inits, mapping = detect_bias_add_initializers_strict(model)
        div_inits, div_mapping = detect_div_initializers(model)

        if verbose:
            print(f"  Detected {len(bias_inits)} initializer(s) from strict Add-conv substring matches (will be INT16).")
            if mapping:
                print("  Mappings (Add node -> matched conv node(s) and its initializer inputs):")
                for add_name, matches in mapping.items():
                    for conv_name, inits in matches:
                        print(f"    Add '{add_name}' matched conv '{conv_name}' -> inits: {inits}")

            print(f"  Detected {len(div_inits)} initializer(s) referenced by Div nodes (will be INT16).")
            if div_mapping:
                print("  Mappings (Div node -> initializer inputs):")
                for div_name, inits in div_mapping.items():
                    print(f"    Div '{div_name}' -> inits: {inits}")

        conversion_plan = []
        for init in model.graph.initializer:
            name = init.name
            if name in bias_inits or name in div_inits:
                conversion_plan.append((name, "INT16"))
            else:
                conversion_plan.append((name, "INT8"))

        if dry_run:
            if verbose:
                n8 = sum(1 for _, t in conversion_plan if t == "INT8")
                n16 = sum(1 for _, t in conversion_plan if t == "INT16")
                print(f"  Dry-run plan: total initializers={len(conversion_plan)} INT8={n8} INT16={n16}")
            continue

        if backup:
            dest = os.path.join(bak_dir, fname)
            if not os.path.exists(dest):
                try:
                    shutil.copy2(path, dest)
                    if verbose:
                        print(f"  Original (float) copied to backup: {dest}")
                except Exception as e:
                    print(f"  Warning: failed to copy original to backup folder: {e}")
            else:
                if verbose:
                    print(f"  Backup already exists, skipping copy: {dest}")

        new_init_map = {}
        converted_summary = []
        for name, tag in conversion_plan:
            init = init_map[name]
            try:
                if tag == "INT16":
                    new_tp = convert_tensorproto(init, np.int16)
                else:
                    new_tp = convert_tensorproto(init, np.int8)
                new_tp.name = name
                new_init_map[name] = new_tp
                converted_summary.append((name, tag))
            except Exception as e:
                print(f"  Warning: failed convert initializer '{name}': {e}")
                new_init_map[name] = init
                converted_summary.append((name, "UNCHANGED"))

        new_inits = [new_init_map[init.name] for init in model.graph.initializer]
        del model.graph.initializer[:]
        model.graph.initializer.extend(new_inits)

        name_to_type = {n: (INT16 if t == "INT16" else INT8) for n, t in converted_summary if t != "UNCHANGED"}

        all_tensor_names = set()
        all_tensor_names.update([inp.name for inp in model.graph.input])
        all_tensor_names.update([out.name for out in model.graph.output])
        all_tensor_names.update([vi.name for vi in model.graph.value_info])
        all_tensor_names.update([init.name for init in model.graph.initializer])

        for node in model.graph.node:
            for n in list(node.input) + list(node.output):
                if n:
                    all_tensor_names.add(n)

        for n in all_tensor_names:
            if n not in name_to_type:
                name_to_type[n] = INT8

        update_elem_types(model, name_to_type)

        existing_vi_names = {vi.name for vi in model.graph.value_info}
        existing_vi_names.update({inp.name for inp in model.graph.input})
        existing_vi_names.update({out.name for out in model.graph.output})

        to_add_vi = []
        for n in all_tensor_names:
            if n not in existing_vi_names:
                shape = None
                if n in init_map or n in new_init_map:
                    tp = new_init_map.get(n, init_map.get(n))
                    try:
                        arr = numpy_helper.to_array(tp)
                        shape = list(arr.shape)
                    except Exception:
                        shape = []

                elem_type = name_to_type.get(n, INT8)
                dims = shape if shape is not None else []

                try:
                    vi = helper.make_tensor_value_info(n, elem_type, dims)
                    to_add_vi.append(vi)
                except Exception as e:
                    try:
                        vi = helper.make_tensor_value_info(n, elem_type, [])
                        to_add_vi.append(vi)
                    except Exception:
                        if verbose:
                            print(f"  Warning: failed to create value_info for '{n}': {e}")

        if to_add_vi:
            if verbose:
                print(f"  Adding {len(to_add_vi)} missing value_info entries (elem_type=INT8 by default).")
            model.graph.value_info.extend(to_add_vi)

        int16_candidates = set(bias_inits) | set(div_inits)

        for node in model.graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.HasField("t"):
                        tname = attr.t.name if attr.t.name else None
                        try:
                            if tname and tname in int16_candidates:
                                new_tp = convert_tensorproto(attr.t, np.int16)
                            else:
                                new_tp = convert_tensorproto(attr.t, np.int8)
                            if tname:
                                new_tp.name = tname
                            attr.t.CopyFrom(new_tp)
                        except Exception as e:
                            if verbose:
                                print(f"    Warning converting Constant.attr.t in node '{node.name or '[no-name]'}': {e}")

        try:
            onnx.checker.check_model(model)
        except Exception as e:
            if verbose:
                print(f"  Warning: onnx.checker failed for {fname}: {e}  (still saving file)")

        try:
            onnx.save(model, path)
            if verbose:
                print(f"  Saved converted model to {path}")
        except Exception as e:
            print(f"  Error: failed to save converted model {path}: {e}")
            continue

        if verbose:
            n8 = sum(1 for _, t in converted_summary if t == "INT8")
            n16 = sum(1 for _, t in converted_summary if t == "INT16")
            nunch = sum(1 for _, t in converted_summary if t == "UNCHANGED")

            print(f"  Converted initializers: total={len(converted_summary)} INT8={n8} INT16={n16} UNCHANGED={nunch}")

            if n16 > 0:
                print("  INT16 initializers (bias candidates and Div inputs):")
                for n, t in converted_summary:
                    if t == "INT16":
                        print("    ", n)

    print("\nDone.")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(
        description="Convert slice initializers to INT8/INT16 using strict substring rule; backup original floats to separate folder."
    )

    p.add_argument("--onnx_out_dir", required=True, help="Directory containing .onnx slice files")
    p.add_argument("--bak_dir", default=None, help="Directory to store original float .onnx files (default: sibling onnx_float_bak)")
    p.add_argument("--no-backup", action="store_true", help="Do not create float backup copies")
    p.add_argument("--dry_run", action="store_true", help="Only print planned conversions, do not write files")
    p.add_argument("--verbose", action="store_true", help="Print detailed logs")

    args = p.parse_args()

    main(
        args.onnx_out_dir,
        bak_dir=args.bak_dir,
        backup=not args.no_backup,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )