import numpy as np
import onnx
from onnx import checker, numpy_helper, shape_inference


def apply_npu_weight_padding(model_path, output_path, align=16):
    if align <= 0:
        raise ValueError("align must be a positive integer")

    model = onnx.load(model_path)
    graph = model.graph
    affected_last_dims = {}

    def aligned(n):
        return ((n + align - 1) // align) * align

    def align_last_dim(value_info, label, record=False, only_if_affected=False):
        dims = value_info.type.tensor_type.shape.dim
        if not dims:
            return False

        last_dim = dims[-1]
        if last_dim.dim_param or last_dim.dim_value <= 0:
            return False

        orig = last_dim.dim_value
        new = aligned(orig)
        if new == orig:
            return False
        if only_if_affected and orig not in affected_last_dims:
            return False

        last_dim.dim_value = new
        if record:
            affected_last_dims[orig] = new
        print(f"{label} {value_info.name}: last dim {orig} -> {new} (pad {new - orig})")
        return True

    initializer_names = {init.name for init in graph.initializer}

    # 1. Align only the last axis of real graph inputs.
    for inp in graph.input:
        if inp.name in initializer_names:
            continue
        align_last_dim(inp, "input", record=True)

    # 2. Pad only the last axis of 2D+ initializers. Keep 1D bias unchanged.
    new_initializers = []
    for init in graph.initializer:
        w = numpy_helper.to_array(init)

        if w.ndim < 2:
            new_initializers.append(init)
            continue

        last_dim = w.shape[-1]
        new_last_dim = aligned(last_dim)
        pad_last_dim = new_last_dim - last_dim

        if pad_last_dim > 0:
            pad_config = [(0, 0)] * w.ndim
            pad_config[-1] = (0, pad_last_dim)
            w_padded = np.pad(w, pad_config, mode="constant", constant_values=0)
            affected_last_dims[last_dim] = new_last_dim
            print(f"initializer {init.name}: {w.shape} -> {w_padded.shape}")
            new_init = numpy_helper.from_array(
                w_padded.astype(w.dtype, copy=False), name=init.name
            )
            new_init.doc_string = init.doc_string
            new_initializers.append(new_init)
        else:
            new_initializers.append(init)

    del graph.initializer[:]
    graph.initializer.extend(new_initializers)

    # 3. Sync graph outputs only when their last dim was actually affected above.
    for out in graph.output:
        align_last_dim(out, "output", only_if_affected=True)

    # 4. Re-infer intermediate value_info and validate the model.
    model = shape_inference.infer_shapes(model)
    checker.check_model(model)

    onnx.save(model, output_path)
    print(f"\nSaved aligned model to {output_path}")


if __name__ == "__main__":
    apply_npu_weight_padding(
        "models/mlperf/active_model.onnx",
        "models/mlperf/active_model_aligned.onnx",
        align=16,
    )
