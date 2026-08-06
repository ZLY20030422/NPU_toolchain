import onnxruntime as ort
import numpy as np
import onnx
import argparse
from pathlib import Path

class OnnxReferenceGenerator:
    def __init__(self, onnx_model_path):
        self.session = ort.InferenceSession(onnx_model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        
    def generate_test_vectors(self, test_inputs, output_dir, save_as_int=False):
        """生成测试向量和参考输出
        
        Args:
            test_inputs: 测试输入数据列表
            output_dir: 输出目录
            save_as_int: 是否将输入保存为整数格式
        """
        for idx, input_data in enumerate(test_inputs):
            # ONNX推理
            onnx_output = self.session.run(
                [self.output_name], 
                {self.input_name: input_data}
            )[0]
            
            # 保存输入和输出为二进制文件
            input_data.tofile(f"{output_dir}/input_{idx}.bin")
            onnx_output.tofile(f"{output_dir}/ref_output_{idx}.bin")
            
            # 同时保存为文本格式便于查看
            if save_as_int:
                # 保存为整数格式
                np.savetxt(f"{output_dir}/input_{idx}.txt", 
                          input_data.flatten().astype(int), fmt='%d')
            else:
                np.savetxt(f"{output_dir}/input_{idx}.txt", 
                          input_data.flatten(), fmt='%.6f')
            
            np.savetxt(f"{output_dir}/ref_output_{idx}.txt", 
                      onnx_output.flatten(), fmt='%.6f')
            
        print(f"Generated {len(test_inputs)} test vectors")

class SimulationResultValidator:
    def __init__(self, tolerance=1e-5):
        self.tolerance = tolerance
        
    def compare_outputs(self, ref_output_path, sim_output_path):
        """对比参考输出和仿真输出"""
        ref_output = np.fromfile(ref_output_path, dtype=np.float32)
        sim_output = np.fromfile(sim_output_path, dtype=np.float32)
        
        if ref_output.shape != sim_output.shape:
            print(f"Shape mismatch: ref={ref_output.shape}, sim={sim_output.shape}")
            return False
            
        # 计算各种误差指标
        abs_diff = np.abs(ref_output - sim_output)
        rel_diff = abs_diff / (np.abs(ref_output) + 1e-10)
        
        max_abs_error = np.max(abs_diff)
        mean_abs_error = np.mean(abs_diff)
        max_rel_error = np.max(rel_diff)
        
        print(f"Max absolute error: {max_abs_error}")
        print(f"Mean absolute error: {mean_abs_error}")
        print(f"Max relative error: {max_rel_error*100:.2f}%")
        
        # 检查是否通过
        passed = max_abs_error < self.tolerance
        
        if not passed:
            # 找出误差最大的位置
            max_idx = np.argmax(abs_diff)
            print(f"\nLargest error at index {max_idx}:")
            print(f"  Reference: {ref_output[max_idx]}")
            print(f"  Simulation: {sim_output[max_idx]}")
            print(f"  Difference: {abs_diff[max_idx]}")
            
        return passed


def _elem_type_to_dtype(elem_type):
    """Map ONNX tensor elem_type to numpy dtype."""
    mapping = {
        1: np.float32,
        2: np.uint8,
        3: np.int8,
        4: np.uint16,
        5: np.int16,
        6: np.int32,
        7: np.int64,
        10: np.float16,
        11: np.double,
        12: np.uint32,
        13: np.uint64,
    }
    return mapping.get(elem_type, None)


def _generate_dummy_input(shape, dtype, seed=0, int_range=None, distribution="uniform"):
    """Create a deterministic dummy input for testing.
    
    Args:
        shape: Input shape
        dtype: Data type
        seed: Random seed
        int_range: Tuple (min, max) for integer range. If specified for floating types,
                   generates integer values in this range and casts to float.
        distribution: Distribution type - 'uniform' or 'normal'/'gaussian'
    """
    rng = np.random.default_rng(seed)
    
    if np.issubdtype(dtype, np.floating):
        if int_range is not None:
            # 生成整数值但类型为浮点
            low, high = int_range
            if distribution.lower() in ('normal', 'gaussian'):
                mean = (low + high) / 2
                std = (high - low) / 6
                values = rng.normal(loc=mean, scale=std, size=shape)
                values = np.clip(values, low, high)
                values = np.rint(values)  # 确保为整数值
            else:  # uniform
                values = rng.integers(low=low, high=high + 1, size=shape)
            return values.astype(dtype)
        else:
            if distribution.lower() in ('normal', 'gaussian'):
                return rng.standard_normal(size=shape, dtype=dtype)
            else:  # uniform
                return rng.uniform(low=-1, high=1, size=shape).astype(dtype)
    
    if np.issubdtype(dtype, np.signedinteger):
        if int_range is not None:
            low, high = int_range
        else:
            info = np.iinfo(dtype)
            low, high = info.min // 4, info.max // 4
        
        if distribution.lower() in ('normal', 'gaussian'):
            mean = (low + high) / 2
            std = (high - low) / 6
            values = rng.normal(loc=mean, scale=std, size=shape)
            values = np.clip(values, low, high)
            return values.astype(dtype)
        else:  # uniform
            return rng.integers(low=low, high=high + 1, size=shape, dtype=dtype)
    
    if np.issubdtype(dtype, np.unsignedinteger):
        if int_range is not None:
            low, high = int_range
        else:
            info = np.iinfo(dtype)
            low, high = 0, info.max // 2
        
        if distribution.lower() in ('normal', 'gaussian'):
            mean = (low + high) / 2
            std = (high - low) / 6
            values = rng.normal(loc=mean, scale=std, size=shape)
            values = np.clip(values, low, high)
            return values.astype(dtype)
        else:  # uniform
            return rng.integers(low=low, high=high + 1, size=shape, dtype=dtype)
    
    raise ValueError(f"Unsupported dtype for dummy input: {dtype}")


def _load_input_shape_dtype(onnx_path):
    model = onnx.load(onnx_path)
    inp = model.graph.input[0]
    shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
    if any(dim == 0 for dim in shape):
        raise ValueError(f"Dynamic/zero dim in input shape: {shape}")
    elem_type = inp.type.tensor_type.elem_type
    dtype = _elem_type_to_dtype(elem_type)
    if dtype is None:
        raise ValueError(f"Unsupported ONNX elem_type: {elem_type}")
    return shape, dtype


def main():
    parser = argparse.ArgumentParser(description="Generate ONNX reference outputs for kuiloong slices.")
    parser.add_argument("--model-dir", default="model/onnx_output", help="Directory containing slice*.onnx")
    parser.add_argument("--output-dir", default="model/onnx_output/ref", help="Directory to save inputs/outputs")
    parser.add_argument("--seed", type=int, default=0, help="Seed for deterministic dummy inputs")
    parser.add_argument("--input-dtype", default=None, help="Override input dtype (e.g., int8, float32, uint8)")
    parser.add_argument("--int-min", type=int, default=None, help="Minimum integer value for inputs (e.g., -128). For float types, generates integer values in this range")
    parser.add_argument("--int-max", type=int, default=None, help="Maximum integer value for inputs (e.g., 127). For float types, generates integer values in this range")
    parser.add_argument("--distribution", default="uniform", choices=["uniform", "normal", "gaussian"], help="Distribution of generated values: uniform or normal/gaussian")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    onnx_files = sorted(model_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No ONNX files found in {model_dir}")

    # 准备数据类型和范围参数
    int_range = None
    if args.int_min is not None and args.int_max is not None:
        int_range = (args.int_min, args.int_max)
        print(f"Using custom integer value range: [{args.int_min}, {args.int_max}]")
    else:
        # 默认使用 int8 范围
        int_range = (-128, 127)
        print(f"Using default int8 value range: [-128, 127]")
    
    print(f"Distribution: {args.distribution}")

    for onnx_file in onnx_files:
        shape, dtype = _load_input_shape_dtype(onnx_file)
        
        # 如果指定了输入数据类型，覆盖从模型读取的类型
        # 但如果仅指定了范围而没有指定类型，保持原类型
        if args.input_dtype:
            dtype = np.dtype(args.input_dtype)
            print(f"Overriding input dtype to: {dtype}")
        
        test_input = _generate_dummy_input(shape, dtype, seed=args.seed, int_range=int_range, distribution=args.distribution)
        print(f"Generated input shape: {test_input.shape}, dtype: {test_input.dtype}, value range: [{test_input.min():.1f}, {test_input.max():.1f}]")
        model_out_dir = output_root / onnx_file.stem
        model_out_dir.mkdir(parents=True, exist_ok=True)

        gen = OnnxReferenceGenerator(str(onnx_file))
        # 保存为浮点文本，但数值仍为整数
        gen.generate_test_vectors([test_input], str(model_out_dir), save_as_int=False)
        print(f"[OK] Generated reference for {onnx_file.name} -> {model_out_dir}")


if __name__ == "__main__":
    main()
