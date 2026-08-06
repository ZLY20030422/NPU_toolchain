#!/usr/bin/env python3
"""
extract_model_info.py — 从 ONNX 模型文件中提取静态图信息

功能：
  - 提取模型的输入/输出 Shape、Scale 等信息
  - 支持命令行调用和模块导入
  
用法 (命令行):
  python3 tools/extract_model_info.py <onnx_model_path>
  python3 tools/extract_model_info.py /path/to/ad01.onnx
  
用法 (模块):
  from tools.extract_model_info import extract_model_info
  info = extract_model_info('ad01.onnx')
  print(info['inputs'])
  print(info['outputs'])
"""

import onnx
import sys
import json
from pathlib import Path


def extract_model_info(model_path):
    """
    从 ONNX 模型中提取输入、输出及量化参数信息。
    
    返回结构:
    {
      'inputs': [
        {
          'name': str,
          'shape': list,
          'dtype': str,
          'scale': float or None,
          'zero_point': int or None
        },
        ...
      ],
      'outputs': [...同上...],
      'opset_version': int,
      'model_file': str
    }
    """
    try:
        model = onnx.load(str(model_path))
    except Exception as e:
        print(f"[ERROR] Failed to load ONNX model: {e}", file=sys.stderr)
        return None
    
    graph = model.graph
    
    def tensor_to_dict(tensor):
        """将 ONNX tensor 转换为字典。"""
        item = {
            'name': tensor.name,
            'dtype': None,
            'shape': [],
            'scale': None,
            'zero_point': None,
        }
        
        # 提取形状
        if tensor.type.HasField('tensor_type'):
            tt = tensor.type.tensor_type
            # dtype
            if hasattr(tt, 'elem_type'):
                item['dtype'] = onnx.TensorProto.DataType.Name(tt.elem_type)
            # shape
            dims = []
            for dim in tt.shape.dim:
                if dim.dim_value > 0:
                    dims.append(dim.dim_value)
                elif dim.dim_param:
                    dims.append(dim.dim_param)
                else:
                    dims.append("?")
            item['shape'] = dims
            
            # 量化参数 (如果存在，只在支持的 ONNX 版本中尝试)
            try:
                if hasattr(tt, 'quantization_params') and tt.HasField('quantization_params'):
                    qp = tt.quantization_params
                    item['scale'] = float(qp.scale) if qp.scale else None
                    item['zero_point'] = int(qp.zero_point) if qp.zero_point else None
            except (AttributeError, ValueError):
                # quantization_params 不存在或不支持，忽略
                pass
        
        return item
    
    info = {
        'model_file': str(model_path),
        'opset_version': model.opset_import[0].version if model.opset_import else None,
        'inputs': [],
        'outputs': [],
    }
    
    for inp in graph.input:
        info['inputs'].append(tensor_to_dict(inp))
    
    for out in graph.output:
        info['outputs'].append(tensor_to_dict(out))
    
    return info


def print_info(info):
    """格式化输出模型信息。"""
    if not info:
        return
    
    print("=" * 70)
    print(f"Model: {info['model_file']}")
    print(f"Opset Version: {info['opset_version']}")
    print("=" * 70)
    
    print("\n[INPUTS]")
    for inp in info['inputs']:
        print(f"  Name: {inp['name']}")
        print(f"  Shape: {inp['shape']}")
        print(f"  DType: {inp['dtype']}")
        if inp['scale'] is not None:
            print(f"  Scale: {inp['scale']}")
            print(f"  Zero Point: {inp['zero_point']}")
        print()
    
    print("\n[OUTPUTS]")
    for out in info['outputs']:
        print(f"  Name: {out['name']}")
        print(f"  Shape: {out['shape']}")
        print(f"  DType: {out['dtype']}")
        if out['scale'] is not None:
            print(f"  Scale: {out['scale']}")
            print(f"  Zero Point: {out['zero_point']}")
        print()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <onnx_model_path>", file=sys.stderr)
        print(f"Example: {sys.argv[0]} /path/to/model.onnx", file=sys.stderr)
        sys.exit(1)
    
    model_path = sys.argv[1]
    
    info = extract_model_info(model_path)
    if info:
        print_info(info)
        # 也输出 JSON 格式供程序化使用
        print("\n[JSON Format]")
        print(json.dumps(info, indent=2))
    else:
        sys.exit(1)
