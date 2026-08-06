#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
代码生成分析器模块
包含 DAGAnalyzer 和 SliceAnalyzer 类
"""

import json
from typing import List, Dict, Optional

# 尝试导入tomllib (Python 3.11+) 或 toml
# 同时记录该库是否需要 binary mode，避免在 _load_toml 中用异常做分支判断
try:
    import tomllib
    _TOML_BINARY_MODE = True   # Python 3.11+ 内置库，load() 只接受 binary mode
except ImportError:
    try:
        import toml as tomllib
        _TOML_BINARY_MODE = False  # 第三方 toml 库，load() 接受 text mode
    except ImportError:
        tomllib = None
        _TOML_BINARY_MODE = False


class DAGAnalyzer:
    """DAG分析器 - 解析act_order.toml构建执行依赖图"""
    
    def __init__(self, act_order_file: str):
        self.act_order_file = act_order_file
        self.act_order: List[str] = []
        self.act_inputs: Dict[str, List[str]] = {}
        self.dag_nodes: List[Dict] = []
        
    def _load_toml(self) -> Dict:
        """加载TOML文件"""
        if tomllib is None:
            raise ImportError("需要 tomllib (Python 3.11+) 或 toml 库来解析TOML文件")

        # 在模块导入时已通过 _TOML_BINARY_MODE 区分两个库的调用方式，
        # 避免用 try/except TypeError 做分支判断（会掩盖文件内容本身的解析错误）
        if _TOML_BINARY_MODE:
            with open(self.act_order_file, 'rb') as f:
                return tomllib.load(f)
        else:
            with open(self.act_order_file, 'r', encoding='utf-8') as f:
                return tomllib.load(f)
    
    def _normalize_name(self, name: str) -> str:
        """将act名称标准化 (act1.onnx -> act1 或 main_act1)"""
        # 移除.onnx后缀
        name = name.replace('.onnx', '')
        return name
    
    def analyze(self) -> Dict:
        """分析act_order.toml文件，构建DAG执行图。
        兼容两套 key 命名：
          - act_order / act_inputs  (旧格式，act_inputs 是依赖 dict)
          - slice_order / slice_dependency (新格式)
          - slice_inputs 在新格式中是外部输入张量列表，不是依赖 dict
        优先使用 act_order，若不存在则回落到 slice_order。
        """
        data = self._load_toml()

        self.act_order = data.get('act_order') or data.get('slice_order', [])

        # 依赖 dict: slice_dependency（新格式）或 act_inputs（旧格式，要求是 dict）
        _dep = data.get('slice_dependency')
        if _dep is None:
            _ai = data.get('act_inputs', {})
            _dep = _ai if isinstance(_ai, dict) else {}
        self.act_inputs = _dep

        # 外部输入张量名集合（slice_inputs 在新格式中是 list）
        _si = data.get('slice_inputs', [])
        external_inputs: set = set(_si) if isinstance(_si, list) else set()

        # slice_order 集合，用于区分 "slice 依赖" 和 "外部张量依赖"
        slice_order_set = set(self.act_order)

        # 构建DAG节点列表
        for i, act_name in enumerate(self.act_order):
            normalized_name = self._normalize_name(act_name)
            all_deps = self.act_inputs.get(act_name, [])

            # 只保留 slice 级别的依赖（过滤外部输入张量）
            slice_deps = [dep for dep in all_deps if dep in slice_order_set]
            normalized_inputs = [self._normalize_name(dep) for dep in slice_deps]

            # is_entry：没有 slice 级前驱（所有依赖均为外部张量）
            is_entry = len(slice_deps) == 0
            is_merge = len(slice_deps) > 1

            # 入口节点：函数参数个数取外部输入数（至少 1）
            if is_entry:
                ext_deps = [dep for dep in all_deps if dep in external_inputs]
                num_inputs = max(len(ext_deps), 1)
            else:
                ext_deps = []
                num_inputs = len(normalized_inputs)

            # 查找后继节点
            successors = []
            for other_act, other_inputs in self.act_inputs.items():
                # 只考虑 act_order 中真实存在的节点，
                # 过滤掉 TOML section 内混入的非节点 key（如 slice_outputs）
                if other_act not in self.act_order:
                    continue
                if act_name in other_inputs:
                    successors.append(self._normalize_name(other_act))
            
            node = {
                'index': i,
                'original_name': act_name,
                'slice_name': normalized_name,
                'function_name': normalized_name,
                'inputs': normalized_inputs,
                'successors': successors,
                'is_entry': is_entry,
                'is_merge': is_merge,
                'num_inputs': num_inputs,  # 使用计算好的num_inputs
                'num_outputs': 1,  # 默认单输出
                'external_inputs': ext_deps,
                'is_exit': len(successors) == 0
            }
            self.dag_nodes.append(node)

        entry_nodes = [n for n in self.dag_nodes if n['is_entry']]
        exit_nodes  = [n for n in self.dag_nodes if n['is_exit']]
        if len(entry_nodes) == 0:
            raise ValueError("DAG 没有入口节点，请检查 slice_dependency 配置")
        if len(exit_nodes) == 0:
            raise ValueError("DAG 没有出口节点，请检查 slice_dependency 配置")

        return {
            'act_order': self.act_order,
            'act_inputs': self.act_inputs,
            'dag_nodes': self.dag_nodes,
            'num_nodes': len(self.dag_nodes)
        }
    
    def get_execution_order(self) -> List[Dict]:
        """获取按拓扑排序的执行顺序"""
        return self.dag_nodes
    
    def get_entry_node(self) -> Optional[Dict]:
        """获取入口节点"""
        for node in self.dag_nodes:
            if node['is_entry']:
                return node
        return None
    
    def get_exit_node(self) -> Optional[Dict]:
        """获取出口节点"""
        for node in self.dag_nodes:
            if node['is_exit']:
                return node
        return None
    
    def print_dag_info(self):
        """打印DAG信息"""
        print(f"\n=== DAG 执行图分析 ===")
        print(f"总节点数: {len(self.dag_nodes)}")
        print(f"\n节点执行顺序:")
        for node in self.dag_nodes:
            node_type = []
            if node['is_entry']:
                node_type.append("ENTRY")
            if node['is_merge']:
                node_type.append("MERGE")
            if node['is_exit']:
                node_type.append("EXIT")
            
            type_str = f" [{', '.join(node_type)}]" if node_type else ""
            inputs_str = f" <- [{', '.join(node['inputs'])}]" if node['inputs'] else " <- [INPUT]"
            successors_str = f" -> [{', '.join(node['successors'])}]" if node['successors'] else " -> [OUTPUT]"
            
            print(f"  {node['slice_name']}{type_str}{inputs_str}{successors_str}")


class SliceAnalyzer:
    """单个Slice的分析器"""
    def __init__(self, slice_name: str, graph_io_file_path: str):
        self.slice_name = slice_name
        self.graph_io_file_path = graph_io_file_path
        self.function_name = ""
        self.inputs = []
        self.outputs = []
        
    def _calculate_size(self, shape: List[int]) -> int:
        """计算张量的总元素数。空 shape 代表标量，返回 1。"""
        size = 1
        for dim in shape:
            size *= dim
        return size

    def _align_dimension(self, dim: int, alignment: int = 16) -> int:
        """将单个维度按指定对齐值对齐（向上对齐）"""
        return ((dim + alignment - 1) // alignment) * alignment

    def _get_aligned_shape(self, shape: List[int], alignment: int = 16) -> List[int]:
        """返回对齐后的 shape（最后一个维度向上对齐）。
        内部以 list 处理，支持 list 或 tuple 输入。
        """
        if not shape:
            return []
        aligned = list(shape)  # 防御 tuple 输入：tuple 不支持下标赋值
        aligned[-1] = self._align_dimension(aligned[-1], alignment)
        return aligned

    def _calculate_aligned_size(self, shape: List[int], alignment: int = 16) -> int:
        """计算对齐后的张量总元素数。空 shape 代表标量，返回 1（与 _calculate_size 保持一致）。"""
        aligned = self._get_aligned_shape(shape, alignment)
        if not aligned:
            return 1  # 标量张量：与 _calculate_size([]) 保持一致
        size = 1
        for dim in aligned:
            size *= dim
        return size
        
    def analyze(self):
        """分析graph_io.json文件"""
        with open(self.graph_io_file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 解析函数名
        function_name = data.get('function', self.slice_name)

        # 解析输入信息 —— 使用局部变量构建，避免重复调用时向实例列表追加
        inputs = []
        for input_info in data.get('inputs', []):
            name = input_info.get('name', '')
            shape = input_info.get('shape', [])
            aligned_shape = self._get_aligned_shape(shape)
            inputs.append({
                'name': name,
                'shape': tuple(shape),
                'aligned_shape': tuple(aligned_shape),
                'size': self._calculate_size(shape),
                'aligned_size': self._calculate_aligned_size(shape, 16),
                'alignment': 16
            })

        # 解析输出信息
        outputs = []
        for output_info in data.get('outputs', []):
            name = output_info.get('name', '')
            shape = output_info.get('shape', [])
            aligned_shape = self._get_aligned_shape(shape)
            outputs.append({
                'name': name,
                'shape': tuple(shape),
                'aligned_shape': tuple(aligned_shape),
                'size': self._calculate_size(shape),
                'aligned_size': self._calculate_aligned_size(shape, 16),
                'alignment': 16
            })

        # 全部解析成功后再统一赋值给实例变量，避免异常中断时产生半更新状态
        self.function_name = function_name
        self.inputs = inputs
        self.outputs = outputs

        return {
            'slice_name': self.slice_name,
            'function_name': self.function_name,
            'inputs': self.inputs,
            'outputs': self.outputs,
            'num_inputs': len(self.inputs),
            'num_outputs': len(self.outputs)
        }