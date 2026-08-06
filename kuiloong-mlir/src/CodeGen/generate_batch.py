#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从多个slice的graph_io.json分析生成批处理版本的代码和链接脚本
支持乒乓缓冲区和DMA加载优化
支持基于act_order.toml的DAG分支结构

使用Jinja2模板引擎进行代码生成

生成文件：
- kuiloong.hpp: 头文件，包含所有slice函数声明
- main_graph.cpp: 主图推理函数，实现乒乓计算（支持DAG分支）
- main.cpp: 主程序入口
- model_inference.lds: 链接脚本，支持双覆盖运行
"""

import argparse
import sys
from pathlib import Path

# 导入分离的模块
from analyzer import DAGAnalyzer, SliceAnalyzer
from generator import DAGBatchCodeGenerator


def _normalize_slice_name(function_name: str, fallback_name: str) -> str:
    """Return the DAG node name used for generated variables and edges."""
    name = function_name or fallback_name
    if name.startswith("main_"):
        name = name[len("main_"):]
    if name.endswith("_graph_io"):
        name = name[:-len("_graph_io")]
    return name


def _linear_slices_to_dag_info(slices_info):
    """Adapt a linear slice list to the DAGBatchCodeGenerator input format."""
    dag_nodes = []
    slice_names = [
        _normalize_slice_name(info.get('function_name', ''), info.get('slice_name', ''))
        for info in slices_info
    ]

    for i, info in enumerate(slices_info):
        slice_name = slice_names[i]
        predecessors = [] if i == 0 else [slice_names[i - 1]]
        successors = [] if i == len(slices_info) - 1 else [slice_names[i + 1]]

        dag_nodes.append({
            'index': i,
            'original_name': info.get('slice_name', slice_name),
            'slice_name': slice_name,
            'function_name': info.get('function_name', slice_name),
            'io': {
                'function': info.get('function_name', slice_name),
                'inputs': info.get('inputs', []),
                'outputs': info.get('outputs', []),
            },
            'inputs': predecessors,
            'successors': successors,
            'is_entry': i == 0,
            'is_merge': False,
            'num_inputs': info.get('num_inputs', 1),
            'num_outputs': info.get('num_outputs', 1),
            'is_exit': i == len(slices_info) - 1,
        })

    return {
        'act_order': slice_names,
        'act_inputs': {
            slice_names[i]: ([] if i == 0 else [slice_names[i - 1]])
            for i in range(len(slice_names))
        },
        'dag_nodes': dag_nodes,
        'num_nodes': len(dag_nodes),
    }


def code_gen_dag(args: argparse.Namespace):
    """基于act_order.toml的DAG代码生成"""
    
    # 检查act_order.toml文件
    act_order_file = Path(args.act_order)
    if not act_order_file.exists():
        print(f"错误: 文件不存在 {act_order_file}")
        return
    
    print(f"分析 DAG 文件: {act_order_file}")
    
    # 分析DAG
    try:
        analyzer = DAGAnalyzer(str(act_order_file))
        dag_info = analyzer.analyze()
        analyzer.print_dag_info()
    except Exception as e:
        print(f"错误: 分析DAG失败 - {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 生成代码
    source_dir = Path(args.slice_dir) if args.slice_dir else act_order_file.parent
    if not any(source_dir.glob("*_graph_io.json")):
        inferred = act_order_file.parent.parent.parent / "test" / act_order_file.parent.name
        if inferred.exists():
            source_dir = inferred

    print(f"\n生成DAG批处理代码到 {args.output_dir}...")
    generator = DAGBatchCodeGenerator(dag_info, args.output_dir, str(source_dir))

    try:
        generator.generate_hpp_file()
        generator.generate_main_graph_cpp_file()
        generator.generate_main_cpp_file()
        generator.generate_lds_file()
    except (ValueError, OSError) as e:
        print(f"错误: 代码生成失败 - {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n✓ DAG批处理代码生成完成!")
    print(f"\n生成的文件:")
    print(f"  - {args.output_dir}/kuiloong.hpp")
    print(f"  - {args.output_dir}/main_graph.cpp")
    print(f"  - {args.output_dir}/main.cpp")
    print(f"  - {args.output_dir}/model_inference.lds")
    print(f"\nDAG包含 {len(dag_info['dag_nodes'])} 个节点")


def code_gen_onnx(args: argparse.Namespace):
    """基于graph_io.json的线性模式代码生成"""

    # 查找所有slice的graph_io.json文件
    slice_dir = Path(args.slice_dir)
    if not slice_dir.exists():
        print(f"错误: 目录不存在 {slice_dir}")
        return
    
    # 查找所有匹配的graph_io.json文件
    graph_io_files = sorted(slice_dir.glob(args.slice_pattern))
    
    if not graph_io_files:
        print(f"错误: 在 {slice_dir} 中找不到匹配 {args.slice_pattern} 的文件")
        return
    
    print(f"找到 {len(graph_io_files)} 个slice文件:")
    for f in graph_io_files:
        print(f"  - {f.name}")
    
    # 分析每个slice
    slices_info = []
    for graph_io_file in graph_io_files:
        # 从文件名提取slice名称 (如 slice1.json -> slice1)
        slice_name = graph_io_file.stem
        
        print(f"\n分析 {slice_name}...")
        try:
            analyzer = SliceAnalyzer(slice_name, str(graph_io_file))
            analysis_result = analyzer.analyze()
            slices_info.append(analysis_result)
            
            print(f"  函数名: {analysis_result['function_name']}")
            print(f"  输入数量: {analysis_result['num_inputs']}")
            print(f"  输出数量: {analysis_result['num_outputs']}")
            
        except Exception as e:
            print(f"  错误: {e}")
            import traceback
            traceback.print_exc()
            return
    
    if not slices_info:
        print("错误: 没有成功分析任何slice")
        return
    
    # 生成代码：线性 slice 也转换为链式 DAG，统一走 DAGBatchCodeGenerator。
    print(f"\n生成链式DAG批处理代码到 {args.output_dir}...")
    dag_info = _linear_slices_to_dag_info(slices_info)
    generator = DAGBatchCodeGenerator(dag_info, args.output_dir, str(slice_dir))

    try:
        generator.generate_hpp_file()
        generator.generate_main_graph_cpp_file()
        generator.generate_main_cpp_file()
        generator.generate_lds_file()
    except (ValueError, OSError) as e:
        print(f"错误: 代码生成失败 - {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\n✓ 链式DAG批处理代码生成完成!")
    print(f"\n生成的文件:")
    print(f"  - {args.output_dir}/kuiloong.hpp")
    print(f"  - {args.output_dir}/main_graph.cpp")
    print(f"  - {args.output_dir}/main.cpp")
    print(f"  - {args.output_dir}/model_inference.lds")
    print(f"\n包含 {len(slices_info)} 个slice的乒乓计算优化:")
    for slice_info in slices_info:
        print(f"  - {slice_info['slice_name']} ({slice_info['function_name']})")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="批处理版本的GraphIO分析与代码生成",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 基于graph_io.json的线性模式
  python generate_batch.py -s ./slices -o ./output

  # 基于act_order.toml的DAG分支模式
  python generate_batch.py --dag -a ./act_order.toml -o ./output
"""
    )
    
    # 模式选择
    parser.add_argument("--dag", action="store_true", help="启用DAG模式，基于act_order.toml生成分支结构代码")
    
    # DAG模式参数
    parser.add_argument("-a", "--act-order", help="act_order.toml文件路径 (DAG模式必需)")
    
    # 线性模式参数
    parser.add_argument("-s", "--slice-dir", help="包含多个slice的graph_io.json文件的目录 (线性模式)")
    parser.add_argument("-p", "--slice-pattern", default="slice*.json", help="slice文件名模式 (默认: slice*.json)")
    
    # 通用参数
    parser.add_argument("-o", "--output-dir", default="test/batch", help="输出目录 (默认: test/batch)")
    
    args = parser.parse_args()

    # 根据模式选择生成方式
    if args.dag:
        if not args.act_order:
            print("错误: DAG模式需要指定 --act-order 参数")
            parser.print_help()
            return
        code_gen_dag(args)
    else:
        # Deprecated: batch 构建已统一通过 compile_batch.sh 走 DAG/toml；这里仅保留旧的手动线性 CLI 兼容。
        if not args.slice_dir:
            print("错误: 线性模式需要指定 --slice_dir 参数")
            parser.print_help()
            return
        code_gen_onnx(args)


if __name__ == "__main__":
    main()
