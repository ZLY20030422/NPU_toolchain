import sys
from onnx_tool import Model

model_name = sys.argv[1]  # 获取命令行参数中的模型文件名

# 加载模型
model = Model(model_name)

# 形状推断和性能分析
model.graph.shape_infer()
model.graph.profile()

# 方法1: 获取总计算量
if isinstance(model.graph.macs, list):
    total_macs = sum(model.graph.macs)
else:
    total_macs = model.graph.macs

print(f"Total MACs: {total_macs / 1e6:.2f} M")
print(f"Total GMACs: {total_macs / 1e9:.2f} G")
print(f"Total FLOPs: {total_macs * 2 / 1e9:.2f} G (MACs * 2)")

# 方法2: 使用内置方法获取总计算量
try:
    total_ops = model.graph.get_compute_cost()
    print(f"\nTotal compute cost: {total_ops}")
except:
    pass

# 打印每层详细信息
print("\n=== Per-layer statistics ===")
model.graph.print_node_map()

# 或者获取更详细的统计
print("\n=== Summary ===")
print(f"Total parameters: {model.graph.macs}")