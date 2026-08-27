"""
这段代码的主要功能是 分析内存分配和释放的日志文件
并生成内存分配趋势的可视化图表。
它从日志文件中提取内存分配和释放相关的信息，计算内存使用的变化趋势
并绘制内存分配的柱状图和趋势线。
"""

import re
import os
import argparse
import matplotlib.pyplot as plt

def read_file(file_path):
    try:
        with open(file_path, 'r') as file:
            return file.read()
    except FileNotFoundError:
        print(f"未找到 {file_path} 文件，请确保文件存在。")
        exit()
    except PermissionError:
        print(f"没有权限读取 {file_path} 文件，请检查文件权限。")
        exit()

def extract_matches(text):
    # 适配 First-Fit 分配器日志格式
    all_matches = []
    
    # 匹配 malloc: ff_malloc addr: 2001dc60, size: 896
    malloc_pattern = r'ff_malloc addr: (\w+), size: (\d+)'
    for match in re.finditer(malloc_pattern, text):
        addr = match.group(1)
        size = int(match.group(2))
        all_matches.append((match.start(), 'ff_malloc', addr, size))
    
    # 匹配 free: ff_free addr: 2001c0c0
    free_pattern = r'ff_free addr: (\w+)'
    for match in re.finditer(free_pattern, text):
        addr = match.group(1)
        all_matches.append((match.start(), 'ff_free', addr, 0))
    
    all_matches.sort(key=lambda x: x[0])
    return all_matches

def process_matches(all_matches):
    """
    统计实际内存使用量（字节）
    """
    memory_usage = [0]  # 内存使用量列表（字节）
    addr_size_map = {}  # 记录地址和对应的分配大小
    
    for item in all_matches:
        _, keyword, addr, size = item
        
        if keyword == 'ff_malloc':
            if addr not in addr_size_map:
                addr_size_map[addr] = size
                current_usage = memory_usage[-1] + size
                memory_usage.append(current_usage)
        elif keyword == 'ff_free':
            if addr in addr_size_map:
                freed_size = addr_size_map[addr]
                current_usage = memory_usage[-1] - freed_size
                memory_usage.append(current_usage)
                del addr_size_map[addr]
    
    return memory_usage

def process_matches_delta(all_matches):
    """
    统计每次内存分配/释放操作的变化量（字节）
    分配: +size, 释放: -size
    """
    delta_list = []
    addr_size_map = {}
    
    for item in all_matches:
        _, keyword, addr, size = item
        
        if keyword == 'ff_malloc':
            if addr not in addr_size_map:
                delta_list.append(size)  # 分配的字节数
                addr_size_map[addr] = size
        elif keyword == 'ff_free':
            if addr in addr_size_map:
                freed_size = addr_size_map[addr]
                delta_list.append(-freed_size)  # 释放的字节数（负数）
                del addr_size_map[addr]
    
    return delta_list

def plot_memory_allocation(malloc_size, filename):
    # 将内存使用量从字节转换为KB
    malloc_size_kb = [size / 1024 for size in malloc_size]
    x = range(len(malloc_size_kb))
    # 增大柱子宽度
    bar_width = 0.6
    # 增大图表的宽度
    plt.figure(figsize=(40, 10))
    bars = plt.bar(x, malloc_size_kb, width=bar_width, color='#FFB6C1', label='Memory Usage')
    plt.plot(x, malloc_size_kb, color='#D8BFD8', marker='o', label='Memory Trend')

    # 找出尖峰点
    peak_points = []
    valley_points = []
    for i in range(1, len(malloc_size_kb) - 1):
        if malloc_size_kb[i] > malloc_size_kb[i - 1] and malloc_size_kb[i] > malloc_size_kb[i + 1]:
            peak_points.append(i)
        elif malloc_size_kb[i] < malloc_size_kb[i - 1] and malloc_size_kb[i] < malloc_size_kb[i + 1]:
            valley_points.append(i)

    # 标注尖峰点
    for i in peak_points:
        height = malloc_size_kb[i]
        plt.text(i, height, f'{height:.2f} KB', ha='center', va='bottom', fontsize=10)

    # 标注谷底点
    for i in valley_points:
        height = malloc_size_kb[i]
        plt.text(i, height, f'{height:.2f} KB', ha='center', va='top', fontsize=10)

    plt.xlabel('Step (Operations)')
    plt.ylabel('Memory Usage (KB)')
    plt.title('Memory Allocation and Deallocation Trend')

    # 增大 x 轴标注的间隔距离，这里设置为每隔 5 个刻度显示一个
    interval = 5
    plt.xticks([i for i in x if i % interval == 0])

    # 设置 x 轴的显示范围，消除前后的空白
    plt.xlim(-bar_width / 2, len(x) - 1 + bar_width / 2)

    plt.legend()
    plt.grid(True)

    plt.savefig(filename)

def delta_groups_to_csv_files(delta_groups, out_dir="./tmp"):
	"""
	将多段 delta 列表各自转换为 CSV 文件 (t,delta)。
	每个段 t 从 0 开始递增。

	参数：
		delta_groups: List[List[int]] 或 List[List[float]]
		out_dir: 输出目录
	"""
	os.makedirs(out_dir, exist_ok=True)
	for idx, group in enumerate(delta_groups):
		lines = ["t,delta"]
		for t, val in enumerate(group):
			lines.append(f"{t},{val}")
		csv_text = "\n".join(lines)

		file_path = os.path.join(out_dir, f"seq_{idx}.csv")
		with open(file_path, "w") as f:
			f.write(csv_text)
		print(f"Saved: {file_path}")

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='分析内存分配和释放的日志文件，生成内存分配趋势的可视化图表。'
    )
    parser.add_argument(
        '-f', '--file-path',
        type=str,
        default='log/gcc_backend.log',
        help='日志文件路径 (默认: log/gcc_backend.log)'
    )
    parser.add_argument(
        '-o', '--output-dir',
        type=str,
        default='tmp',
        help='输出目录 (默认: tmp)'
    )
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()
    
    text = read_file(args.file_path)
    all_matches = extract_matches(text)
    malloc_size = process_matches(all_matches)
    
    if all_matches:
        print(f"✓ 提取到 {len(all_matches)} 条堆分配/释放记录")
        max_memory = max(malloc_size) if malloc_size else 0
        print(f"✓ 动态堆峰值: {max_memory} bytes ({max_memory/1024:.2f} KB)")
    else:
        print("ℹ 未检测到 ff_malloc/ff_free 日志；动态堆峰值不可用（不代表总内存为 0）")
    
    # 确保输出目录存在
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 画变化图 (直接使用统计数，不需要转换)
    plot_memory_allocation(malloc_size, os.path.join(args.output_dir, 'memory_allocation_plot.png'))

    # 变化差图
    malloc_size_delta = process_matches_delta(all_matches)
    # 保存差值到csv
    delta_groups_to_csv_files([malloc_size_delta], out_dir=args.output_dir)
    plot_memory_allocation(malloc_size_delta, os.path.join(args.output_dir, 'memory_allocation_plot_delta.png'))
    
    print(f"✓ 图表已保存到 {args.output_dir}/ 目录")
