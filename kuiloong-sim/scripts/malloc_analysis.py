"""
这段代码的主要功能是 分析内存分配和释放的日志文件
并生成内存分配趋势的可视化图表。
它从日志文件中提取内存分配和释放相关的信息，计算内存使用的变化趋势
并绘制内存分配的柱状图和趋势线。
"""

import re
import os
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
    patterns = [
        r'slab order: (\d+)',
        r'slab size: (\d+)',
        r'slab addr: (\w+)',
        r'buddy order: (\d+)',
        r'buddy size: (\d+)',
        r'buddy addr: (\w+)',
        r'free addr: (\w+)'
    ]
    all_matches = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            keyword = pattern.split(':')[0]
            all_matches.append((match.start(), keyword, match.group(1)))
    all_matches.sort(key=lambda x: x[0])
    return all_matches

def process_matches(all_matches):
    malloc_size = [0]
    current_size = 0
    addr_size_map = {}
    for _, keyword, value in all_matches:
        if keyword in ['slab size', 'buddy size']:
            # 将字符串形式的十六进制数转换为十进制整数进行计算
            current_size = int(value, 16)
        elif keyword in ['slab addr', 'buddy addr']:
            if current_size > 0:
                new_malloc_size = malloc_size[-1] + current_size
                malloc_size.append(new_malloc_size)
                # 存储十六进制字符串
                addr_size_map[value] = hex(current_size)
                current_size = 0
        elif keyword == 'free addr':
            if value in addr_size_map:
                # 将十六进制字符串转换为十进制整数进行计算
                size_to_free = int(addr_size_map[value], 16)
                new_malloc_size = malloc_size[-1] - size_to_free
                malloc_size.append(new_malloc_size)
                del addr_size_map[value]
        # print(f"{keyword}: {value}")
    # 将最终的内存大小列表转换为十六进制字符串列表
    malloc_size_hex = [hex(size) for size in malloc_size]
    return malloc_size_hex

def process_matches_delta(all_matches):
    delta_list = []
    current_size = 0
    addr_size_map = {}
    for _, keyword, value in all_matches:
        if keyword in ['slab size', 'buddy size']:
            current_size = int(value, 16)
        elif keyword in ['slab addr', 'buddy addr']:
            if current_size > 0:
                delta_list.append(current_size)  # 分配为正
                addr_size_map[value] = current_size
                current_size = 0
        elif keyword == 'free addr':
            if value in addr_size_map:
                size_to_free = addr_size_map[value]
                delta_list.append(-size_to_free)  # 释放为负
                del addr_size_map[value]
        # print(f"{keyword}: {value}")
    # 返回每一步的delta变化（十进制）
    return delta_list

def plot_memory_allocation(malloc_size, filename):
    # 将malloc_size的值转换为KB
    malloc_size_kb = [size / 1024 for size in malloc_size]
    x = range(len(malloc_size_kb))
    # 增大柱子宽度
    bar_width = 0.6
    # 增大图表的宽度
    plt.figure(figsize=(40, 10))
    bars = plt.bar(x, malloc_size_kb, width=bar_width, color='#FFB6C1', label='Memory Allocation')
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
        plt.text(i, height, f'{height:.2f}', ha='center', va='bottom', fontsize=10)

    # 标注谷底点
    for i in valley_points:
        height = malloc_size_kb[i]
        plt.text(i, height, f'{height:.2f}', ha='center', va='top', fontsize=10)

    plt.xlabel('Step')
    plt.ylabel('Memory Size (KB)')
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

if __name__ == "__main__":
    file_path = 'log/gcc_backend.log'
    text = read_file(file_path)
    all_matches = extract_matches(text)
    malloc_size = process_matches(all_matches)
    # print(malloc_size)
    # 先将整数转换为十六进制字符串，再转换为十进制
    # malloc_size_str = [str(hex(num)).replace("0x", "") for num in malloc_size]
    # print(malloc_size_str)

    # 画变化图
    decimal_malloc_size = [int(num, 16) for num in malloc_size]
    plot_memory_allocation(decimal_malloc_size, 'tmp/memory_allocation_plot.png')

    # 变化差图
    malloc_size_delta = process_matches_delta(all_matches)
    # 保存差值到csv
    delta_groups_to_csv_files([malloc_size_delta], out_dir="tmp")
    plot_memory_allocation(malloc_size_delta,'tmp/memory_allocation_plot_delta.png')