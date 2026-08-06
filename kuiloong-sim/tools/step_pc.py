import re
import logging

# define color
REDC = '\033[91m'
GREENC = '\033[92m'
YELLOWC = '\033[93m'
BLUEC = '\033[94m'
MAGENTAC = '\033[95m'
RESETC = '\033[0m'  # reset color

def debug_print(output, color=REDC):
	print(color + output + RESETC)


def parse_txt_file(file_path, pc_value):
	pc_data = int(pc_value, 16)
	function_name = None
	lines = []
	pc_index = -1
	try:
		with open(file_path, 'r') as file:
			current_function = None
			for line in file:
				line_stripped = line.strip()
				match = re.search(r'<(.*?)>:', line_stripped)
				if match:
					current_function = match.group(1)
				if line_stripped.startswith(pc_value + ':'):
					function_name = current_function
					pc_index = len(lines)
				lines.append((current_function, line))
	except FileNotFoundError:
		print(f"Error: Failed to find {file_path}。")
		return None, []
	except Exception as e:
		print(f"Error: Occurred unknown error {e}。")
		return None, []

	if pc_index == -1:
		return None, []

	start_index = max(0, pc_index - 4)
	end_index = min(len(lines), pc_index + 5)
	result_lines = [line[1].strip() for line in lines[start_index:end_index]]
	return function_name, result_lines


def step_debug(asm_file_path, pc_value):
	function_name, result_lines = parse_txt_file(asm_file_path, pc_value)
	if function_name is not None:
		debug_print("The function name where the current PC is located: " + function_name, GREENC)
		debug_print("The nearby context:", GREENC)
		for line in result_lines:
			if pc_value + ":" in line:
				debug_print(line, REDC)
			else:
				debug_print(line, GREENC)
	else:
		debug_print("No matching PC value was found.", GREENC)


def debugpc(pc_value, target_pc, action='break', log_message=None, logger=None):
	"""
	调试特定PC地址，用于在仿真时对特定PC打断点或记录日志
	
	Args:
		pc_value: 当前PC值（可以是int或hex string，如 0x1234 或 "1234"）
		target_pc: 目标PC值（可以是int或hex string，如 0x1234 或 "1234"）
		action: 操作类型
			'break': 触发断点（进入pdb调试器）
			'log': 仅记录日志
			'both': 触发断点并记录日志
			'print': 仅打印到控制台
		log_message: 自定义日志消息（可选）
		logger: logging.Logger 对象（可选，用于记录日志）
	
	Returns:
		bool: 是否匹配目标PC
	
	Example:
		# 在 main_config_pp.py 中使用：
		pc = spirit.get_current_pc()
		debugpc(pc, 0x00000100, action='both', log_message='到达关键位置', logger=logger)
	"""
	# 统一转换为整数进行比较
	def to_int(value):
		if isinstance(value, str):
			# 移除可能的 '0x' 前缀和空格
			value = value.strip().lower()
			if value.startswith('0x'):
				return int(value, 16)
			else:
				return int(value, 16)  # 默认当作十六进制
		elif isinstance(value, int):
			return value
		else:
			raise ValueError(f"Unsupported type for PC value: {type(value)}")
	
	try:
		current_pc = to_int(pc_value)
		target = to_int(target_pc)
	except Exception as e:
		debug_print(f"Error converting PC values: {e}", REDC)
		return False
	
	# 检查是否匹配
	if current_pc != target:
		return False
	
	# 匹配成功，执行相应操作
	pc_hex = f"0x{current_pc:08x}"
	default_msg = f"🔴 PC Breakpoint Hit: {pc_hex}"
	msg = log_message if log_message else default_msg
	
	if action in ['log', 'both']:
		if logger:
			logger.warning(msg)
		else:
			debug_print(f"[LOG] {msg}", MAGENTAC)
	
	if action in ['print', 'both']:
		debug_print(f"{'='*60}", BLUEC)
		debug_print(f"🎯 DEBUG PC MATCH: {pc_hex}", MAGENTAC)
		debug_print(f"    Message: {msg}", YELLOWC)
		debug_print(f"{'='*60}", BLUEC)
	
	if action in ['break', 'both']:
		debug_print(f"⚠️  Triggering breakpoint at PC={pc_hex}", REDC)
		debug_print(f"    Use 'c' to continue, 'n' for next, 'l' to list code", YELLOWC)
		breakpoint()  # Python 3.7+ 内置断点，会进入 pdb 调试器
	
	return True

