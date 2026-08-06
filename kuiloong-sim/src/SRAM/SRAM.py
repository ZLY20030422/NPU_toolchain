from logging import raiseExceptions
from dataclasses import dataclass, field
from typing import List

import logging
import time

logger_sram = logging.getLogger("sram")
logger_sram.setLevel(logging.CRITICAL)
if not logger_sram.handlers:
	fh = logging.FileHandler('log/sram_running.log', mode='w', encoding='utf-8')
	fh.setFormatter(logging.Formatter('[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]'))
	logger_sram.addHandler(fh)
	logger_sram.propagate = False



class SramSp:
	def __init__(self, width, depth, base_addr=0x00000000, burst_bytes=16, inputfile=None):
		"""
		Byte-aligned SRAM
		"""
		# check the width
		logger_sram.debug(f"Initializing SRAM with width {width} depth {depth}")
		try:
			assert width % 8 == 0
		except AssertionError as e:
			raise ValueError(f"SRAM width must be a multiple of 8, but got {width}.") from e
		# self init
		self.name = "SRAM_SP"
		self.width = width
		self.height = depth		# 深度
		self.words = width // 4 # 每个字4bit
		self.bytes = width // 8	# 每个字节8bit
		self.burst_bytes = burst_bytes # 每次burst读写的字节数
		self.base_addr = base_addr # 基地址
		self.bottom_addr = base_addr + self.bytes * self.height - 1 # 顶地址
		self.data = [[0 for i in range(self.bytes)]for j in range(self.height)] # 存储data
		self.write_count = 0
		self.read_count = 0

		if inputfile is not None:
			self.read_from_file(inputfile)

	def read_from_file(self, inputfile):
		if(inputfile is None):
			logger_sram.warning("🐱--SRAM read_from_file inputfile is None, skip reading from file.")

			return
		else:
			with open(inputfile, 'r') as f:
				# 获取文件长度
				lines = [line.strip() for line in f if line.strip()]
				group_size = self.words // len(lines[0])

				# 递进文件行
				for idx in range(0, len(lines), group_size):
					group = lines[idx:idx + group_size]
					if len(group) < group_size:
						raise ValueError("数据行数不足，无法拼接成完整宽度")
					
					# 解析行数据
					hex_str = ''.join(group[::-1])
					bytes_list = [int(hex_str[i:i + 2], 16) for i in range(0, len(hex_str), 2)]

					if len(bytes_list) != self.bytes:
						raise ValueError(f"第{idx // group_size}组数据长度与SRAM宽度不符")
					if idx // group_size >= self.height:
						raise ValueError("文件数据超出SRAM深度")
					
					# 将解析后的数据写入SRAM
					self.data[idx // group_size] = bytes_list

	def write(self, en:bool, wstrb:int, address:int, data:List[int]):
		# 先读取原有数据
		row_index = (address - self.base_addr) // self.bytes
		cache_data = self.data[row_index][:]
		if en:
			if row_index < 0 or row_index >= self.height:
				raise ValueError("Address out of range")
			if len(data) != self.bytes:
				raise ValueError("Data size does not match SRAM width")
			# 按wstrb逐字节写入
			for i in range(self.bytes):
				if (wstrb >> i) & 0x1:
					cache_data[i] = data[i]
		else:
			logger_sram.debug("🐱--VEU write is miss, en is 0.")
		self.data[row_index] = cache_data

		# write记数
		self.write_count += 1

	def read(self, en:bool, address:int):
		row_index = (address - self.base_addr) // self.bytes
		output = [0] * self.bytes
		if en:
			if row_index < 0 or row_index >= self.height:
				logger_sram.info(f"🐱--SRAM read error, which could be running veu with scalar")
				logger_sram.error(f"🐱--SRAM read address {address} out of range, row_index: {row_index}, height: {self.height}")
				output = [0] * self.bytes
			else:
				# 这里的切片self.data[row_index][:] 可以解决浅拷贝导致的数据修改反向传播的问题
				output = self.data[row_index][:]
		else:
			logger_sram.debug("🐱--VEU read is miss, en is 0.")
		
		# read计数
		self.read_count += 1
		return output
	
	def write_cpu(self, en, wstrb, address:int, data):
		"""
		cpu data interface only has 32bit, so we need to convert the data to 4 bytes
		"""
		# 计算对应的行和偏移
		align_address = address & 0xFFFF_FFFC
		row = (align_address - self.base_addr) // self.bytes
		offset = (align_address - self.base_addr) % self.bytes

		cache_data = self.data[row][:]
		data_bytes = list(data.to_bytes(4, byteorder='big', signed=False))
		if en:
			if row < 0 or row >= self.height:
				raise ValueError("Address out of range")

			# 按wstrb逐字节写入
			for i in range(4):
				if (wstrb >> i) & 0x1:
					if offset + i < self.bytes:
						# hex中，左为高，右为低 // python list中，左为低，右为高
						cache_data[self.bytes - 1 - offset - i] = data_bytes[3-i]

					else:
						raise ValueError("Write exceeds row boundary")
			self.data[row] = cache_data

			# write记数
			self.write_count += 1

		else:
			logger_sram.debug("🐱--VEU write is miss, en is 0.")

	def read_cpu(self, en, address: int):
		# cpu data interface only has 32bit, so we need to convert the data to 4 bytes
		# 计算对应的行和偏移, 4byte对齐，先移位后反位
		align_address = address & 0xFFFF_FFFC
		row = (align_address - self.base_addr) // self.bytes
		offset = (align_address - self.base_addr) % self.bytes
		cache_data = self.data[row][:]
		output = [0] * 4
		if en:
			if row < 0 or row >= self.height:
				raise ValueError("Address out of range")
			# 取出对应的4字节（大端序）
			if offset + 4 <= self.bytes:
				start_index = self.bytes - offset - 4
				end_index = self.bytes - offset
				output = cache_data[start_index:end_index]
			else:
				raise ValueError("Read exceeds row boundary")
		else:
			logger_sram.debug("🐱--VEU read is miss, en is 0.")
		return int.from_bytes(output, byteorder='big', signed=True)

	def write_burst(self, en: bool, wstrb: List[int], start_address: int, stride: int, burst_count: int, data_list: List[List[int]], k: int = 1):
		"""Burst write operation with stride addressing

		Args:
			en (bool): Enable signal
			wstrb (List[int]): Write strobe mask for each burst operation
			start_address (int): Starting address for burst write
			stride (int): Address stride between burst operations
			burst_count (int): Number of burst operations
			data_list (List[List[int]]): List of data arrays to write to SRAM
			k (int, optional): Number of consecutive rows to write per burst operation. Defaults to 1.

		Raises:
			ValueError: If any address is out of range
			ValueError: If data size does not match SRAM width
			ValueError: If write exceeds row boundary
		"""
		if not en:
			logger_sram.debug("🐱--SRAM burst write is miss, en is 0.")
			return
		
		if len(data_list) != burst_count * k:
			raise ValueError(f"Data list length ({len(data_list)}) does not match burst count * k ({burst_count * k})")
		
		data_index = 0
		for i in range(burst_count):
			burst_start_address = start_address + i * stride
			burst_start_row = (burst_start_address - self.base_addr) // self.bytes
			
			# 写入k行连续数据
			for j in range(k):
				row_index = burst_start_row + j
				current_address = burst_start_address + j * self.bytes
				
				if row_index < 0 or row_index >= self.height:
					raise ValueError(f"Burst write address {current_address} out of range at burst {i}, row {j}")
				
				if len(data_list[data_index]) != self.bytes:
					raise ValueError(f"Data size at burst {i}, row {j} does not match SRAM width")
				
				# 先读取原有数据
				cache_data = self.data[row_index][:]
				
				# 按wstrb逐字节写入
				for byte_idx in range(self.bytes):
					if (wstrb[i] >> byte_idx) & 0x1:
						cache_data[byte_idx] = data_list[data_index][byte_idx]
				
				self.data[row_index] = cache_data
				logger_sram.debug(f"🐱--Burst write {i+1}/{burst_count}, row {j+1}/{k} at address {current_address}")
				data_index += 1

	def read_burst(self, en: bool, start_address: int, stride: int, burst_count: int, k: int = 1, burst_bytes: int = 16) -> List[List[int]]:
		"""
		Burst read operation with stride addressing
		:param en: Enable signal
		:param start_address: Starting address for burst read
		:param stride: Address stride between burst operations
		:param burst_count: Number of burst operations
		:param k: Number of consecutive rows to read per burst operation
		:return: List of data arrays read from SRAM
		"""
		output_list = []
		
		if not en:
			logger_sram.debug("🐱--SRAM burst read is miss, en is 0.")
			return [[0] * self.bytes for _ in range(burst_count * k)]
		
		if burst_bytes == None:
			burst_bytes = self.bytes
		
		for i in range(burst_count):
			burst_start_address = start_address + i * stride

			# 读取k行连续数据
			for j in range(k):
				current_address = burst_start_address + j * burst_bytes
				row_index = (current_address - self.base_addr) // self.bytes
				
				if row_index < 0 or row_index >= self.height:
					output_list.append([0] * self.bytes)
					logger_sram.info(f"🐱--SRAM burst read error at burst {i+1}, row {j+1}, address {current_address}")
					logger_sram.error(f"🐱--SRAM burst read address {current_address} out of range, row_index: {row_index}, height: {self.height}")
				else:
					# 使用切片避免浅拷贝问题
					output_list.append(self.data[row_index][:])
					logger_sram.debug(f"🐱--Burst read {i+1}/{burst_count}, row {j+1}/{k} at address {current_address}")
		
		return output_list

