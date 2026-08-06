from dataclasses import dataclass, field, fields
from typing import List


import random
import logging
import os
from logging.handlers import RotatingFileHandler
import numpy as np


LOG_MAX_BYTES = 2 * 1024 * 1024
LOG_BACKUP_COUNT = 8


logger_veu = logging.getLogger("veu")
logger_veu.setLevel(logging.CRITICAL)
logger_veu.propagate = False


def configure_veu_logger(log_file):
	os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
	for handler in list(logger_veu.handlers):
		logger_veu.removeHandler(handler)
		handler.close()
	for old_log_file in [log_file] + [f"{log_file}.{index}" for index in range(1, LOG_BACKUP_COUNT + 1)]:
		try:
			os.remove(old_log_file)
		except FileNotFoundError:
			pass
	fh = RotatingFileHandler(
		log_file,
		mode='w',
		maxBytes=LOG_MAX_BYTES,
		backupCount=LOG_BACKUP_COUNT,
		encoding='utf-8',
	)
	fh.setFormatter(logging.Formatter('[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]'))
	logger_veu.addHandler(fh)


def one_cnt_16bit(mask):
	result = 0
	for i in range(16):
		if ((mask >> i) & 0x1) == 1:
			result = result + 1
	return result


@dataclass
class CSR:
	# csr 寄存器信息
	status: int = 0
	raddr1: int = 0
	raddr2: int = 0
	waddr: int  = 0
	config: int = 0
	vlen: int   = 0
	mask: int   = 0

	def reset(self):
		for base_field in fields(self):
			setattr(self, base_field.name,base_field.default)


@dataclass
class CSRaddr:
	# csr 寄存器地址
	VEU_STATUS: int = 0x100
	VEU_RADDR1: int = 0x101
	VEU_RADDR2: int = 0x102
	VEU_WADDR: int  = 0x103
	VEU_CFG: int    = 0x104
	VEU_VLEN: int   = 0x105
	VEU_MASK: int   = 0x106


@dataclass
class ConfigReg:
	"""
	A configuration register to controll the VEU loop.
	"""
	reset: int = 0
	shift_fig: int = 0
	mode: int = 0
	clear_output_buffer: int = 0
	write_back: int = 0
	scalar_enable: int = 0


@dataclass
class StatusReg:
	"""
	A configuration register to controll the VEU loop.
	"""
	running : int = 0
	add_type: int = 0
	cpr_type: int = 0
	lgc_type: int = 0
	mov_type: int = 0
	sft_type: int = 0
	clp_type: int = 0
	wrs_type: int = 0
	rsu_type: int = 0
	ccu_type: int = 0
	mul_type: int = 0


@dataclass
class Buffer:
	# List 格式的 Buffer
	bank: List[int] = field(default_factory=list)
	bit_width: int = 8
	max_value: int = 256

	def __post_init__(self):
		# 可以在构建时自动检查数值大小
		for v in self.bank:
			if not isinstance(v, int):
				raise TypeError(f"List element {v} is not an integer.")
			if v > self.max_value:
				raise ValueError(f"List element {v} is out of max allowed value {self.max_value}.")

	def reset_bank(self):
		self.bank[:] = [0 for _ in self.bank]

	def to_twos_complement(self, bit_width=None):
		"""
		整数转换为指定位宽的补码。
		"""
		width = bit_width if bit_width else self.bit_width
		mask = (1 << width) - 1
		self.bank[:] = [(number & mask) for number in self.bank]

	def from_twos_complement(self, bit_width=None):
		"""
		补码值列表，转换回有符号整数。
		"""
		width = bit_width if bit_width else self.bit_width
		# 1. 计算符号位和减数
		sign_bit = 1 << (width - 1)
		subtractor = 1 << width
		# 2. 使用列表推导式和三元运算符，对每个补码值进行判断和转换
		self.bank[:] = [ 
			(val - subtractor) if (val & sign_bit) else val
			for val in self.bank
		]


class VEU:
	"""
	VEU (Virtual Environment Unit) class for managing the virtual environment.
	This class is responsible for handling the virtual environment's state and operations.
	为减少仿真器计算开销，VEU 内部只处理十进制数字，不处理十六进制相关的符号或者位操作
	"""
	def __init__(self, unit_id, unit_size, unit_debug=False, log_file='log/veu_running.log'):
		"""
		Initializes the VEU instance.
		"""
		# base information
		self.sram_wstrb = 0xFFFF
		self.slide_addr = 0x00000000
		self.pccdu_mask = 0xFFFF
		self.unit_id =unit_id
		self.vector_width = unit_size
		self.unit_debug = unit_debug
		self.log_file = log_file

		# inline-csr 寄存器
		self.csr = CSR()
		self.csr_addr = CSRaddr()
		self.config = ConfigReg()
		self.status = StatusReg()

		# inline-data buffer
		self.input_buffer1 = Buffer(bank=[0] * 16)
		self.input_buffer2 = Buffer(bank=[0] * 16)
		self.cache_buffer = Buffer(bank=[0] * 16)
		self.output_buffer = Buffer(bank=[0] * 16)

		# multi-branch vector process
		self.VecPro = VectorProcessor()  # Instance of VectorProcessor for handling vector operations

		# print init info
		self.init()

	def init(self):
		# 目前没有需要init的功能
		configure_veu_logger(self.log_file)
		self.logger_veu = logger_veu
		self.logger_veu.setLevel(logging.INFO if self.unit_debug else logging.WARNING)
		self.memory_log_seq = 0
		self.memory_summary_stats = {}
		self.memory_summary_total = 0
		print("🐱--VEU Unit has been initialized.")
		print("🐱--VEU Unit ID is :", self.unit_id)
		logging.debug("🐱--VEU Unit has been initialized.")
		logging.debug(f"🐱--VEU Unit ID is :{self.unit_id}")

	def get_csr(self, csr_addr):
		"""
		Reads the current CSR state.
		This method retrieves the current state of the Control and Status Register (CSR).
		"""
		csr_map = {
			self.csr_addr.VEU_STATUS: self.csr.status,
			self.csr_addr.VEU_RADDR1: self.csr.raddr1,
			self.csr_addr.VEU_RADDR2: self.csr.raddr2,
			self.csr_addr.VEU_WADDR: self.csr.waddr,
			self.csr_addr.VEU_CFG: self.csr.config,
			self.csr_addr.VEU_VLEN: self.csr.vlen,
			self.csr_addr.VEU_MASK: self.csr.mask,
		}
		return csr_map.get(csr_addr, None)

	def set_csr(self, csr_en, operation, csr_addr, csr_wdata1, csr_wdata2, csr_status):
		"""
		Writes to the CSR.
		This method updates the Control and Status Register (CSR) with new values.
		"""
		csr_map = {
			self.csr_addr.VEU_STATUS: 'status',
			self.csr_addr.VEU_RADDR1: 'raddr1',
			self.csr_addr.VEU_RADDR2: 'raddr2',
			self.csr_addr.VEU_WADDR: 'waddr',
			self.csr_addr.VEU_CFG: 'config',
			self.csr_addr.VEU_VLEN: 'vlen',
			self.csr_addr.VEU_MASK: 'mask',
		}
		# 指令解码过程放在这里 (wdata1是低位  wdata2是高位) 分了4种模式
		if csr_en:
			if operation == 0:
				# 如果是普通的写入指令，只有csr_wdata1有效
				csr_field = csr_map.get(csr_addr, None)
				if csr_field is not None:
					setattr(self.csr, csr_field, csr_wdata1)
			elif operation == 3:
				# 如果是计算模式指令，需要针对raddr1,raddr2,status进行处理
				setattr(self.csr, 'raddr1', csr_wdata1)
				setattr(self.csr, 'raddr2', csr_wdata2)
				# TODO: busy信号的更新
				setattr(self.csr, 'status', (csr_status<<1)|0x1)
			elif operation == 1:
				# 指令逻辑操作 或模式 操作数只有csr_wdata1有效
				csr_field = csr_map.get(csr_addr, None)
				if csr_field is not None:
					set_value = (getattr(self.csr, csr_field) | csr_wdata1)
					setattr(self.csr, csr_field, set_value)
			elif operation == 2:
				# 指令逻辑操作 与模式 操作数只有csr_wdata1有效
				csr_field = csr_map.get(csr_addr, None)
				if csr_field is not None:
					set_value = (getattr(self.csr, csr_field) & csr_wdata1)
					setattr(self.csr, csr_field, set_value)
			else:
				raise ValueError("Invalid operation(write_type) specified in CSR, including 0, 1, 2, 3.")
		if (self.csr.config & 0b1) == 0b1:
			# config寄存器0 决定了是否重置
			self.csr.reset()

	def update_input_buffer1(self, input_bank):
		"""
		Updates the buffer state.
		This method is responsible for updating the buffer used by the VEU.
		"""
		# TODO:这里有不确定的分支，到底是在这里做list长度的转换还是在Buffer类中做？
		if self.config.scalar_enable:
			if self.config.mode in [1, 3]:
				high_byte = (self.csr.raddr1 >> 8) & 0xFF
				low_byte = self.csr.raddr1 & 0xFF
				self.input_buffer1.bank = [high_byte, low_byte] * 8
			else:
				# 8bit
				self.input_buffer1.bank = [(self.csr.raddr1 & 0xFF)] * 16
		else:
			self.input_buffer1.bank = input_bank

	def update_input_buffer2(self, input_bank):
		"""
		Updates the buffer state.
		This method is responsible for updating the buffer used by the VEU.
		"""
		self.input_buffer2.bank = input_bank

	def _active_vector_width(self):
		return 8 if self.config.mode in [1, 3] else 16

	def _get_packed_vectors(self):
		v1 = Buffer(bank=[0] * 16)
		v2 = Buffer(bank=[0] * 16)

		if self.config.mode in [1, 3]:
			v1.bank = [0] * 8
			v2.bank = [0] * 8
			for index in range(8):
				v1.bank[index] = (self.input_buffer1.bank[index * 2] << 8) | self.input_buffer1.bank[index * 2 + 1]
				v2.bank[index] = (self.input_buffer2.bank[index * 2] << 8) | self.input_buffer2.bank[index * 2 + 1]
			v1.bit_width = 16
			v2.bit_width = 16
		else:
			v1.bank = self.input_buffer1.bank.copy()
			v2.bank = self.input_buffer2.bank.copy()
			v1.bit_width = 8
			v2.bit_width = 8

		if self.config.mode in [2, 3]:
			v1.from_twos_complement()
			v2.from_twos_complement()

		return v1, v2, self._active_vector_width()

	def run(self):
		"""
		Runs the VEU operations.
		This method is responsible for executing the main logic of the VEU.
		"""
		active_width = self._active_vector_width()
		if (not hasattr(self, 'accumulate_bank')) or (len(self.accumulate_bank) != active_width):
			self.accumulate_bank = [0] * active_width

		# ---------------------- 清空输出buffer -------------------
		if self.config.clear_output_buffer == 1:
			self.output_buffer.bank = [0] * self.vector_width
			self.accumulate_bank = [0] * active_width

		# ---------------------- 实际运行判断 ----------------------
		if self.csr.vlen != 0:
			v1_op, v2_op, active_width = self._get_packed_vectors()
			# add or sub -- psau (1-2)
			if self.status.add_type & 0b11:
				self.cache_buffer = self.VecPro.psau(v1_op, v2_op, active_width, self.status.add_type, self.config.mode)
			# compare -- pscu (3-6)
			elif self.status.cpr_type & 0b1111:
				self.cache_buffer = self.VecPro.pscu(v1_op, v2_op, self.cache_buffer, active_width, self.status.cpr_type)
			# logic -- pslu (7-9)
			elif self.status.lgc_type & 0b111:
				self.cache_buffer = self.VecPro.pslu(v1_op, v2_op, active_width, self.status.lgc_type)
			# slide up, slide down, mv -- psmu(10-12)
			elif (self.csr.status >> 10) & 0b111:
				self.cache_buffer = self.VecPro.psmu(v1_op, v2_op, active_width, self.status.mov_type, self.config.scalar_enable, self.csr.raddr1, self.csr.vlen)
			# shift right -- pssru (13-14)
			elif (self.csr.status >> 13) & 0b11:
				self.cache_buffer = self.VecPro.pssru(v2_op, active_width, self.csr.raddr1, self.status.sft_type, self.config.scalar_enable)
			# clip data -- pscdu (15)
			elif (self.csr.status >> 15) & 0b1:
				self.cache_buffer = self.VecPro.pscdu(self.csr.raddr1, v2_op, active_width, self.status.clp_type, self.config.mode)
			# widen reduce sum -- pswrsu (16)
			elif (self.csr.status >> 16) & 0b1:
				self.cache_buffer = self.VecPro.pswrsu(v1_op, self.vector_width)
			# reduce sum -- psrsu (17)
			elif (self.csr.status >> 17) & 0b1:
				self.cache_buffer = self.VecPro.psrsu(v1_op, self.cache_buffer, self.vector_width)
			# compress copy -- psccu (18)
			elif (self.csr.status >> 18) & 0b1:
				self.cache_buffer = self.VecPro.psccu(v1_op, self.csr.mask)
			# precision multiply accumulate -- psfpmu (19-23)
			elif self.status.mul_type & 0b1111:
				self.cache_buffer = self.VecPro.psfpmu(v1_op, v2_op, active_width, self.status.mul_type, self.config.mode, self.config.shift_fig)
			else:
				raise ValueError("Invalid operation specified in CSR status register. 1D Core running error.")

			# ------------------------ output accumulate ----------------------
			self.accumulate(active_width)
			self.update_csr()

		# -------------------------- 状态清零 --------------------------
		else:
			self.csr.status = 0

	def accumulate(self, active_width):
		"""
		Accumulate the output buffer.
		"""
		# ------------------------  累加过程  -----------------------------
		if self.status.rsu_type:
			self.output_buffer.bank = self.cache_buffer.bank[:]
			result = self.output_buffer.bank[15] + (self.output_buffer.bank[14] << 8) + (self.output_buffer.bank[13] << 16) + (self.output_buffer.bank[12] << 24)
			self.output_buffer.bank[12] = (result >> 24) & 0xFF
			self.output_buffer.bank[13] = (result >> 16) & 0xFF
			self.output_buffer.bank[14] = (result >> 8) & 0xFF
			self.output_buffer.bank[15] = result & 0xFF
			return

		if self.config.clear_output_buffer==0 and self.csr.vlen:
			# accumulate
			self.accumulate_bank = [x + y for x, y in zip(self.accumulate_bank, self.cache_buffer.bank)]
		else:
			self.accumulate_bank = self.cache_buffer.bank[:]

		mode_limits = {
			0: (0, 255),
			1: (0, 65535),
			2: (-128, 127),
			3: (-32768, 32767),
		}
		low, high = mode_limits.get(self.config.mode, (-128, 127))
		self.accumulate_bank = [int(np.clip(value, low, high)) for value in self.accumulate_bank]

		byte_bank = [0] * self.vector_width
		if self.config.mode in [1, 3]:
			for index in range(active_width):
				value = int(self.accumulate_bank[index]) & 0xFFFF
				byte_bank[index * 2] = (value >> 8) & 0xFF
				byte_bank[index * 2 + 1] = value & 0xFF
		else:
			for index in range(active_width):
				byte_bank[index] = int(self.accumulate_bank[index]) & 0xFF
		self.output_buffer.bank = byte_bank

	def update_output_buffer(self):
		"""
		Updates the output buffer state.
		This method is responsible for updating the output buffer used by the VEU.
		"""
		self.output_buffer.to_twos_complement(16 if self.config.mode in [1, 3] else 8)

	def update_csr(self):
		"""
		update csr-reg info after run. 
		"""
		# ---------------------- 对一些单元操作进行补充 ----------------------
		ccu_active = ((self.csr.status >> 18) & 0x1) == 0x1
		if ccu_active:
			self.pccdu_mask = self.mask_delete_zero(self.csr.mask)
			self.sram_wstrb = self.pccdu_mask
		#
		if (((self.csr.status >> 10) & 0b1) == 0b1) and (self.slide_addr != 0) and (self.csr.vlen == 0):
			self.csr.vlen = self.csr.raddr2
		# ---------------------- 对硬件循环的 vlen 进行补充操作 ----------------------
		# psmu 的写出掩码, 以及输出的掩码
		if self.csr.vlen == 128:
			if not ccu_active:
				self.sram_wstrb = 0xFFFF
			self.csr.vlen = 0
		elif (self.status.mov_type == 2) or ((self.csr.vlen % 8) != 0):
			# slide down
			if not ccu_active:
				self.sram_wstrb = 2 ** (self.csr.vlen // 8) - 1
			self.csr.vlen = 0
		elif (self.csr.vlen < 128):
			if not ccu_active:
				self.sram_wstrb = 0xFFFF
			self.csr.vlen = 0
		else:
			if not ccu_active:
				self.sram_wstrb = 0xFFFF
			self.csr.vlen = self.csr.vlen - 128
		# ---------------------- 更新这一次写回地址 ----------------------、
		# if self.status.wrs_type or self.status.mov_type:
		if self.status.wrs_type:
			self.csr.waddr = self.csr.raddr2
		# ---------------------- 更新下一次取数地址 ----------------------
		# 下一次raddr1
		if self.config.scalar_enable | self.status.sft_type | self.status.clp_type:
			# raddr1不做改变
			self.csr.raddr1 = self.csr.raddr1
		else:
			self.csr.raddr1 = self.csr.raddr1 + 0x10
		# 下一次raddr2
		# if self.config.scalar_enable | self.status.rsu_type:
		if self.status.rsu_type:
			# raddr2不做改变
			self.csr.raddr2 = self.csr.raddr2
		else:
			self.csr.raddr2 = self.csr.raddr2 + 0x10
		# vlen 为 0 后，工作状态清零
		if self.csr.vlen == 0:
			self.csr.status = 0

	def update_status(self):
		"""
		Translates the current status of the VEU into a human-readable format.
		This method provides a string representation of the current status.
		"""
		self.status.add_type = (self.csr.status >> 1) & 0b11
		self.status.cpr_type = (self.csr.status >> 3) & 0b1111
		self.status.lgc_type = (self.csr.status >> 7) & 0b111
		self.status.mov_type = (self.csr.status >> 10) & 0b111
		self.status.sft_type = (self.csr.status >> 13) & 0b11
		self.status.clp_type = (self.csr.status >> 15) & 0b1
		self.status.rsu_type = (self.csr.status >> 16) & 0b11
		self.status.ccu_type = (self.csr.status >> 18) & 0b1
		self.status.mul_type = (self.csr.status >> 19) & 0b11111

	def update_config(self):
		"""
		Updates the configuration of the VEU.
		Info from self.csr.config
		"""
		self.config.reset = (self.csr.config >> 0) & 0b1
		self.config.shift_fig = (self.csr.config >> 1) & 0b111111
		self.config.mode = (self.csr.config >> 7) & 0b11
		self.config.clear_output_buffer = (self.csr.config >> 9) & 0b1
		self.config.write_back = (self.csr.config >> 10) & 0b1
		self.config.scalar_enable = (self.csr.config >> 11) & 0b1

	def input_vector_2_16bit(self):
		# FIXME: 此时的转换方式未经验证
		vector1_16bit = Buffer(bank=[0] * 8, max_value=65535)
		vector2_16bit = Buffer(bank=[0] * 8, max_value=65535)
		for i in range(8):
			vector1_16bit.bank[i] = ((self.input_buffer1.bank[i * 2 + 1] << 8) | self.input_buffer1.bank[i * 2])
			vector2_16bit.bank[i] = ((self.input_buffer2.bank[i * 2 + 1] << 8) | self.input_buffer2.bank[i * 2])
		return vector1_16bit, vector2_16bit

	def output_vector_2_8bit(self, vector1: Buffer, vector2: Buffer):
		for i in range(8):
			self.output_buffer.bank[i * 2] = vector1.bank[i] & 0xFF
			self.output_buffer.bank[i * 2 + 1] = (vector1.bank[i] >> 8) & 0xFF
			self.cache_buffer.bank[i * 2] = vector2.bank[i] & 0xFF
			self.cache_buffer.bank[i * 2 + 1] = (vector2.bank[i] >> 8) & 0xFF

	def repair_backward(self):
		"""
		Repairs the CSR after VEU run.
		我 repair_backward 就干两件事 : 清空buffer , 更新写地址
		"""
		# 清空输出buffer
		if self.csr.vlen == 0:
			self.output_buffer.reset_bank()

		# 更新写地址寄存器
		if self.status.mul_type==1 or self.status.wrs_type or self.status.rsu_type:
			self.csr.waddr = self.csr.waddr
		elif self.status.ccu_type:
			mask_cnt = one_cnt_16bit(self.pccdu_mask & 0xFFFF)
			self.csr.waddr += mask_cnt
		elif self.status.cpr_type in [4,8]:
			self.csr.waddr = self.csr.waddr
		else:
			self.csr.waddr += 0x10

	def _merge_access_ranges(self, access_ranges):
		if not access_ranges:
			return []

		sorted_ranges = sorted(access_ranges, key=lambda item: (item[0], item[1]))
		merged_ranges = [list(sorted_ranges[0])]
		for start_addr, end_addr in sorted_ranges[1:]:
			last_range = merged_ranges[-1]
			if start_addr <= last_range[1] + 1:
				last_range[1] = max(last_range[1], end_addr)
			else:
				merged_ranges.append([start_addr, end_addr])
		return [(start_addr, end_addr) for start_addr, end_addr in merged_ranges]

	def _format_access_ranges(self, access_ranges, max_ranges=8):
		if not access_ranges:
			return "none"

		merged_ranges = self._merge_access_ranges(access_ranges)
		range_preview = []
		for start_addr, end_addr in merged_ranges[:max_ranges]:
			range_preview.append(f"{hex(start_addr)}~{hex(end_addr)}")
		if len(merged_ranges) > max_ranges:
			range_preview.append(f"...(+{len(merged_ranges) - max_ranges} more spans)")

		overall_start = min(start_addr for start_addr, _ in access_ranges)
		overall_end = max(end_addr for _, end_addr in access_ranges)
		return (
			f"overall={hex(overall_start)}~{hex(overall_end)}, "
			f"accesses={len(access_ranges)}, merged_spans={len(merged_ranges)}, "
			f"detail=[{', '.join(range_preview)}]"
		)

	def _normalize_summary(self, access_summary, invalid_summary):
		if invalid_summary is None:
			invalid_summary = {}

		normalized_access = {
			access_name: tuple(self._merge_access_ranges(access_ranges))
			for access_name, access_ranges in access_summary.items()
		}
		normalized_invalid = {
			access_name: tuple(self._merge_access_ranges(access_ranges))
			for access_name, access_ranges in invalid_summary.items()
		}
		return normalized_access, normalized_invalid

	def log_memory_access_summary(self, pc, access_summary, invalid_summary=None):
		if invalid_summary is None:
			invalid_summary = {}

		if not any(access_summary.values()) and not any(invalid_summary.values()):
			return

		normalized_access, normalized_invalid = self._normalize_summary(access_summary, invalid_summary)

		if not self.unit_debug:
			signature = (
				pc,
				repr(self.csr),
				repr(self.config),
				tuple((access_name, normalized_access.get(access_name, ())) for access_name in sorted(normalized_access.keys())),
				tuple((access_name, normalized_invalid.get(access_name, ())) for access_name in sorted(normalized_invalid.keys())),
			)
			stats = self.memory_summary_stats.get(signature)
			if stats is None:
				stats = {
					"count": 0,
					"pc": pc,
					"csr": repr(self.csr),
					"config": repr(self.config),
					"access_summary": normalized_access,
					"invalid_summary": normalized_invalid,
				}
				self.memory_summary_stats[signature] = stats
			stats["count"] += 1
			self.memory_summary_total += 1
			return

		self.memory_log_seq += 1
		self.logger_veu.warning(f"================ VEU memory summary #{self.memory_log_seq} Start ======")
		self.logger_veu.warning(f"PC: {hex(pc)}, CSR: {self.csr}, Config: {self.config}")
		for access_name, access_ranges in normalized_access.items():
			self.logger_veu.warning(f"{access_name}: {self._format_access_ranges(access_ranges)}")
		for access_name, access_ranges in normalized_invalid.items():
			if access_ranges:
				self.logger_veu.warning(f"{access_name}_invalid: {self._format_access_ranges(access_ranges)}")
		self.logger_veu.warning(f"================ VEU memory summary #{self.memory_log_seq} End ========\n")

	def flush_memory_access_summary(self):
		if self.unit_debug or not self.memory_summary_stats:
			return

		self.logger_veu.warning("================ VEU memory aggregate Start ======")
		self.logger_veu.warning(
			f"total_loop_summaries={self.memory_summary_total}, unique_patterns={len(self.memory_summary_stats)}"
		)
		sorted_stats = sorted(
			self.memory_summary_stats.values(),
			key=lambda item: (-item["count"], item["pc"]),
		)
		for index, stats in enumerate(sorted_stats, start=1):
			self.logger_veu.warning(
				f"pattern #{index}: count={stats['count']}, pc={hex(stats['pc'])}, csr={stats['csr']}, config={stats['config']}"
			)
			for access_name, access_ranges in stats["access_summary"].items():
				if access_ranges:
					self.logger_veu.warning(f"{access_name}: {self._format_access_ranges(access_ranges)}")
			for access_name, access_ranges in stats["invalid_summary"].items():
				if access_ranges:
					self.logger_veu.warning(f"{access_name}_invalid: {self._format_access_ranges(access_ranges)}")
		self.logger_veu.warning("================ VEU memory aggregate End ========\n")

	@staticmethod
	def mask_delete_zero(vector_mask):
		"""
		Deletes zero elements from the vector based on the mask.
		This method processes the vector to remove zero elements.
		"""
		return vector_mask

class VectorProcessor:
	"""
	VectorProcessor class for managing vector operations.
	This class is responsible for handling vector operations in the VEU.
	"""

	def __init__(self):
		"""
		Initializes the VectorProcessor instance.
		"""
		self.count = 0
		self.cache_vector = [0]*16

	def psfpmu(self, vector1: Buffer, vector2: Buffer, output_width=16, mul_type=0, precision=0, shift_fig=0):
		"""
		Process a given vector.
		This method performs operations on the provided vector.
		"""
		# data prepare
		max_value = 65535 if precision in [1, 3] else 255
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector1.bit_width, max_value=max_value)
		# processing
		if mul_type == 1:
			output_buffer.bank = [x * y for x, y in zip(vector1.bank, vector2.bank)]
		elif mul_type == 2:
			output_buffer.bank = [x * y for x, y in zip(vector1.bank, vector2.bank)]
		elif mul_type == 4:
			output_buffer.bank = [x * y for x, y in zip(vector1.bank, vector2.bank)]
		else:
			logging.error(f'[{self.count}]: Invalid multiply operation type, which including 1, 2, 4. Now type is {mul_type}')
			raise ValueError(f"Invalid multiply operation type, which including 1, 2, 4. Now type is {mul_type}")
		
		# shift right
		if shift_fig < 0 or shift_fig > 63:
			output_buffer.bank = output_buffer.bank
		else:
			output_buffer.bank = [x >> shift_fig for x in output_buffer.bank]

		# product clip
		if precision == 0:
			# uint8
			output_buffer.bank = np.clip(output_buffer.bank, 0, 255).tolist()
		elif precision == 1:
			# uint16
			output_buffer.bank = np.clip(output_buffer.bank, 0, 65535).tolist()
		elif precision == 2:
			# int8
			output_buffer.bank = np.clip(output_buffer.bank, -128, 127).tolist()
		elif precision == 3:
			# int16
			output_buffer.bank = np.clip(output_buffer.bank, -32768, 32767).tolist()

		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer


	def psau(self, vector1: Buffer, vector2: Buffer, output_width=16, add_type=0, precision=0):
		"""
		Process a given vector.
		This method performs operations on the provided vector.
		"""
		# data prepare
		max_value = 65535 if precision in [1, 3] else 255
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector1.bit_width, max_value=max_value)
		# processing
		if add_type == 1:
			output_buffer.bank = [x + y for x, y in zip(vector1.bank, vector2.bank)]
		elif add_type == 2:
			output_buffer.bank = [x - y for x, y in zip(vector1.bank, vector2.bank)]
		else:
			logging.error(f'[{self.count}]: Invalid add operation type, which including 1, 2. Now type is {add_type}')
			raise ValueError(f"Invalid add operation type, which including 1, 2. Now type is {add_type}")
		
		# result clip
		if precision == 0:
			# uint8
			output_buffer.bank = np.clip(output_buffer.bank, 0, 255).tolist()
		elif precision == 1:
			# uint16
			output_buffer.bank = np.clip(output_buffer.bank, 0, 65535).tolist()
		elif precision == 2:
			# int8
			output_buffer.bank = np.clip(output_buffer.bank, -128, 127).tolist()
		elif precision == 3:
			# int16
			output_buffer.bank = np.clip(output_buffer.bank, -32768, 32767).tolist()

		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer

	def pscu(self, vector1: Buffer, vector2: Buffer, cache_buffer: Buffer, output_width=16, cpr_type=0):
		"""
		Process a given vector.
		This method performs operations on the provided vector.
		"""
		# data prepare
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector1.bit_width, max_value=(1 << vector1.bit_width) - 1)
		# processing
		if cpr_type==1:
			output_buffer.bank = [min(x,y) for x, y in zip(vector1.bank, vector2.bank)]
		elif cpr_type==2:
			output_buffer.bank = [max(x,y) for x, y in zip(vector1.bank, vector2.bank)]
		elif cpr_type==4:
			cache_bank = [min(x,y) for x, y in zip(vector1.bank, vector2.bank)]
			output_buffer.bank[output_width-1] = min(min(cache_bank), cache_buffer.bank[output_width-1])
		elif cpr_type==8:
			cache_bank = [max(x,y) for x, y in zip(vector1.bank, vector2.bank)]
			output_buffer.bank[output_width-1] = max(max(cache_bank), cache_buffer.bank[output_width-1])
		else:
			logging.error(f'[{self.count}]: Invalid compare operation type, which including 1, 2, 4, 8. Now type is {cpr_type}')
			raise ValueError(f"Invalid compare operation type, which including 1, 2, 4, 8. Now type is {cpr_type}")
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer

	def pslu(self, vector1: Buffer, vector2: Buffer, output_width=16, lgc_type=0):
		"""
		Process a given vector.
		This method performs operations on the provided vector.
		"""
		# data prepare
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector1.bit_width, max_value=(1 << vector1.bit_width) - 1)
		# 分支逻辑操作
		if lgc_type==1:
			output_buffer.bank = [x & y for x, y in zip(vector1.bank, vector2.bank)]   # and
		elif lgc_type==2:
			output_buffer.bank = [x | y for x, y in zip(vector1.bank, vector2.bank)]   # or
		elif lgc_type==4:
			output_buffer.bank = [x ^ y for x, y in zip(vector1.bank, vector2.bank)]   # xor
		else:
			logging.error(f'[{self.count}]: Invalid logic operation type, which including 1, 2, 4. Now type is {lgc_type}')
			raise ValueError(f"Invalid logic operation type, which including 1, 2, 4. Now type is {lgc_type}")
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer

	def psmu(self, vector1:Buffer, vector2:Buffer, output_width=16, mv_type=0, scalar_enable=0, raddr1=0, vlen=0):
		"""
		Process a given vector.
		Shift or move the vector elements. Left or right shift, or move elements.
		"""
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector2.bit_width, max_value=(1 << vector2.bit_width) - 1)

		if scalar_enable:
			scalar_value = raddr1
		else:
			scalar_value = 0

		# 保护机制，防止偏移量超过向量宽度导致切片报错
		if scalar_value > output_width:
			scalar_value = output_width

		# processing
		if scalar_value == 0:
			# 【新增保护】偏移量为0时，相当于原样搬运，不改变数据，也不刷新cache
			output_buffer.bank = vector2.bank[:]
		elif mv_type == 1:
			# slide up (向左平移，补足右侧)
			# 这里需要将原来的 scalar_enable 改为 scalar_value，否则切片长度只有 1 而不是实际偏移量
			output_buffer.bank = vector2.bank[scalar_value:] + self.cache_vector[0:scalar_value]
			if(vlen == 128):
				self.cache_vector[0:scalar_value] = [0] * scalar_value
			else:
				self.cache_vector[0:scalar_value] = vector2.bank[0:scalar_value]
			
		elif mv_type == 2:
			# slide down (向右平移，补足左侧)
			# 注意这里删除了原来错误覆盖的那行代码，保证长度刚好是 16
			cache_start = output_width - scalar_value
			output_buffer.bank = self.cache_vector[cache_start:output_width] + vector2.bank[:-scalar_value]
			
			if(vlen == 128):
				self.cache_vector[cache_start:output_width] = [0] * scalar_value
			else:
				self.cache_vector[cache_start:output_width] = vector2.bank[-scalar_value:]

		elif mv_type == 4:
			# move
			output_buffer.bank = vector1.bank[:]
		else:
			logging.error(f'[{self.count}]: Invalid move operation type, which including 1, 2, 4. Now type is {mv_type}')
			raise ValueError(f"Invalid move operation type, which including 1, 2, 4. Now type is {mv_type}")
			
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		return output_buffer

	def pssru(self, vector:Buffer, output_width=16, sft_fig=0, sft_type=0, scalar_enable=0):
		"""
		Process a given vector.
		This method performs operations on the provided vector.
		"""
		# data prepare
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector.bit_width, max_value=(1 << vector.bit_width) - 1)

		if scalar_enable:
			scalar_value = sft_fig
		else:
			scalar_value = 0
		# processing 不需要在这里做区分操作 因为是否有符号在前面转10进制的时候就处理了
		if sft_type == 1:
			# 无符号数，左边补零
			mask = (1 << vector.bit_width) - 1
			output_buffer.bank = [((x & mask) >> scalar_value) for x in vector.bank]
		elif sft_type == 2:
			# 有符号数，左边补符号位
			output_buffer.bank = [(x >> scalar_value) for x in vector.bank]
		else:
			logging.error(f'[{self.count}]: Invalid shift operation type, which including 0, 1. Now type is {sft_type}')
			raise ValueError(f"Invalid shift operation type, which including 0, 1. Now type is {sft_type}")
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer

	def pscdu(self, scalar:int, vector:Buffer, output_width=16, clp_type=0, config_mode=0):
		"""
		Process a given vector.
		This method performs operations on the provided vector.
		"""
		# data prepare
		maxval_raw = (scalar >> 16) & 0xFF
		minval_raw = scalar & 0xFF
		if config_mode == 0:
			# uint8
			maxval = maxval_raw
			minval = minval_raw
		elif config_mode == 1:
			# uint16
			maxval = (scalar >> 16) & 0xFFFF
			minval = scalar & 0xFFFF
		elif config_mode == 2:
			# int8
			# 将8位无符号数转换为有符号数（补码）
			if maxval_raw > 127:  # 如果最高位为1，表示负数
				maxval = maxval_raw - 256
			else:
				maxval = maxval_raw
				
			if minval_raw > 127:  # 如果最高位为1，表示负数
				minval = minval_raw - 256
			else:
				minval = minval_raw
		elif config_mode == 3:
			# int16
			maxval_raw = (scalar >> 16) & 0xFFFF
			minval_raw = scalar & 0xFFFF
			# 将16位无符号数转换为有符号数（补码）
			if maxval_raw > 32767:  # 如果最高位为1，表示负数
				maxval = maxval_raw - 65536
			else:
				maxval = maxval_raw
				
			if minval_raw > 32767:  # 如果最高位为1，表示负数
				minval = minval_raw - 65536
			else:
				minval = minval_raw

		# FIXME: 这里的clip是针对8bit的数值进行的
		max_value = 65535 if config_mode in [1, 3] else 255
		output_buffer = Buffer(bank=[0] * output_width, bit_width=vector.bit_width, max_value=max_value)
		# processing
		if clp_type==1:
			output_buffer.bank = [int(np.clip(x, minval, maxval)) for x in vector.bank]
		else:
			logging.error(f'[{self.count}]: Invalid compare operation type, which including 1. Now type is {clp_type}')
			raise ValueError(f"Invalid compare operation type, which including 1. Now type is {clp_type}")
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer

	def pswrsu(self, vector1:Buffer, output_width=16):
		"""
		Process a given vector.
		Get double-bit-sum of the vector elements.
		"""
		# data prepare
		output_buffer = Buffer(bank=[0] * output_width, max_value=2**output_width)
		# processing 确认是否需要累加
		# FIXME: 这里的累加方式需要和硬件统一 因为是多个数累加 所以是用多位加完截位还是一加一截需要注意
		vector_sum = np.clip(sum(vector1.bank), -32768, 32767)

		output_buffer.bank[15] = int(vector_sum & 0xFF)
		output_buffer.bank[14] = int((vector_sum >> 8) & 0xFF)
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer

	def psrsu(self, vector1:Buffer, vector_cache:Buffer, output_width=16):
		"""
		Process a given vector.
		Get once-bit-sum of the vector elements.
		"""
		output_buffer = Buffer(bank=[0] * output_width, max_value=2**output_width)
		# processing 确认是否需要累加
		cache_sum = vector_cache.bank[15] + (vector_cache.bank[14] << 8) + (vector_cache.bank[13] << 16) + (vector_cache.bank[12] << 24)
		vector_sum = sum(vector1.bank) + cache_sum
		output_buffer.bank[15] = int(vector_sum & 0xFF)
		output_buffer.bank[14] = int((vector_sum >> 8) &0xFF)
		output_buffer.bank[13] = int((vector_sum >> 16) &0xFF)
		output_buffer.bank[12] = int((vector_sum >> 24) &0xFF)
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		# return
		return output_buffer


	def psccu(self, vector1:Buffer, vector_mask):
		"""
		Process a given vector.
		Compress copy operation with Mask.
		"""
		output_buffer = Buffer(
			bank=vector1.bank[:],
			bit_width=vector1.bit_width,
			max_value=vector1.max_value,
		)
		# 检查操作后的output溢出情况
		output_buffer.__post_init__()
		self.count += 1
		return output_buffer

	def mask_delete_zero(self, vector_mask):
		"""
		Deletes zero elements from the vector based on the mask.
		This method processes the vector to remove zero elements.
		"""
		return vector_mask
