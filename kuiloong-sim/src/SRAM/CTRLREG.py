from dataclasses import dataclass
from typing import List

import logging

logger_ctrlreg = logging.getLogger("ctrlreg")
logger_ctrlreg.setLevel(logging.CRITICAL)
if not logger_ctrlreg.handlers:
	fh = logging.FileHandler('log/ctrlreg_running.log', mode='w', encoding='utf-8')
	fh.setFormatter(logging.Formatter('[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]'))
	logger_ctrlreg.addHandler(fh)
	logger_ctrlreg.propagate = False


IRQ_EXT_ENABLE_OFFSET = 0x100
IRQ_EXT_RAW_OFFSET = 0x104
IRQ_SOFT_OFFSET = 0x108
IRQ_EXT_PENDING_OFFSET = 0x10C


class CtrlReg:
	def __init__(self, depth, base_addr=0x00000000):
		"""
		Control Register Module
		每个寄存器 32bit, 地址间隔为 4 字节
		:param depth: 寄存器数量
		:param base_addr: 基地址
		"""
		self.name = "CTRL_REG"
		self.depth = depth  # 寄存器数量
		self.base_addr = base_addr  # 基地址
		self.registers = [0] * depth  # 32位寄存器数组
		self.ext_irq_enable = 0
		self.ext_irq_sources = 0
		self.ext_irq_pending = 0
		self.soft_irq = 0
		self.write_count = 0
		self.read_count = 0
		
		logger_ctrlreg.info(f"CtrlReg initialized with {depth} registers at base address 0x{base_addr:08X}")

	def write_cpu(self, en: bool, wstrb: int, address: int, data: int):
		"""
		CPU写寄存器接口
		:param en: 使能信号
		:param wstrb: 写字节使能 (4位, 对应4个字节)
		:param address: 写地址
		:param data: 32位数据
		"""
		if not en:
			logger_ctrlreg.debug("Write disabled (en=0)")
			return

		# 计算寄存器索引 (4字节对齐)
		align_address = address & 0xFFFF_FFFC
		if self._write_irq_reg(align_address, wstrb, data):
			self.write_count += 1
			return

		reg_index = (align_address - self.base_addr) // 4

		if reg_index < 0 or reg_index >= self.depth:
			logger_ctrlreg.error(f"Write address 0x{address:08X} out of range (reg_index={reg_index}, depth={self.depth})")
			raise ValueError(f"Write address 0x{address:08X} out of range")

		# 读取当前寄存器值
		current_value = self.registers[reg_index]
		
		# 按字节写入（根据 wstrb）
		data_bytes = list(data.to_bytes(4, byteorder='big'))
		current_bytes = list(current_value.to_bytes(4, byteorder='big'))
		
		for i in range(4):
			if (wstrb >> i) & 0x1:
				# wstrb[0] 对应最低字节
				current_bytes[3 - i] = data_bytes[3 - i]
		
		# 更新寄存器
		self.registers[reg_index] = int.from_bytes(current_bytes, byteorder='big', signed=False)
		
		self.write_count += 1
		logger_ctrlreg.debug(f"Write reg[{reg_index}] at 0x{address:08X}: 0x{self.registers[reg_index]:08X} (wstrb=0x{wstrb:X})")

	def read_cpu(self, en: bool, address: int) -> int:
		"""
		CPU读寄存器接口
		:param en: 使能信号
		:param address: 读地址
		:return: 32位数据
		"""
		if not en:
			logger_ctrlreg.debug("Read disabled (en=0)")
			return 0

		# 计算寄存器索引 (4字节对齐)
		align_address = address & 0xFFFF_FFFC
		irq_value = self._read_irq_reg(align_address)
		if irq_value is not None:
			self.read_count += 1
			return irq_value

		reg_index = (align_address - self.base_addr) // 4

		if reg_index < 0 or reg_index >= self.depth:
			logger_ctrlreg.error(f"Read address 0x{address:08X} out of range (reg_index={reg_index}, depth={self.depth})")
			raise ValueError(f"Read address 0x{address:08X} out of range")

		value = self.registers[reg_index]
		self.read_count += 1
		logger_ctrlreg.debug(f"Read reg[{reg_index}] at 0x{address:08X}: 0x{value:08X}")
		
		return value

	def get_register(self, index: int) -> int:
		"""
		直接获取寄存器值（通过索引）
		:param index: 寄存器索引
		:return: 32位寄存器值
		"""
		if index < 0 or index >= self.depth:
			raise ValueError(f"Register index {index} out of range")
		return self.registers[index]

	def set_register(self, index: int, value: int):
		"""
		直接设置寄存器值（通过索引）
		:param index: 寄存器索引
		:param value: 32位寄存器值
		"""
		if index < 0 or index >= self.depth:
			raise ValueError(f"Register index {index} out of range")
		self.registers[index] = value & 0xFFFF_FFFF

	def reset(self):
		"""
		重置所有寄存器为0
		"""
		self.registers = [0] * self.depth
		self.ext_irq_enable = 0
		self.ext_irq_sources = 0
		self.ext_irq_pending = 0
		self.soft_irq = 0
		logger_ctrlreg.info("All registers reset to 0")

	def set_ext_irq_sources(self, sources: int):
		self.ext_irq_sources = sources & 0xFFFF_FFFF
		self.ext_irq_pending = (self.ext_irq_pending | self.ext_irq_sources) & 0xFFFF_FFFF

	def get_irq_external(self) -> int:
		return self.ext_irq_pending & self.ext_irq_enable

	def get_irq_software(self) -> bool:
		return (self.soft_irq & 0x1) != 0

	def _apply_wstrb(self, current_value: int, data: int, wstrb: int) -> int:
		data_bytes = list((data & 0xFFFF_FFFF).to_bytes(4, byteorder='big'))
		current_bytes = list((current_value & 0xFFFF_FFFF).to_bytes(4, byteorder='big'))
		for i in range(4):
			if (wstrb >> i) & 0x1:
				current_bytes[3 - i] = data_bytes[3 - i]
		return int.from_bytes(current_bytes, byteorder='big', signed=False)

	def _write_irq_reg(self, align_address: int, wstrb: int, data: int) -> bool:
		offset = align_address - self.base_addr
		if offset == IRQ_EXT_ENABLE_OFFSET:
			self.ext_irq_enable = self._apply_wstrb(self.ext_irq_enable, data, wstrb)
			return True
		if offset == IRQ_EXT_RAW_OFFSET:
			return True
		if offset == IRQ_SOFT_OFFSET:
			self.soft_irq = self._apply_wstrb(self.soft_irq, data, wstrb) & 0x1
			return True
		if offset == IRQ_EXT_PENDING_OFFSET:
			clear_mask = self._apply_wstrb(0, data, wstrb)
			self.ext_irq_pending &= ~clear_mask
			self.ext_irq_pending &= 0xFFFF_FFFF
			return True
		return False

	def _read_irq_reg(self, align_address: int):
		offset = align_address - self.base_addr
		if offset == IRQ_EXT_ENABLE_OFFSET:
			return self.ext_irq_enable
		if offset == IRQ_EXT_RAW_OFFSET:
			return self.ext_irq_sources
		if offset == IRQ_SOFT_OFFSET:
			return self.soft_irq & 0x1
		if offset == IRQ_EXT_PENDING_OFFSET:
			return self.ext_irq_pending
		return None

	def dump_registers(self):
		"""
		打印所有寄存器的值（调试用）
		"""
		print(f"\n{'='*60}")
		print(f"Control Register Dump (Base: 0x{self.base_addr:08X})")
		print(f"{'='*60}")
		for i, val in enumerate(self.registers):
			addr = self.base_addr + i * 4
			print(f"Reg[{i:3d}] @ 0x{addr:08X}: 0x{val:08X} ({val})")
		print(f"{'='*60}")
		print(f"Total reads: {self.read_count}, Total writes: {self.write_count}")
		print(f"{'='*60}\n")


if __name__ == "__main__":
	# 测试代码
	print("Testing CtrlReg module...")
	
	# 创建一个有16个寄存器的控制寄存器组
	ctrlreg = CtrlReg(depth=16, base_addr=0x7000_0000)
	
	print("\n1. Testing write operations:")
	# 测试写入
	ctrlreg.write_cpu(en=True, wstrb=0xF, address=0x7000_0000, data=0x1234_5678)
	ctrlreg.write_cpu(en=True, wstrb=0xF, address=0x7000_0004, data=0xABCD_EF00)
	ctrlreg.write_cpu(en=True, wstrb=0xF, address=0x7000_0008, data=0xDEAD_BEEF)
	
	# 测试部分字节写入
	print("\n2. Testing partial byte write (wstrb=0x3, low 2 bytes):")
	ctrlreg.write_cpu(en=True, wstrb=0x3, address=0x7000_000C, data=0x1111_2222)
	
	print("\n3. Testing read operations:")
	# 测试读取
	val0 = ctrlreg.read_cpu(en=True, address=0x7000_0000)
	val1 = ctrlreg.read_cpu(en=True, address=0x7000_0004)
	val2 = ctrlreg.read_cpu(en=True, address=0x7000_0008)
	val3 = ctrlreg.read_cpu(en=True, address=0x7000_000C)
	
	print(f"  Reg[0]: 0x{val0:08X} (expected: 0x12345678)")
	print(f"  Reg[1]: 0x{val1:08X} (expected: 0xABCDEF00)")
	print(f"  Reg[2]: 0x{val2:08X} (expected: 0xDEADBEEF)")
	print(f"  Reg[3]: 0x{val3:08X} (expected: 0x00002222)")
	
	# 测试直接访问
	print("\n4. Testing direct register access:")
	ctrlreg.set_register(5, 0xCAFE_BABE)
	val5 = ctrlreg.get_register(5)
	print(f"  Reg[5]: 0x{val5:08X} (expected: 0xCAFEBABE)")
	
	# 打印所有寄存器
	print("\n5. Dumping all registers:")
	ctrlreg.dump_registers()
	
	# 测试错误情况
	print("\n6. Testing error conditions:")
	try:
		ctrlreg.read_cpu(en=True, address=0x7000_0100)  # 超出范围
		print("  ❌ Should have raised error for out of range")
	except ValueError as e:
		print(f"  ✅ Correctly caught error: {e}")
	
	print("\n🎉 All CtrlReg tests completed!")
