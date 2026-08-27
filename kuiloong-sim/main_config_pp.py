# 这个文件是模仿夔龙仿真的内容
# 加入了sram乒乓的内容
# RISCV CPU
from src.Spirit import Spirit_Emulator
from src.UART import UART_Emulator
# Heterogeneous devices
from src.VEU.VEU import VEU
from src.SAU.SAU import SAU
from src.SRAM.SRAM import SramSp
from src.SRAM.CTRLREG import CtrlReg
from src.FLASH.FLASH import FlashSp
from src.DMA.DMA import DmaController
from src.Bus.bus import csr_bus
# Simulator tools
from config.config_pp import SimulatorConfig as DefaultSimulatorConfig
from config.config_ppbak import SimulatorConfig as FixSimulatorConfig
from tools.run_time import SimulatorTime
from tools.step_pc import REDC, RESETC, GREENC, YELLOWC, BLUEC, MAGENTAC
from tools.step_pc import step_debug, debug_print, debugpc
# Python tools
import os
import logging
import argparse
from collections import defaultdict
from typing import Callable, Union


SimulatorConfig = Union[DefaultSimulatorConfig, FixSimulatorConfig]


def get_config_class(mode: str) -> Callable[..., SimulatorConfig]:
	if mode == 'default':
		return FixSimulatorConfig
	if mode == 'fix':
		return DefaultSimulatorConfig
	raise ValueError(f"Unknown config mode: {mode}")


def build_config_from_args(args: argparse.Namespace) -> SimulatorConfig:
	config_class = get_config_class(args.mode)
	if args.case == 'gcc_backend':
		return config_class()
	return config_class(
		log_file = f"{args.logpath}/main.log",
		gcc_log = f"{args.logpath}/gcc_backend.log",
		trace_log = f"{args.logpath}/trace.log",
		veu_log = f"{args.logpath}/veu_running.log",
		firmware_file = f"firmware/{args.case}/firmware.txt",
		instruction_file = f"firmware/{args.case}/instruction.hex",
		memorya_file = f"firmware/{args.case}/globala.hex",
		memoryb_file = f"firmware/{args.case}/globalb.hex",
		flash_file= f"firmware/{args.case}/flash.hex",
	)


def sim(config: SimulatorConfig, logger: logging.Logger):
	# log start
	logger.info("program start running!")
	# 创建日志目录
	os.makedirs(os.path.dirname(config.trace_log), exist_ok=True)
	with open(config.trace_log, "w") as f:
		pass
	trace_log_file = open(config.trace_log, "a+", buffering=64 * 1024) if config.spiritverbose else None

	logger.info("program start init!")
	# cpu init
	spirit = Spirit_Emulator.Spirit()
	spirit.log_init("log/spirit_emulator.log") if config.spiritverbose else None
	spirit.verbose = False
	spirit.use_one_sram = False
	spirit.INST_START_ADDR_INIT = config.INST_START_ADDR
	spirit.DATA_START_ADDR_INIT = config.DATAA_START_ADDR
	spirit.UART_BASEADDR_INIT = config.UART_START_ADDR
	spirit.emulator_init()
	current_cpu_cnt = 0
	last_cpu_cnt = 0
	pc_profile_file = os.environ.get("KUILOONG_PC_PROFILE_FILE")
	pc_profile_counts = defaultdict(int) if pc_profile_file else None
	pc_profile_cycles = defaultdict(int) if pc_profile_file else None

	# config uart output file
	uart = UART_Emulator.UART()
	uart.BASE_ADDRESS = config.UART_START_ADDR
	uart.set_file_name(config.gcc_log)
	uart.init()
	uart.clean()

	# veu init
	veu = VEU(1, config.veu_width, unit_debug=config.veu_debug, log_file=config.veu_log)

	# sau init
	sau = SAU(1, config.sau_width, unit_debug=config.sau_debug)

	# mem unit init
	flash = FlashSp(width=config.flash_width, depth=config.flash_depth, base_addr=config.flash_baseaddr, inputfile=config.flash_file)

	sram_ins =SramSp(width=config.sram_ins_width, depth=config.sram_ins_depth, base_addr=config.sram_ins_baseaddr, inputfile=config.instruction_file)

	sram1 = SramSp(width=config.sram_width, depth=config.sram_1_depth, base_addr=config.sram_1_baseaddr, burst_bytes=config.sram_1_burst_bytes, inputfile=config.memorya_file)

	sram2 = SramSp(width=config.sram_width, depth=config.sram_2_depth, base_addr=config.sram_2_baseaddr, burst_bytes=config.sram_2_burst_bytes, inputfile=config.memoryb_file)

	sram3 = SramSp(width=config.sram_width, depth=config.sram_3_depth, base_addr=config.sram_3_baseaddr, burst_bytes=config.sram_3_burst_bytes, inputfile=None)

	ctrlreg = CtrlReg(depth=config.ctrlreg_depth, base_addr=config.ctrlreg_baseaddr)
	
	# pre-compute address ranges for data srams (inclusive start, exclusive end)
	sram_ranges = [
		(sram1.base_addr, sram1.base_addr + sram1.height * sram1.bytes, sram1),
		(sram2.base_addr, sram2.base_addr + sram2.height * sram2.bytes, sram2),
		(sram3.base_addr, sram3.base_addr + sram3.height * sram3.bytes, sram3),
	]
	flash_start = flash.base_addr
	flash_end = flash.base_addr + flash.height * flash.bytes
	data_sram_row_bytes = sram1.bytes

	def is_flash_addr(addr: int) -> bool:
		return flash_start <= addr < flash_end

	def make_zero_burst(burst_count: int, kernel: int):
		return [[0] * data_sram_row_bytes for _ in range(burst_count * kernel)]

	def record_access(access_summary, access_name: str, start_addr: int, size: int):
		if size <= 0:
			return
		access_summary.setdefault(access_name, []).append((start_addr, start_addr + size - 1))

	def record_burst_accesses(access_summary, access_name: str, start_addr: int, stride: int, burst_count: int, kernel: int, item_bytes: int):
		if item_bytes <= 0:
			return
		for i in range(burst_count):
			burst_start_addr = start_addr + i * stride
			for j in range(kernel):
				record_access(access_summary, access_name, burst_start_addr + j * item_bytes, item_bytes)

	def select_data_sram(addr: int, warn: bool = True):
		for start, end, target in sram_ranges:
			if start <= addr < end:
				return target
		if warn and not (
			is_flash_addr(addr)
			or addr == uart.BASE_ADDRESS
			or (addr & 0xFFFF_FF00) == dma.base_addr
			or (addr & 0xFFFF_F000) == ctrlreg.base_addr
		):
			logger.warning(f"Address {hex(addr)} does not belong to any SRAM range.")
		return None

	def read_data_sram_byte(addr: int) -> int:
		target_sram = select_data_sram(addr, warn=False)
		if target_sram is None:
			raise ValueError(f"SRAM dump address {hex(addr)} does not belong to any data SRAM range")

		row_index = (addr - target_sram.base_addr) // target_sram.bytes
		byte_offset = (addr - target_sram.base_addr) % target_sram.bytes
		if row_index < 0 or row_index >= target_sram.height:
			raise ValueError(f"SRAM dump address {hex(addr)} row {row_index} out of range")

		# CPU byte address N is stored at the mirrored index used by SramSp.write_cpu().
		return target_sram.data[row_index][target_sram.bytes - 1 - byte_offset] & 0xFF

	def read_data_sram_u32_le(addr: int) -> int:
		value = 0
		for i in range(4):
			value |= read_data_sram_byte(addr + i) << (8 * i)
		return value

	def dump_data_sram_from_env():
		dump_file = os.environ.get("KUILOONG_SRAM_DUMP_FILE")
		dump_addr = os.environ.get("KUILOONG_SRAM_DUMP_ADDR")
		dump_ptr_addr = os.environ.get("KUILOONG_SRAM_DUMP_PTR_ADDR")
		dump_bytes = os.environ.get("KUILOONG_SRAM_DUMP_BYTES")
		if not dump_file and not dump_addr and not dump_ptr_addr and not dump_bytes:
			return
		if not dump_file or not dump_bytes or (not dump_addr and not dump_ptr_addr):
			logger.warning("Incomplete KUILOONG_SRAM_DUMP_* env, skipping SRAM dump")
			return

		try:
			byte_count = int(dump_bytes, 0)
			ptr_source_addr = int(dump_ptr_addr, 0) if dump_ptr_addr else None
			start_addr = read_data_sram_u32_le(ptr_source_addr) if ptr_source_addr is not None else int(dump_addr, 0)
		except ValueError as exc:
			logger.warning(f"Invalid KUILOONG_SRAM_DUMP_* env: {exc}")
			return
		if byte_count < 0:
			logger.warning(f"Invalid KUILOONG_SRAM_DUMP_BYTES={byte_count}, skipping SRAM dump")
			return
		if start_addr == 0 and byte_count > 0:
			logger.warning("SRAM dump pointer is null, skipping SRAM dump")
			return

		try:
			os.makedirs(os.path.dirname(dump_file) or ".", exist_ok=True)
			with open(dump_file, "w", encoding="utf-8") as f:
				if ptr_source_addr is not None:
					f.write(f"ptr_addr\t0x{ptr_source_addr:08x}\n")
				f.write(f"addr\t0x{start_addr:08x}\n")
				f.write(f"bytes\t{byte_count}\n")
				f.write("index\tsigned\tunsigned\n")
				for i in range(byte_count):
					unsigned = read_data_sram_byte(start_addr + i)
					signed = unsigned - 256 if unsigned >= 128 else unsigned
					f.write(f"{i}\t{signed}\t{unsigned}\n")
			logger.info(f"SRAM dump wrote {byte_count} bytes from 0x{start_addr:08x} to {dump_file}")
		except Exception as exc:
			logger.warning(f"Failed to dump SRAM output: {exc}")

	# DMA unit init
	dma = DmaController(unit_id=5, flash=flash, srams=[sram1, sram2, sram3], base_addr=config.dma_baseaddr, log_transfer_summary=True)

	# csr bus init
	csr = csr_bus()

	# 初始化时间统计模块
	run_time = SimulatorTime()

	logger.info("program init over!")

	"""  spirit.peripherals_req
	1: ready to write peripherals
	2: ready to read peripherals
	3: finish writed peripherals
	4: ready to write and read csr bus
	5: finish writed csr bus
	"""
	while 1:
		# 指令级循环
		while spirit.trap != 1:
			# 获取当前指令，并送入cpu
			pc = spirit.get_current_pc()
			profile_cycle_before = spirit.get_csr(1) if pc_profile_file else 0
			pc_intruction_lsb_int = int.from_bytes(sram_ins.read(True,pc), byteorder='big')
			pc_instruction_msb_int = int.from_bytes(sram_ins.read(True,pc+4), byteorder='big')
			spirit.set_instr(pc_instruction_msb_int, pc_intruction_lsb_int)
			spirit.emulate()
			if pc_profile_file:
				pc_profile_counts[pc] += 1
				pc_profile_cycles[pc] += spirit.get_csr(1) - profile_cycle_before
			# debugpc(pc, target_pc=0x152a, action='print', log_message='read str value', logger=logger)

			# log当前指令的pc，并在终端显示更新
			last_cpu_cnt = current_cpu_cnt
			current_cpu_cnt = spirit.get_csr(0)
			if current_cpu_cnt % 1000 == 0:
				print(f"\r[Running] PC: {hex(pc):12s}  CNT: {current_cpu_cnt:10d}", end='', flush=True)
			# logger.info(f"🐱--cpu current cnt is: {current_cpu_cnt}, last cnt is: {last_cpu_cnt}, now_pc_is: {hex(pc)}, dbus req is:{spirit.peripherals_req}")

			# run extra devices 外设
			if (spirit.peripherals_req == 1) | (spirit.peripherals_req == 2):
				# (1)write device // (2)read device
				if (spirit.get_peripherals_bus_addr() & 0xFFFF_0000) == uart.BASE_ADDRESS:
					# 针对 uart 的读写操作
					uart.set_peripherals_bus_enable(spirit.get_peripherals_bus_enable())
					uart.set_peripherals_bus_wstrb(spirit.get_peripherals_bus_wstrb())
					uart.set_peripherals_bus_addr(spirit.get_peripherals_bus_addr() & 0xFF)
					uart.set_peripherals_bus_wdata(spirit.get_peripherals_bus_wdata())
					uart.run()
					spirit.set_peripherals_bus_rdata(uart.get_peripherals_bus_rdata())

					# finish once operation
					spirit.peripherals_req = 3
					logger.debug(f"--uart address: {hex(spirit.get_peripherals_bus_addr())}, wstrb: {spirit.get_peripherals_bus_wstrb()}, wdata: {hex(spirit.get_peripherals_bus_wdata())}")

					# log printf 函数的信息
					# logger.debug(f"--uart address: {hex(uart.get_peripherals_bus_addr())}, wstrb: {uart.get_peripherals_bus_wstrb()}, wdata: {hex(uart.get_peripherals_bus_wdata())}")

				elif select_data_sram(spirit.get_peripherals_bus_addr(), warn=False) is not None:
					# 收集 cpu2sram 的读写信息 (包括 sram1, sram2, sram3)
					sram_cpu_en = spirit.get_peripherals_bus_enable()
					sram_cpu_wstrb = spirit.get_peripherals_bus_wstrb()
					sram_cpu_addr = spirit.get_peripherals_bus_addr()
					sram_cpu_wdata = spirit.get_peripherals_bus_wdata()
					if(sram_cpu_en == 1 and sram_cpu_addr == 0x2003c530):
						pass

					# 通过地址选择对应的 SRAM
					target_sram = select_data_sram(sram_cpu_addr, warn=False)
					sram_cpu_rdata = target_sram.read_cpu(sram_cpu_en, sram_cpu_addr)
					spirit.set_peripherals_bus_rdata(sram_cpu_rdata)
					target_sram.write_cpu(sram_cpu_en, sram_cpu_wstrb, sram_cpu_addr, sram_cpu_wdata)

					# finish once operation
					spirit.peripherals_req = 3
					logger.debug(f"--sram address: {hex(spirit.get_peripherals_bus_addr())}, wstrb: {spirit.get_peripherals_bus_wstrb()}, wdata: {hex(spirit.get_peripherals_bus_wdata())}, rdata: {hex(sram_cpu_rdata)}, pc: {hex(pc)}")

				elif is_flash_addr(spirit.get_peripherals_bus_addr()):
					# 收集 cpu2flash 的读写信息
					flash_cpu_en = spirit.get_peripherals_bus_enable()
					flash_cpu_wstrb = spirit.get_peripherals_bus_wstrb()
					flash_cpu_addr = spirit.get_peripherals_bus_addr()
					# 进行读写操作
					spirit.set_peripherals_bus_rdata(flash.read_cpu(flash_cpu_en, flash_cpu_addr))
					flash.write_cpu(flash_cpu_en, flash_cpu_wstrb, flash_cpu_addr, spirit.get_peripherals_bus_wdata())
					# finish once operation
					spirit.peripherals_req = 3
					logger.debug(f"--flash address: {hex(spirit.get_peripherals_bus_addr())}, wstrb: {spirit.get_peripherals_bus_wstrb()}, wdata: {hex(spirit.get_peripherals_bus_wdata())}")

				elif(spirit.get_peripherals_bus_addr() & 0xFFFF_FF00) == dma.base_addr:
					# 收集 cpu2dma 的读写信息
					dma.set_peripherals_bus_enable(spirit.get_peripherals_bus_enable())
					dma.set_peripherals_bus_wstrb(spirit.get_peripherals_bus_wstrb())
					dma.set_peripherals_bus_addr(spirit.get_peripherals_bus_addr())
					# 读写--先处理寄存器，再回读本次访问结果
					dma.set_peripherals_bus_wdata(spirit.get_peripherals_bus_wdata())

					# 执行操作
					dma.set_ctrl_reg()
					spirit.set_peripherals_bus_rdata(dma.get_peripherals_bus_rdata())

					# finish once operation
					spirit.peripherals_req = 3
					logger.debug(f"--dma address: {hex(spirit.get_peripherals_bus_addr())}, wstrb: {spirit.get_peripherals_bus_wstrb()}, wdata: {hex(spirit.get_peripherals_bus_wdata())}")
				
				elif(spirit.get_peripherals_bus_addr() & 0xFFFF_F000) == ctrlreg.base_addr:
					# 收集 cpu2ctrlreg 的读写信息
					logger.debug(f"--ctrlreg address: {hex(spirit.get_peripherals_bus_addr())}, wstrb: {spirit.get_peripherals_bus_wstrb()}, wdata: {hex(spirit.get_peripherals_bus_wdata())}")
					ctrlreg_cpu_en = spirit.get_peripherals_bus_enable()
					ctrlreg_cpu_wstrb = spirit.get_peripherals_bus_wstrb()
					ctrlreg_cpu_addr = spirit.get_peripherals_bus_addr()
					ctrlreg_cpu_wdata = spirit.get_peripherals_bus_wdata()

					# 读写操作
					ctrlreg_cpu_rdata = ctrlreg.read_cpu(ctrlreg_cpu_en, ctrlreg_cpu_addr)
					spirit.set_peripherals_bus_rdata(ctrlreg_cpu_rdata)
					ctrlreg.write_cpu(ctrlreg_cpu_en, ctrlreg_cpu_wstrb, ctrlreg_cpu_addr, ctrlreg_cpu_wdata)

					# finish once operation
					spirit.peripherals_req = 3
				
				else:
					# 未知地址访问，返回 0 并标记完成，避免卡死
					logger.warning(f"🐱--Unknown peripheral address: {hex(spirit.get_peripherals_bus_addr())}, returning 0")
					
					# 写会一个错误 0
					spirit.set_peripherals_bus_rdata(0)
					spirit.peripherals_req = 3

			# run the csr Heterogeneous device
			elif spirit.peripherals_req == 4:  # write and read csr
				# -----------------  run the Heterogeneous (veu)  --------------------------
				if (spirit.get_csr_bus_addr() & 0xF00) == 0x100:
					# 1.接收csr
					csr.csr_re = spirit.get_csr_bus_re()
					csr.csr_we = spirit.get_csr_bus_we()
					csr.csr_write_type = spirit.get_csr_bus_write_type()
					csr.csr_addr = spirit.get_csr_bus_addr() & 0xF0F
					csr.csr_wdata1 = spirit.get_csr_bus_wdata1()
					csr.csr_wdata2 = spirit.get_csr_bus_wdata2()
					csr.csr_vestart = spirit.get_csr_bus_vestart()
					# 2.读取csr
					csr.csr_rdata = veu.get_csr(csr.csr_addr)
					spirit.set_csr_bus_rdata(csr.csr_rdata)
					# 3.写入csr
					veu.set_csr(csr_en=csr.csr_we,
								operation=csr.csr_write_type,
								csr_addr=csr.csr_addr,
								csr_wdata1=csr.csr_wdata1,
								csr_wdata2=csr.csr_wdata2,
								csr_status=csr.csr_vestart)
					# log csr read and write
					logger.info(f"🐱--VEU now_pc: {hex(pc)}, csr: {csr}")
					# 4.获取工作信号
					running = veu.get_csr(veu.csr_addr.VEU_STATUS)
					veu_access_summary = {
						"read_raddr1": [],
						"read_raddr2": [],
						"write_waddr": [],
					}
					veu_invalid_summary = {
						"read_raddr1": [],
						"read_raddr2": [],
						"write_waddr": [],
					}
					# 5.硬件循环 （running = 1）
					while (running & 0x1) != 0:
						# 更新status和config寄存器
						veu.update_status()
						veu.update_config()
						# 读取
						if veu.config.scalar_enable:
							veu.update_input_buffer1([0] * data_sram_row_bytes)
						else:
							target_sram = select_data_sram(veu.csr.raddr1)
							if target_sram == None:
								# raddr1地址无效，输入全0
								record_access(veu_invalid_summary, "read_raddr1", veu.csr.raddr1, 1)
							else:
								record_access(veu_access_summary, "read_raddr1", veu.csr.raddr1, target_sram.bytes)
								veu.update_input_buffer1(target_sram.read(True,veu.csr.raddr1))
						target_sram = select_data_sram(veu.csr.raddr2)
						if target_sram == None:
							# raddr2地址无效，输入全0
							record_access(veu_invalid_summary, "read_raddr2", veu.csr.raddr2, 1)
						else:
							record_access(veu_access_summary, "read_raddr2", veu.csr.raddr2, target_sram.bytes)
							veu.update_input_buffer2(target_sram.read(True,veu.csr.raddr2))
						# 运行指令
						veu.run()
						# 写回
						if veu.config.write_back:
							target_sram = select_data_sram(veu.csr.waddr)
							if target_sram == None:
								# waddr地址无效，跳过写回
								record_access(veu_invalid_summary, "write_waddr", veu.csr.waddr, 1)
							else:
								# veu 写入数据
								record_access(veu_access_summary, "write_waddr", veu.csr.waddr, target_sram.bytes)
								target_sram.write(True, veu.sram_wstrb, veu.csr.waddr, veu.output_buffer.bank)
							# 修补操作
							veu.repair_backward()

						# 累计计算运行时间
						vector_len = 128
						running_time = vector_len // 128 * 4.5
						run_time.accumulate_veu_time(running_time)

						# 更新状态寄存器
						running = veu.csr.status
					veu.log_memory_access_summary(pc, veu_access_summary, veu_invalid_summary)

				# -----------------  run the Heterogeneous (sau)  --------------------------
				elif (spirit.get_csr_bus_addr() & 0xF00) == 0x200:
					# 1.接收csr
					csr.csr_re = spirit.get_csr_bus_re()
					csr.csr_we = spirit.get_csr_bus_we()
					csr.csr_write_type = spirit.get_csr_bus_write_type()
					csr.csr_addr = spirit.get_csr_bus_addr() & 0xF0F
					csr.csr_wdata1 = spirit.get_csr_bus_wdata1()
					csr.csr_wdata2 = spirit.get_csr_bus_wdata2()
					# 2.读取csr
					csr.csr_rdata = sau.get_csr(csr.csr_addr)
					spirit.set_csr_bus_rdata(csr.csr_rdata)
					# 3、写入 csr 缓存区
					sau.set_csr(csr_en=csr.csr_we, 
				 				operation=csr.csr_write_type, 
								csr_addr=csr.csr_addr, 
								csr_wdata1=csr.csr_wdata1, 
								csr_wdata2=csr.csr_wdata2)

					# log csr read and write
					logger.info(f"🐱--SAU now_pc: {hex(pc)}, csr: {csr}")
					# 4、获取工作信号
					running = sau.status.running
					sau_access_summary = {
						"read_a": [],
						"read_b": [],
						"read_c": [],
						"write_d": [],
					}
					sau_invalid_summary = {
						"read_a": [],
						"read_b": [],
						"read_c": [],
						"write_d": [],
					}
					# 5.硬件循环 （running = 1）
					while running:
						# 更新寄存器
						sau.update_status()

						# burst读数据
						target_sram = select_data_sram(sau.status.A_address)
						if target_sram is None:
							logger.warning(f"A_address={hex(sau.status.A_address)} not in any SRAM range, filling A matrix with zeros")
							record_burst_accesses(sau_invalid_summary, "read_a", sau.status.A_address, sau.status.A_step, sau.status.A_count, sau.status.A_kernel, sau.status.A_bytes)
							sau.update_input_m1(make_zero_burst(sau.status.A_count, sau.status.A_kernel))
						else:
							record_burst_accesses(sau_access_summary, "read_a", sau.status.A_address, sau.status.A_step, sau.status.A_count, sau.status.A_kernel, sau.status.A_bytes)
							sau.update_input_m1(target_sram.read_burst(True, sau.status.A_address, sau.status.A_step, sau.status.A_count, sau.status.A_kernel, sau.status.A_bytes))
						target_sram = select_data_sram(sau.status.B_address)
						if target_sram is None:
							logger.warning(f"B_address={hex(sau.status.B_address)} not in any SRAM range, filling B matrix with zeros")
							record_burst_accesses(sau_invalid_summary, "read_b", sau.status.B_address, sau.status.B_step, sau.status.B_count, sau.status.B_kernel, sau.status.B_bytes)
							sau.update_input_m2(make_zero_burst(sau.status.B_count, sau.status.B_kernel))
						else:
							record_burst_accesses(sau_access_summary, "read_b", sau.status.B_address, sau.status.B_step, sau.status.B_count, sau.status.B_kernel, sau.status.B_bytes)
							sau.update_input_m2(target_sram.read_burst(True, sau.status.B_address, sau.status.B_step, sau.status.B_count, sau.status.B_kernel, sau.status.B_bytes))
						if sau.config.work_mode in {1, 2}:
							target_sram = select_data_sram(sau.status.C_address)
							if target_sram == None:
								# C地址无效，输入全0
								logger.warning(f"C_address={hex(sau.status.C_address)} not in any SRAM range, filling C matrix with zeros")
								record_burst_accesses(sau_invalid_summary, "read_c", sau.status.C_address, sau.status.C_step, sau.status.C_count, sau.status.C_kernel, sau.status.C_bytes)
								sau.update_input_m3(make_zero_burst(sau.status.C_count, sau.status.C_kernel))
							else:
								# 读取C矩阵
								record_burst_accesses(sau_access_summary, "read_c", sau.status.C_address, sau.status.C_step, sau.status.C_count, sau.status.C_kernel, sau.status.C_bytes)
								sau.update_input_m3(target_sram.read_burst(True, sau.status.C_address, sau.status.C_step, sau.status.C_count, sau.status.C_kernel, sau.status.C_bytes))
						else:
							sau.update_input_m3(make_zero_burst(sau.status.C_count, sau.status.C_kernel))
							

						# 执行一次 systolic array 的 flow
						sau.run()

						# 写回结果
						if sau.status.flow_i >= sau.config.flow_loop_times:
							# burst写数据
							target_sram = select_data_sram(sau.status.D_address)
							if target_sram == None:
								# waddr地址无效，跳过写回
								record_burst_accesses(sau_invalid_summary, "write_d", sau.status.D_address, sau.status.D_step, sau.status.D_count, sau.status.D_kernel, data_sram_row_bytes)
							else:
								# burst写
								record_burst_accesses(sau_access_summary, "write_d", sau.status.D_address, sau.status.D_step, sau.status.D_count, sau.status.D_kernel, target_sram.bytes)
								target_sram.write_burst(
									True,
									sau.status.D_wstrb,
									sau.status.D_address,
									sau.status.D_step,
									sau.status.D_count,
									sau.output_matrix.matrix,
									sau.status.D_kernel,
								)
							# 写回后修补操作
							sau.repair_backward()

							# 累计计算运行时间
							running_time = sau.total_time
							run_time.accumulate_sau_time(running_time)
						
						# 更新运行状态寄存器
						running = sau.status.running
					sau.log_memory_access_summary(pc, sau_access_summary, sau_invalid_summary)

				spirit.peripherals_req = 5
			if spirit.trap == 1 or spirit.trap == 2:
				# asm("ebreak") debug command
				while 1:
					command = input(REDC + "wait your command:" + RESETC)
					if command == 's' or command == 'step':
						debug_print("exec step command!", GREENC)
						pc_value = hex(spirit.get_current_pc())[2:]
						step_debug(config.firmware_file, pc_value)
						spirit.trap = 2
						break
					elif command == 'c' or command == 'continue':
						debug_print("exec continue command!", GREENC)
						spirit.trap = 0
						break
					elif command == 'b' or command == 'break out':
						debug_print("exect and calculation time!", GREENC)
						spirit.trap = 1
						break
					elif command == 'vt' or command == 'verbosetrue':
						spirit.verbose = True
						debug_print("set verbose True!", GREENC)
					elif command == 'vf' or command == 'verbosefalse':
						spirit.verbose = False
						debug_print("set verbose False!", GREENC)
					elif command == 'e' or command == 'exit' or command == 'q' or command == 'quit':
						debug_print("exit by python!\n", GREENC)
						break
					elif command == 'g' or command == 'getsram':
						debug_print("exec getsram command!", GREENC)
						while 1:
							str_addr = input("please input addr:")
							decimal_addr = int(str_addr, 16)
							# debug_sram_data = spirit.get_sram(decimal_addr)
							debug_sram_data = sram1.read_cpu(en=1, address=decimal_addr)
							debug_print("sram[" + hex(decimal_addr & 0xFFFFFFFC) + "]: " + hex(debug_sram_data), GREENC)
							whetherbreak = input("exit or continue:")
							if (whetherbreak == "e" or whetherbreak == "exit" or whetherbreak == 'q' or whetherbreak == 'quit'):
								break
					else:
						debug_print("get a error command!\n", YELLOWC)

			# check ctrlreg for exit or pause simulation
			if ctrlreg.get_register(1) == 0x2:
				logger.info(f"--ctrlreg address: 0x{ctrlreg.base_addr + 4:08X}, wstrb: 15, wdata: 0x2 (line:{ctrlreg.write_count + ctrlreg.read_count} [main_config_pp.py]\n")
				dump_data_sram_from_env()
				logger.info(f"Exit by ctrlreg! Software Simulation done!\n")
				break  # exit with done
			elif ctrlreg.get_register(1) == 0x4:
				logger.info(f"--ctrlreg address: 0x{ctrlreg.base_addr + 4:08X}, wstrb: 15, wdata: 0x1 (line:{ctrlreg.write_count + ctrlreg.read_count} [main_config_pp.py]\n")
				dump_data_sram_from_env()
				logger.info(f"Exit by ctrlreg! Software Simulation error!\n")
				break  # exit with error

			# Keep tracing off the hot path unless it was explicitly requested.
			if trace_log_file is not None:
				trace_pc_bits = spirit.get_current_pc()
				trace_log_file.write(f"{trace_pc_bits:08x}\n")
		break
	if trace_log_file is not None:
		trace_log_file.close()
	# 5、打印运行时间
	cpu_runtime = spirit.get_csr(1)
	run_time.accumulate_cpu_time(cpu_runtime)
	run_time.print_run_time()
	if pc_profile_file:
		os.makedirs(os.path.dirname(pc_profile_file) or ".", exist_ok=True)
		with open(pc_profile_file, "w", encoding="utf-8") as profile_file:
			profile_file.write("pc\tcount\tcpu_cycles\n")
			for pc in sorted(pc_profile_counts):
				profile_file.write(f"0x{pc:08x}\t{pc_profile_counts[pc]}\t{pc_profile_cycles[pc]}\n")
	veu.flush_memory_access_summary()
	sau.flush_memory_access_summary()


def main():
	# 命令行读取firmware的case参数
	parser = argparse.ArgumentParser(description="Kuiloong Simulator Main Config")
	parser.add_argument('--case', type=str, default='gcc_backend', help='Specify the simulation case to run')
	parser.add_argument('--mode', default='default', choices=['default','fix'], help='Select config_pp(default) or config_ppbak(fix)')
	parser.add_argument('--log', default='warning', choices=['debug','info','warning','error','critical'])
	parser.add_argument('--logpath', default='log/test', help='Specify the log file path')
	parser.add_argument('--veulog', default=None, help='Specify the VEU log file path')
	args = parser.parse_args()
	print(f"Running simulation case: {args.case}, mode: {args.mode}")

	# 1\根据case参数选择不同的配置文件
	config = build_config_from_args(args)
	if args.veulog is not None:
		config.veu_log = args.veulog
	# 2\设置日志等级
	# logging level：DEBUG, INFO, WARNING, ERROR, CRITICAL
	level_name = args.log.upper()
	log_level = getattr(logging, level_name)
	
	logger= logging.getLogger("main_config_pp")
	logger.setLevel(log_level)
	logger.propagate = False  # 阻止日志传播到root logger，避免输出到控制台
	
	if not logger.handlers:
		# 创建日志目录
		os.makedirs(os.path.dirname(config.log_file), exist_ok=True)
		fh = logging.FileHandler(config.log_file, mode='w', encoding='utf-8')
		fh.setLevel(log_level)  # 同时设置handler的级别
		fh.setFormatter(logging.Formatter('[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]'))
		logger.addHandler(fh)
	else:
		# 如果handler已存在，也要更新其级别
		for handler in logger.handlers:
			handler.setLevel(log_level)

	# 3\运行仿真
	sim(config=config, logger=logger)


if __name__ == "__main__":
	main()
