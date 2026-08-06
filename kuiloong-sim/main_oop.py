"""Object-oriented wrapper for the Kuiloong simulator pipeline."""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from typing import Optional

from src.DMA.DMA import DmaController
from src.FLASH.FLASH import FlashSp
from src.SAU.SAU import SAU
from src.SRAM.SRAM import SramSp
from src.Spirit import Spirit_Emulator
from src.UART import UART_Emulator
from src.VEU.VEU import VEU
from config.config_flash import SimulatorConfig
from tools.run_time import SimulatorTime
from tools.step_pc import GREENC, REDC, RESETC, YELLOWC, debug_print, step_debug


# logging level: DEBUG, INFO, WARNING, ERROR, CRITICAL
logger = logging.getLogger("main_config_pp")
logger.setLevel(logging.INFO)
if not logger.handlers:
	fh = logging.FileHandler("log/main_running.log", mode="w", encoding="utf-8")
	fh.setFormatter(
		logging.Formatter("[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]")
	)
	logger.addHandler(fh)


@dataclass
class CSRBus:
	csr_re: int = 0
	csr_we: int = 0
	csr_write_type: int = 0
	csr_addr: int = 0
	csr_wdata1: int = 0
	csr_wdata2: int = 0
	csr_rdata: int = 0
	csr_vestart: int = 0


class SimulatorApp:
	"""Encapsulates simulator setup and execution."""

	def __init__(self, config: SimulatorConfig, log: Optional[logging.Logger] = None):
		self.config = config
		self.log = log or logger
		self.trace_log_path = config.trace_log
		self.asm_file_path = config.firmware_file

		self.run_time = SimulatorTime()
		self.csr = CSRBus()

		self.spirit: Optional[Spirit_Emulator.Spirit] = None
		self.uart: Optional[UART_Emulator.UART] = None
		self.veu: Optional[VEU] = None
		self.sau: Optional[SAU] = None
		self.sram_ins: Optional[SramSp] = None
		self.sram_data: Optional[SramSp] = None
		self.flash: Optional[FlashSp] = None
		self.dma: Optional[DmaController] = None

		self.current_cpu_cnt = 0
		self.last_cpu_cnt = 0

	def initialize(self) -> None:
		self._clear_trace_log()
		self._init_cpu()
		self._init_uart()
		self._init_vector_units()
		self._init_memory()
		self._init_dma()

	def run(self) -> None:
		self.log.info("program start running!")
		while True:
			while self.spirit.trap != 1:
				pc = self._fetch_and_step_cpu()
				self._log_cpu_progress(pc)
				self._dispatch_bus_requests(pc)
				self._append_trace(pc)
				if self._needs_debug():
					self._debug_loop()
			break
		self._finalize_time()

	def _clear_trace_log(self) -> None:
		with open(self.trace_log_path, "w") as trace_log:
			trace_log.write("")

	def _init_cpu(self) -> None:
		self.spirit = Spirit_Emulator.Spirit()
		self.spirit.verbose = False
		self.spirit.use_one_sram = False
		self.spirit.INST_START_ADDR_INIT = self.config.INST_START_ADDR
		self.spirit.DATA_START_ADDR_INIT = self.config.DATA_START_ADDR
		self.spirit.UART_BASEADDR_INIT = self.config.UART_START_ADDR
		self.spirit.emulator_init()

	def _init_uart(self) -> None:
		self.uart = UART_Emulator.UART()
		self.uart.BASE_ADDRESS = self.config.UART_START_ADDR
		self.uart.set_file_name(self.config.gcc_log)
		self.uart.init()
		self.uart.clean()

	def _init_vector_units(self) -> None:
		self.veu = VEU(1, self.config.veu_width, unit_debug=self.config.veu_debug)
		self.sau = SAU(1, self.config.sau_width, unit_debug=self.config.sau_debug)

	def _init_memory(self) -> None:
		self.sram_ins = SramSp(
			width=self.config.sram_ins_width,
			depth=self.config.sram_ins_depth,
			base_addr=self.config.sram_ins_baseaddr,
		)
		self.sram_ins.read_from_file(inputfile=self.config.instruction_file)

		self.sram_data = SramSp(
			width=self.config.sram_data_width,
			depth=self.config.sram_data_depth,
			base_addr=self.config.sram_data_baseaddr,
			burst_bytes=self.config.sram_data_burst_bytes,
		)
		self.sram_data.read_from_file(inputfile=self.config.memory_file)

		self.flash = FlashSp(
			width=self.config.flash_width,
			depth=self.config.flash_depth,
			base_addr=self.config.flash_baseaddr,
		)
		self.flash.read_from_file(inputfile=self.config.flash_file)

	def _init_dma(self) -> None:
		self.dma = DmaController(1, flash=self.flash, sram=self.sram_data, base_addr=self.config.dma_baseaddr)

	def _fetch_and_step_cpu(self) -> int:
		pc = self.spirit.get_current_pc()
		pc_lsb = int.from_bytes(self.sram_ins.read(True, pc), byteorder="big")
		pc_msb = int.from_bytes(self.sram_ins.read(True, pc + 4), byteorder="big")
		self.spirit.set_instr(pc_msb, pc_lsb)
		self.spirit.emulate()
		return pc

	def _log_cpu_progress(self, pc: int) -> None:
		self.last_cpu_cnt = self.current_cpu_cnt
		self.current_cpu_cnt = self.spirit.get_csr(0)
		self.log.info(
			"cpu cnt=%s last=%s pc=%s",
			self.current_cpu_cnt,
			self.last_cpu_cnt,
			hex(pc),
		)

	def _dispatch_bus_requests(self, pc: int) -> None:
		if (self.spirit.peripherals_req == 1) | (self.spirit.peripherals_req == 2):
			self._handle_peripherals(pc)
		elif self.spirit.peripherals_req == 4:
			self._handle_csr_devices(pc)

	def _handle_peripherals(self, pc: int) -> None:
		bus_addr = self.spirit.get_peripherals_bus_addr()
		if (bus_addr & 0xFFFF_0000) == self.uart.BASE_ADDRESS:
			self._handle_uart()
		elif (bus_addr & 0xFFFF_0000) == self.sram_data.base_addr:
			self._handle_sram(pc)
		elif (bus_addr & 0xFFFF_0000) == self.flash.base_addr:
			self._handle_flash()
		elif (bus_addr & 0xFFFF_0000) == self.dma.base_addr:
			self._handle_dma()

	def _handle_uart(self) -> None:
		self.log.debug(
			"uart addr=%s wstrb=%s wdata=%s",
			hex(self.spirit.get_peripherals_bus_addr()),
			self.spirit.get_peripherals_bus_wstrb(),
			hex(self.spirit.get_peripherals_bus_wdata()),
		)
		self.uart.set_peripherals_bus_enable(self.spirit.get_peripherals_bus_enable())
		self.uart.set_peripherals_bus_wstrb(self.spirit.get_peripherals_bus_wstrb())
		self.uart.set_peripherals_bus_addr(self.spirit.get_peripherals_bus_addr() & 0xFF)
		self.uart.set_peripherals_bus_wdata(self.spirit.get_peripherals_bus_wdata())
		self.uart.run()
		self.spirit.set_peripherals_bus_rdata(self.uart.get_peripherals_bus_rdata())
		self.spirit.peripherals_req = 3

	def _handle_sram(self, pc: int) -> None:
		self.log.debug(
			"sram addr=%s wstrb=%s wdata=%s",
			hex(self.spirit.get_peripherals_bus_addr()),
			self.spirit.get_peripherals_bus_wstrb(),
			hex(self.spirit.get_peripherals_bus_wdata()),
		)
		sram_cpu_en = self.spirit.get_peripherals_bus_enable()
		sram_cpu_wstrb = self.spirit.get_peripherals_bus_wstrb()
		sram_cpu_addr = self.spirit.get_peripherals_bus_addr()
		sram_cpu_wdata = self.spirit.get_peripherals_bus_wdata()
		sram_cpu_rdata = self.sram_data.read_cpu(sram_cpu_en, sram_cpu_addr)
		self.spirit.set_peripherals_bus_rdata(sram_cpu_rdata)
		self.sram_data.write_cpu(sram_cpu_en, sram_cpu_wstrb, sram_cpu_addr, sram_cpu_wdata)
		self.spirit.peripherals_req = 3

	def _handle_flash(self) -> None:
		self.log.debug(
			"flash addr=%s wstrb=%s wdata=%s",
			hex(self.spirit.get_peripherals_bus_addr()),
			self.spirit.get_peripherals_bus_wstrb(),
			hex(self.spirit.get_peripherals_bus_wdata()),
		)
		flash_cpu_en = self.spirit.get_peripherals_bus_enable()
		flash_cpu_wstrb = self.spirit.get_peripherals_bus_wstrb()
		flash_cpu_addr = self.spirit.get_peripherals_bus_addr()
		self.spirit.set_peripherals_bus_rdata(self.flash.read_cpu(flash_cpu_en, flash_cpu_addr))
		self.flash.write_cpu(
			flash_cpu_en,
			flash_cpu_wstrb,
			flash_cpu_addr,
			self.spirit.get_peripherals_bus_wdata(),
		)
		self.spirit.peripherals_req = 3

	def _handle_dma(self) -> None:
		self.log.debug(
			"dma addr=%s wstrb=%s wdata=%s",
			hex(self.spirit.get_peripherals_bus_addr()),
			self.spirit.get_peripherals_bus_wstrb(),
			hex(self.spirit.get_peripherals_bus_wdata()),
		)
		self.dma.set_peripherals_bus_enable(self.spirit.get_peripherals_bus_enable())
		self.dma.set_peripherals_bus_wstrb(self.spirit.get_peripherals_bus_wstrb())
		self.dma.set_peripherals_bus_addr(self.spirit.get_peripherals_bus_addr())
		self.dma.set_peripherals_bus_wdata(self.spirit.get_peripherals_bus_wdata())
		dma_rdata = self.dma.get_peripherals_bus_rdata()
		self.spirit.set_peripherals_bus_rdata(dma_rdata)
		self.dma.set_ctrl_reg()
		self.spirit.peripherals_req = 3

	def _handle_csr_devices(self, pc: int) -> None:
		bus_addr = self.spirit.get_csr_bus_addr()
		if (bus_addr & 0xF00) == 0x100:
			self._handle_veu_csr(pc)
		elif (bus_addr & 0xF00) == 0x200:
			self._handle_sau_csr(pc)
		self.spirit.peripherals_req = 5

	def _handle_veu_csr(self, pc: int) -> None:
		csr = self._snapshot_csr(include_vestart=True)
		csr.csr_rdata = self.veu.get_csr(csr.csr_addr)
		self.spirit.set_csr_bus_rdata(csr.csr_rdata)
		self.veu.set_csr(
			csr_en=csr.csr_we,
			operation=csr.csr_write_type,
			csr_addr=csr.csr_addr,
			csr_wdata1=csr.csr_wdata1,
			csr_wdata2=csr.csr_wdata2,
			csr_status=csr.csr_vestart,
		)
		self.log.info("VEU pc=%s csr=%s", hex(pc), csr)
		running = self.veu.get_csr(self.veu.csr_addr.VEU_STATUS)
		while (running & 0x1) != 0:
			self.veu.update_status()
			self.veu.update_config()
			self.veu.update_input_buffer1(self.sram_data.read(True, self.veu.csr.raddr1))
			self.veu.update_input_buffer2(self.sram_data.read(True, self.veu.csr.raddr2))
			self.veu.run()
			if self.veu.config.write_back:
				self.sram_data.write(True, self.veu.sram_wstrb, self.veu.csr.waddr, self.veu.output_buffer.bank)
				self.veu.repair_backward()
			vector_len = 128
			running_time = vector_len // 128 * 4.5
			self.run_time.accumulate_veu_time(running_time)
			running = self.veu.csr.status

	def _handle_sau_csr(self, pc: int) -> None:
		csr = self._snapshot_csr()
		csr.csr_rdata = self.sau.get_csr(csr.csr_addr)
		self.spirit.set_csr_bus_rdata(csr.csr_rdata)
		self.sau.set_csr(
			csr_en=csr.csr_we,
			operation=csr.csr_write_type,
			csr_addr=csr.csr_addr,
			csr_wdata1=csr.csr_wdata1,
			csr_wdata2=csr.csr_wdata2,
		)
		self.log.info("SAU pc=%s csr=%s", hex(pc), csr)
		running = self.sau.status.running
		while running:
			self.sau.update_status()
			self.sau.update_input_m1(
				self.sram_data.read_burst(
					True,
					self.sau.status.A_address,
					self.sau.status.A_step,
					self.sau.status.A_count,
					self.sau.status.A_kernel,
					self.sau.status.A_bytes,
				)
			)
			self.sau.update_input_m2(
				self.sram_data.read_burst(
					True,
					self.sau.status.B_address,
					self.sau.status.B_step,
					self.sau.status.B_count,
					self.sau.status.B_kernel,
					self.sau.status.B_bytes,
				)
			)
			self.sau.update_input_m3(self.sram_data.read(True, self.sau.status.C_address))
			self.sau.run()
			if self.sau.status.flow_i >= self.sau.config.flow_loop_times:
				self.sram_data.write_burst(
					True,
					self.sau.status.D_wstrb,
					self.sau.status.D_address,
					self.sau.status.D_step,
					self.sau.status.D_count,
					self.sau.output_matrix.matrix,
				)
				self.sau.repair_backward()
				running_time = self.sau.total_time
				self.run_time.accumulate_sau_time(running_time)
			running = self.sau.status.running

	def _snapshot_csr(self, include_vestart: bool = False) -> CSRBus:
		self.csr.csr_re = self.spirit.get_csr_bus_re()
		self.csr.csr_we = self.spirit.get_csr_bus_we()
		self.csr.csr_write_type = self.spirit.get_csr_bus_write_type()
		self.csr.csr_addr = self.spirit.get_csr_bus_addr() & 0xF0F
		self.csr.csr_wdata1 = self.spirit.get_csr_bus_wdata1()
		self.csr.csr_wdata2 = self.spirit.get_csr_bus_wdata2()
		if include_vestart:
			self.csr.csr_vestart = self.spirit.get_csr_bus_vestart()
		return self.csr

	def _needs_debug(self) -> bool:
		return self.spirit.trap in (1, 2)

	def _debug_loop(self) -> None:
		while True:
			command = input(REDC + "wait your command:" + RESETC)
			if command in ("s", "step"):
				debug_print("exec step command!", GREENC)
				pc_value = hex(self.spirit.get_current_pc())[2:]
				step_debug(self.asm_file_path, pc_value)
				self.spirit.trap = 2
				break
			if command in ("c", "continue"):
				debug_print("exec continue command!", GREENC)
				self.spirit.trap = 0
				break
			if command in ("b", "break out"):
				debug_print("exect and calculation time!", GREENC)
				self.spirit.trap = 1
				break
			if command in ("vt", "verbosetrue"):
				self.spirit.verbose = True
				debug_print("set verbose True!", GREENC)
				continue
			if command in ("vf", "verbosefalse"):
				self.spirit.verbose = False
				debug_print("set verbose False!", GREENC)
				continue
			if command in ("e", "exit", "q", "quit"):
				debug_print("exit by python!\n", GREENC)
				break
			if command in ("g", "getsram"):
				self._debug_sram_read()
				continue
			debug_print("get a error command!\n", YELLOWC)

	def _debug_sram_read(self) -> None:
		debug_print("exec getsram command!", GREENC)
		while True:
			str_addr = input("please input addr:")
			decimal_addr = int(str_addr, 16)
			debug_sram_data = self.sram_data.read_cpu(en=1, address=decimal_addr)
			debug_print("sram[" + hex(decimal_addr & 0xFFFFFFFC) + "]: " + hex(debug_sram_data), GREENC)
			whetherbreak = input("exit or continue:")
			if whetherbreak in ("e", "exit", "q", "quit"):
				break

	def _append_trace(self, pc: int) -> None:
		trace_pc_bits = self.spirit.get_current_pc()
		with open(self.trace_log_path, "a+") as trace_log_file:
			trace_log_file.write(f"{trace_pc_bits:08x}\n")

	def _finalize_time(self) -> None:
		cpu_runtime = self.spirit.get_csr(1)
		self.run_time.accumulate_cpu_time(cpu_runtime)
		self.run_time.print_run_time()


def build_config_from_args(args: argparse.Namespace) -> SimulatorConfig:
	if args.case == "gcc_backend":
		return SimulatorConfig()
	return SimulatorConfig(
		firmware_file=f"firmware/{args.case}/firmware.txt",
		instruction_file=f"firmware/{args.case}/instruction.hex",
		memory_file=f"firmware/{args.case}/memory.hex",
		flash_file=f"firmware/{args.case}/flash.hex",
	)


def main() -> None:
	parser = argparse.ArgumentParser(description="Kuiloong Simulator Main Config (OOP)")
	parser.add_argument("--case", type=str, default="gcc_backend", help="Specify the simulation case to run")
	parser.add_argument("--log", default="debug", choices=["debug", "info", "warning", "error", "critical"])
	args = parser.parse_args()
	print(f"Running simulation case: {args.case}")

	config = build_config_from_args(args)
	level_name = args.log.upper()
	logger.setLevel(getattr(logging, level_name))

	simulator = SimulatorApp(config)
	simulator.initialize()
	simulator.run()


if __name__ == "__main__":
	main()
