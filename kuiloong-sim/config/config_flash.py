
from dataclasses import dataclass


@dataclass
class SimulatorConfig:
    verbose: bool = True

    log_file: str = "log/main_running.log"
    gcc_log: str = "log/gcc_backend.log"
    trace_log: str = "log/gcc_trace.log"

    firmware_file:      str = "firmware/gcc_backend/firmware.txt"
    instruction_file:   str = "firmware/gcc_backend/instruction.hex"
    memory_file:        str = "firmware/gcc_backend/memory.hex"
    flash_file:         str = "firmware/gcc_backend/flash.hex"

    INST_START_ADDR: int = 0x0000_0000
    DATA_START_ADDR: int = 0x2001_0000
    UART_START_ADDR: int = 0x4000_0000
    FLASH_START_ADDR: int = 0x5000_0000
    DMA_START_ADDR: int = 0x6000_0000

    veu_width: int = 16
    veu_debug: bool = False

    sau_width: int = 8
    sau_debug: bool = False

    sram_ins_width: int = 32
    sram_ins_depth: int = 65536
    sram_ins_baseaddr: int = 0x0000_0000

    sram_data_width: int = 128
    sram_data_depth: int = 65536
    sram_data_baseaddr: int = 0x2001_0000
    sram_data_burst_bytes: int = 8

    flash_width: int = 32
    flash_depth: int = 65536
    flash_baseaddr: int = 0x5000_0000

    dma_width: int = 32
    dma_depth: int = 65536
    dma_baseaddr: int = 0x6000_0000