
from dataclasses import dataclass


@dataclass
class SimulatorConfig:
    verbose: bool = True
    # Per-instruction trace opens two files on every simulated instruction in
    # the legacy loop.  Keep it opt-in for operator regressions; UART results
    # and cycle accounting remain enabled.
    trace_enabled: bool = False
    interactive: bool = False

    log_file: str = "log/main_running.log"
    gcc_log: str = "log/gcc_backend.log"
    trace_log: str = "log/gcc_trace.log"
    tracename_log: str = "log/gcc_tracename.log"

    firmware_file:      str = "firmware/gcc_backend/firmware.txt"
    instruction_file:   str = "firmware/gcc_backend/instruction.hex"
    memory_file:        str = "firmware/gcc_backend/memory.hex"

    INST_START_ADDR: int = 0x0000_0000
    DATA_START_ADDR: int = 0x2000_0000
    UART_START_ADDR: int = 0x4000_0000

    veu_width: int = 16
    veu_debug: bool = False

    # Keep the APP single-SRAM flow, but use the same 16x16 SAU geometry as
    # the current PP/model simulator configuration.
    sau_width: int = 16
    sau_debug: bool = False

    sram_ins_width: int = 32
    sram_ins_depth: int = 65536
    sram_ins_baseaddr: int = 0x0000_0000

    sram_data_width: int = 128
    sram_data_depth: int = 262144
    sram_data_baseaddr: int = 0x2000_0000
    sram_data_burst_bytes: int = 8
