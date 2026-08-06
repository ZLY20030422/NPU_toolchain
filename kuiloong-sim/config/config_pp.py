from dataclasses import dataclass


FLASH_DEPTH_WORDS = (232 * 1024) // 4


@dataclass
class SimulatorConfig:
    verbose: bool = False
    spiritverbose: bool = False
    # spiritverbose: bool = True

    log_file:   str = "log/test/main_running.log"
    gcc_log:    str = "log/test/gcc_backend.log"
    trace_log:  str = "log/test/gcc_trace.log"
    veu_log:    str = "log/veu_running.log"

    firmware_file:      str = "firmware/gcc_backend/firmware.txt"
    instruction_file:   str = "firmware/gcc_backend/instruction.hex"
    memorya_file:       str = "firmware/gcc_backend/globala.hex"
    memoryb_file:       str = "firmware/gcc_backend/globalb.hex"
    flash_file:         str = "firmware/gcc_backend/flash.hex"
    ctrlreg_file:       str = "firmware/gcc_backend/ctrlreg.hex"

    FLASH_START_ADDR:   int = 0x0004_0000
    INST_START_ADDR:    int = 0x0000_0000
    DATAA_START_ADDR:   int = 0x2000_E000
    UART_START_ADDR:    int = 0x4000_0000
    DMA_START_ADDR:     int = 0x4001_9e00

    veu_width: int = 16
    veu_debug: bool = False

    sau_width: int = 16
    sau_debug: bool = False

    sram_ins_width: int = 32
    sram_ins_depth: int = 6144
    sram_ins_baseaddr: int = 0x0000_0000

    sram_width: int = 128
    sram_1_baseaddr: int = 0x2000_E000
    sram_1_burst_bytes: int = 8
    sram_1_depth = 3584
    sram_2_baseaddr: int = 0x2001_C000
    sram_2_burst_bytes: int = 8
    sram_2_depth = 1536
    sram_3_baseaddr: int = 0x2002_2000
    sram_3_burst_bytes: int = 8
    sram_3_depth = 1536

    flash_baseaddr: int = 0x0004_0000
    flash_width: int = 32
    flash_depth: int = FLASH_DEPTH_WORDS

    dma_width: int = 32
    dma_depth: int = 65536
    dma_baseaddr: int = 0x4001_9e00

    ctrlreg_depth: int = 16
    ctrlreg_baseaddr: int = 0x4001E000
