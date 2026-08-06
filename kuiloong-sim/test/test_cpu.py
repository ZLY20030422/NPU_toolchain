from src.Spirit import Spirit_Emulator

def test_spirit_emulator():
	spirit = Spirit_Emulator.Spirit()
	spirit.verbose = False
	spirit.use_one_sram = False
	spirit.INST_START_ADDR_INIT = int("0x00000000", 16)
	spirit.DATA_START_ADDR_INIT = int("0x40000000", 16)
	spirit.UART_BASEADDR_INIT = int("0x81000000", 16)
	spirit.emulator_init("./firmware/gcc_backend/instruction.hex", "./firmware/gcc_backend/memory.hex")
