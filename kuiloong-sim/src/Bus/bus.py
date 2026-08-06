from dataclasses import dataclass

@dataclass
class csr_bus:
	csr_re: int = 0  # csr read enable
	csr_we: int = 0  # csr write enable
	csr_write_type: int = 0  # csr write type
	csr_addr: int = 0  # csr address
	csr_wdata1: int = 0  # csr write data1
	csr_wdata2: int = 0  # csr write data2
	csr_rdata: int = 0  # csr read data

