"""SAU demo tests (lightweight, no external data files required).
These cases focus on CSR read/write behavior and basic object wiring.
"""
import pytest

from src.SAU.SAU import SAU
from src.SRAM.SRAM import SramSp


def test_sau_basic_init():
    """Verify basic SAU attributes after init."""
    sau = SAU(unit_id=0, unit_size=4)

    assert sau.unit_id == 0
    assert sau.unit_size == 4
    assert sau.status.running == 0
    assert sau.status.running_time == 0


def test_sau_csr_set_and_get_roundtrip():
    """Check CSR write via set_csr and read via get_csr."""
    sau = SAU(unit_id=1, unit_size=4)
    addr = sau.csr_addr

    # Write INS1 (LSB/MSB) and INS2 (LSB/MSB)
    sau.set_csr(csr_en=1, operation=1, csr_addr=addr.INS1_LSB, csr_wdata1=0x1111, csr_wdata2=0x2222)
    sau.set_csr(csr_en=1, operation=1, csr_addr=addr.INS2_LSB, csr_wdata1=0x3333, csr_wdata2=0x4444)

    assert sau.get_csr(addr.INS1_LSB) == 0x1111
    assert sau.get_csr(addr.INS1_MSB) == 0x2222
    assert sau.get_csr(addr.INS2_LSB) == 0x3333
    assert sau.get_csr(addr.INS2_MSB) == 0x4444


def test_sau_with_sram_smoke_flow():
    """Minimal integration: prepare SAU + SRAM and perform a mock burst access.
    This does not execute full SAU run loop, only ensures SRAM interaction works.
    """
    sau = SAU(unit_id=2, unit_size=4)
    sram = SramSp(width=128, depth=64, base_addr=0x40000000)

    # Prepare two rows of data and write via burst
    data_rows = [[i for i in range(16)], [i + 16 for i in range(16)]]
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF, 0xFFFF],
        start_address=0x40000000,
        stride=0x10,
        burst_count=2,
        data_list=data_rows,
        k=1,
    )

    # Read back to ensure SRAM side works for SAU consumption
    out = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x10,
        burst_count=2,
        k=1,
    )
    assert out == data_rows

    # Configure CSR minimally to show API usage (no actual SAU execution)
    addr = sau.csr_addr
    sau.set_csr(csr_en=1, operation=1, csr_addr=addr.INS3_LSB, csr_wdata1=0x5555, csr_wdata2=0x6666)
    assert sau.get_csr(addr.INS3_LSB) == 0x5555
    assert sau.get_csr(addr.INS3_MSB) == 0x6666


def test_sau_csr_and_status_wiring():
    """Verify CSR writes propagate into config/status and generate correct D_wstrb."""
    sau = SAU(unit_id=0, unit_size=8)

    # Craft CSR values for a simple PW-conv style setup (conv_kernel=1)
    ins1_msb = 0x00000000  # cutbit=0, transpose_mode=0
    ins1_lsb = 0x00000004  # register_mode=0, conv_kernel=1, stride=0, shift_mode=0

    # Address step settings (all set to 1 for simplicity)
    ins2_msb = 0x00010101  # B_address_chstep=1, A_address_chstep=1, D_address_chstep=1
    ins2_lsb = 0x00010101  # B_address_xstep=1, A_address_xstep=1, D_address_xstep=1

    # Base addresses (24-bit fields)
    ins3_msb = 0x000010    # A_address
    ins3_lsb = 0x000030    # B_address

    # C address + control fields
    flow_loop_times = 1
    c_address = 0x00050
    work_mode = 0  # matmul
    flow_mode = 0
    ins4_msb = (
        (c_address & 0xFFFFF)
        | (work_mode << 20)
        | (flow_mode << 22)
        | (flow_loop_times << 24)
    )

    start = 1
    ins_id = 1
    d_address = 0x00070
    ins4_lsb = (
        (start & 0x1)
        | ((ins_id & 0xFF) << 1)
        | ((d_address & 0xFFFFF) << 9)
    )

    addr = sau.csr_addr
    # Program CSRs via the public API (wdata1=LSB, wdata2=MSB)
    sau.set_csr(1, 1, addr.INS1_LSB, ins1_lsb, ins1_msb)
    sau.set_csr(1, 1, addr.INS2_LSB, ins2_lsb, ins2_msb)
    sau.set_csr(1, 1, addr.INS3_LSB, ins3_lsb, ins3_msb)
    sau.set_csr(1, 1, addr.INS4_LSB, ins4_lsb, ins4_msb)  # triggers update_csr

    # Derive status from config
    sau.update_status()

    # Config assertions
    assert sau.config.conv_kernel == 1
    assert sau.config.A_address == ins3_msb
    assert sau.config.B_address == ins3_lsb
    assert sau.config.C_address == c_address
    assert sau.config.flow_loop_times == flow_loop_times
    assert sau.config.start == start
    assert sau.config.ins_id == ins_id

    # Status address calculations include base_addr (0x2000_0000)
    base = sau.base_addr
    assert sau.status.D_address == base + d_address
    assert sau.status.A_address == base + ins3_msb + sau.status.flow_i * sau.config.A_address_chstep * sau.config.A_address_xstep * sau.unit_size
    assert sau.status.B_address == base + ins3_lsb + sau.status.flow_i * sau.config.B_address_chstep * sau.config.B_address_xstep * sau.unit_size

    # D_wstrb pattern for unit_size=8, shift_mode=0 alternates every 8-byte half-row
    expected_wstrb = []
    for i in range(sau.unit_size):
        addr_i = sau.status.D_address + i * sau.config.D_address_chstep * sau.config.D_address_xstep * sau.unit_size
        expected_wstrb.append(0xFF00 if addr_i % 16 == 0 else 0x00FF)
    assert sau.status.D_wstrb == expected_wstrb


def test_sau_with_sram_minimal_burst_flow():
    """Smoke integration: SAU config + SRAM burst write/read alignment for 128-bit rows."""
    sau = SAU(unit_id=1, unit_size=8)
    sram = SramSp(width=128, depth=128, base_addr=0x20000000)

    # Prepare two rows of data
    rows = [[i for i in range(16)], [i + 16 for i in range(16)]]
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF, 0xFFFF],
        start_address=0x20000000,
        stride=0x10,
        burst_count=2,
        data_list=rows,
        k=1,
    )

    out = sram.read_burst(
        en=True,
        start_address=0x20000000,
        stride=0x10,
        burst_count=2,
        k=1,
    )
    assert out == rows

    # Minimal CSR programming to map D_address to the written region
    addr = sau.csr_addr
    sau.set_csr(1, 1, addr.INS1_LSB, 0x4, 0x0)          # conv_kernel=1
    sau.set_csr(1, 1, addr.INS2_LSB, 0x00010101, 0x00010101)
    sau.set_csr(1, 1, addr.INS3_LSB, 0x000000, 0x000000)
    # D_address points to start_address offset within SRAM base (0x20000000)
    ins4_msb = (0x0 | (0 << 20) | (0 << 22) | (1 << 24))
    ins4_lsb = (1 | (1 << 1) | (0x0 << 9))
    sau.set_csr(1, 1, addr.INS4_LSB, ins4_lsb, ins4_msb)
    sau.update_status()

    # D_wstrb should be computed; just check length and non-empty pattern
    assert len(sau.status.D_wstrb) == sau.unit_size
    assert all(w in (0xFF00, 0x00FF) for w in sau.status.D_wstrb)

    # Confirm SRAM data intact for SAU consumption
    assert sram.read(True, address=0x20000000) == rows[0]
    assert sram.read(True, address=0x20000010) == rows[1]


def test_sau_update_input_m3_accepts_burst_rows():
    """Bias/C input should accept burst-read style nested rows."""
    sau = SAU(unit_id=0, unit_size=8)
    sau.update_input_m3([[0x12, 0x34, 0x56, 0x78] + [0] * 12])
    assert sau.input_matrix3.matrix[:2] == [0x1234, 0x5678]


def test_sau_repair_backward_stops_when_flow_i_overshoots():
    """shift_mode=1 can advance flow_i by 2, so >= must terminate the run."""
    sau = SAU(unit_id=0, unit_size=8)
    sau.config.flow_loop_times = 5
    sau.status.flow_i = 6
    sau.status.running = 1
    sau.repair_backward()
    assert sau.status.running == 0
