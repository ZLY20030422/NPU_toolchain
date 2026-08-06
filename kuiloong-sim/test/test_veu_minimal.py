"""Minimal VEU smoke tests."""

from src.SRAM.SRAM import SramSp
from src.VEU.VEU import VEU


def _configure_minimal_add(veu: VEU, *, raddr1: int, raddr2: int, waddr: int) -> None:
    addr = veu.csr_addr
    cfg = (1 << 9) | (1 << 10)  # clear_output_buffer=1, write_back=1, mode=uint8
    veu.set_csr(True, 0, addr.VEU_CFG, cfg, 0, 0)
    veu.set_csr(True, 0, addr.VEU_WADDR, waddr, 0, 0)
    veu.set_csr(True, 0, addr.VEU_VLEN, 16, 0, 0)
    veu.set_csr(True, 3, addr.VEU_STATUS, raddr1, raddr2, 1)  # add
    veu.update_config()
    veu.update_status()


def test_veu_minimal_init():
    veu = VEU(unit_id=0, unit_size=16)

    assert veu.unit_id == 0
    assert veu.vector_width == 16
    assert veu.sram_wstrb == 0xFFFF
    assert len(veu.input_buffer1.bank) == 16
    assert len(veu.output_buffer.bank) == 16


def test_veu_minimal_add_smoke():
    veu = VEU(unit_id=0, unit_size=16)
    sram = SramSp(width=128, depth=32, base_addr=0x00000000)

    vec1 = [1] * 16
    vec2 = [2] * 16
    addr_in1 = 0x00000000
    addr_in2 = 0x00000010
    addr_out = 0x00000020

    sram.write(True, 0xFFFF, addr_in1, vec1)
    sram.write(True, 0xFFFF, addr_in2, vec2)

    _configure_minimal_add(veu, raddr1=addr_in1, raddr2=addr_in2, waddr=addr_out)
    veu.update_input_buffer1(sram.read(True, addr_in1))
    veu.update_input_buffer2(sram.read(True, addr_in2))
    veu.run()
    sram.write(True, veu.sram_wstrb, veu.csr.waddr, veu.output_buffer.bank)

    assert veu.output_buffer.bank == [3] * 16
    assert sram.read(True, addr_out) == [3] * 16
    assert veu.csr.status == 0
