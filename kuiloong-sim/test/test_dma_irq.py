from src.DMA.DMA import DmaController
from src.FLASH.FLASH import FlashSp
from src.SRAM.CTRLREG import CtrlReg
from src.SRAM.SRAM import SramSp


DMA_BASE = 0x40019E00
CTRL_BASE = 0x4001E000
DMA_DONE_IRQ_MASK = 1 << 8


def make_dma():
    flash = FlashSp(width=32, depth=4, base_addr=0x1000, allow_write=True)
    sram = SramSp(width=32, depth=4, base_addr=0x2000)
    return DmaController(
        unit_id=5,
        flash=flash,
        srams=[sram],
        base_addr=DMA_BASE,
        log_transfer_summary=False,
    )


def test_dma_irq_mask_tracks_enabled_done_channels():
    dma = make_dma()

    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.DMA_IRQ_CFG, 0b1010)
    dma.reg.irq_read = 0b1111

    assert dma.get_irq_mask() == 0b1010
    assert dma.get_irq_o()

    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.REG_IRQ_READ, 0b1000)
    assert dma.reg.irq_read == 0b0111
    assert dma.get_irq_mask() == 0b0010

    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.REG_IRQ_READ, 0b0010)
    assert dma.get_irq_mask() == 0
    assert not dma.get_irq_o()


def test_dma_transfer_sets_irq_read_bit():
    dma = make_dma()
    flash = dma.flash
    sram = dma.srams[0]

    flash.write_cpu(True, 0xF, 0x1000, 0x11223344)
    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.REG_GLBL_CTRL, 1)
    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.CTMS, 1)
    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.SRC_ADDR, 0x1000)
    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.DST_ADDR, 0x2000)
    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.CCR, 1)
    dma.write_reg(True, 0xF, DMA_BASE + dma.reg_addr.REN, 1 << dma.TRIG_SW_BIT)

    assert sram.read_cpu(True, 0x2000) == 0x11223344
    assert dma.reg.irq_read & 0x1


def test_ctrlreg_external_irq_pending_is_latched_and_write_one_to_clear():
    ctrlreg = CtrlReg(depth=16, base_addr=CTRL_BASE)

    ctrlreg.set_ext_irq_sources(DMA_DONE_IRQ_MASK)
    assert ctrlreg.read_cpu(True, CTRL_BASE + 0x104) == DMA_DONE_IRQ_MASK
    assert ctrlreg.read_cpu(True, CTRL_BASE + 0x10C) == DMA_DONE_IRQ_MASK
    assert ctrlreg.get_irq_external() == 0

    ctrlreg.write_cpu(True, 0xF, CTRL_BASE + 0x100, DMA_DONE_IRQ_MASK)
    assert ctrlreg.get_irq_external() == DMA_DONE_IRQ_MASK

    ctrlreg.write_cpu(True, 0xF, CTRL_BASE + 0x10C, DMA_DONE_IRQ_MASK)
    assert ctrlreg.read_cpu(True, CTRL_BASE + 0x10C) == 0
    assert ctrlreg.get_irq_external() == 0


def test_ctrlreg_soft_irq_register():
    ctrlreg = CtrlReg(depth=16, base_addr=CTRL_BASE)

    ctrlreg.write_cpu(True, 0xF, CTRL_BASE + 0x108, 1)
    assert ctrlreg.read_cpu(True, CTRL_BASE + 0x108) == 1
    assert ctrlreg.get_irq_software()

    ctrlreg.write_cpu(True, 0xF, CTRL_BASE + 0x108, 0)
    assert ctrlreg.read_cpu(True, CTRL_BASE + 0x108) == 0
    assert not ctrlreg.get_irq_software()
