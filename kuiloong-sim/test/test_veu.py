"""VEU module tests.

Goals of this suite:
1) Verify VEU and SRAM integration path.
2) Keep tests structured and reusable.
3) Cover VEU arithmetic simulation under uint8/int8/uint16/int16 modes.
"""

from dataclasses import dataclass

import pytest

from src.SRAM.SRAM import SramSp
from src.VEU.VEU import Buffer, VEU


MODE_LIMITS = {
    0: (0, 255),
    1: (0, 65535),
    2: (-128, 127),
    3: (-32768, 32767),
}


def concat_csr(csr_reset=0, shift_fig=0, mode=0, clear_out=0, write_back=0, scalar_enable=0):
    """Construct VEU config register value."""
    return (
        csr_reset
        | (shift_fig << 1)
        | (mode << 7)
        | (clear_out << 9)
        | (write_back << 10)
        | (scalar_enable << 11)
    )


def signed8(value):
    """Decode one byte as signed int8."""
    return value - 256 if value & 0x80 else value


def clip_values(values, mode):
    """Apply arithmetic clip by mode."""
    low, high = MODE_LIMITS[mode]
    return [min(max(v, low), high) for v in values]


def encode_expected_bytes(values):
    """Map integer lane values to output byte representation."""
    return [v & 0xFF for v in values]


def decode_output(veu, mode):
    """Decode VEU output according to signed/unsigned mode family."""
    raw = veu.output_buffer.bank[:]
    if mode in (2, 3):
        return [signed8(v) for v in raw]
    return raw


def add_type_to_csr_status(add_type):
    """Convert add_type bits to csr_status expected by operation=3."""
    if add_type not in (1, 2):
        raise ValueError(f"Unsupported add_type: {add_type}")
    return add_type


@dataclass
class VeuSramRig:
    veu: VEU
    sram: SramSp
    vector_size: int

    @property
    def addr_in1(self):
        return 0x00000000

    @property
    def addr_in2(self):
        return 0x00000010

    @property
    def addr_out(self):
        return 0x00000020


@pytest.fixture
def rig():
    vector_size = 16
    sram = SramSp(width=vector_size * 8, depth=1024, base_addr=0x00000000)
    veu = VEU(unit_id=0, unit_size=vector_size)
    return VeuSramRig(veu=veu, sram=sram, vector_size=vector_size)


def load_inputs_from_sram(rig, vec1, vec2):
    """Store vectors in SRAM, then read back into VEU input buffers."""
    rig.sram.write(en=True, wstrb=0xFFFF, address=rig.addr_in1, data=vec1)
    rig.sram.write(en=True, wstrb=0xFFFF, address=rig.addr_in2, data=vec2)
    rig.veu.update_input_buffer1(rig.sram.read(en=True, address=rig.addr_in1))
    rig.veu.update_input_buffer2(rig.sram.read(en=True, address=rig.addr_in2))


def write_output_back_to_sram(rig):
    """Simulate write-back stage from VEU output buffer to SRAM."""
    rig.sram.write(
        en=True,
        wstrb=rig.veu.sram_wstrb,
        address=rig.addr_out,
        data=rig.veu.output_buffer.bank,
    )


def run_veu_case_with_sram(
    rig,
    *,
    csr_status,
    mode=0,
    clear_out=1,
    scalar_enable=0,
    raddr1=0,
    raddr2=0x10,
    vlen=16,
    mask=0xFFFF,
    vec1=None,
    vec2=None,
):
    """Run one end-to-end VEU case through SRAM load/execute/write-back path."""
    if vec1 is None:
        vec1 = [0] * 16
    if vec2 is None:
        vec2 = [0] * 16

    configure_veu_by_status_bits(
        rig,
        csr_status=csr_status,
        mode=mode,
        clear_out=clear_out,
        scalar_enable=scalar_enable,
        raddr1=raddr1,
        raddr2=raddr2,
        vlen=vlen,
        mask=mask,
    )
    load_inputs_from_sram(rig, vec1, vec2)
    rig.veu.run()
    write_output_back_to_sram(rig)
    return rig.veu.output_buffer.bank[:], rig.sram.read(en=True, address=rig.addr_out)


def run_add_sub_case_with_sram(rig, *, mode, add_type, clear_out, vec1, vec2):
    """Run add/sub via VEU CSR operation=3 and SRAM integration path."""
    return run_veu_case_with_sram(
        rig,
        csr_status=add_type_to_csr_status(add_type),
        mode=mode,
        clear_out=clear_out,
        vec1=vec1,
        vec2=vec2,
    )


def test_veu_basic_init():
    """Verify VEU basic attributes after construction."""
    veu = VEU(unit_id=0, unit_size=16, unit_debug=False)
    assert veu.unit_id == 0
    assert veu.vector_width == 16
    assert veu.unit_debug is False
    assert veu.sram_wstrb == 0xFFFF
    assert len(veu.input_buffer1.bank) == 16
    assert len(veu.input_buffer2.bank) == 16
    assert len(veu.output_buffer.bank) == 16


def test_veu_csr_set_and_get_roundtrip():
    """Verify CSR write/read roundtrip for major registers."""
    veu = VEU(unit_id=1, unit_size=16)
    addr = veu.csr_addr
    veu.set_csr(True, 0, addr.VEU_RADDR1, 0x1000, 0, 0)
    veu.set_csr(True, 0, addr.VEU_RADDR2, 0x2000, 0, 0)
    veu.set_csr(True, 0, addr.VEU_WADDR, 0x3000, 0, 0)
    veu.set_csr(True, 0, addr.VEU_VLEN, 128, 0, 0)
    veu.set_csr(True, 0, addr.VEU_MASK, 0xFFFF, 0, 0)
    assert veu.get_csr(addr.VEU_RADDR1) == 0x1000
    assert veu.get_csr(addr.VEU_RADDR2) == 0x2000
    assert veu.get_csr(addr.VEU_WADDR) == 0x3000
    assert veu.get_csr(addr.VEU_VLEN) == 128
    assert veu.get_csr(addr.VEU_MASK) == 0xFFFF


def test_buffer_twos_complement_conversion():
    """Verify Buffer two's-complement conversion helpers."""
    buffer = Buffer(bank=[-1, -128, 127, 0, 50, -50], bit_width=8, max_value=256)
    buffer.to_twos_complement()
    assert buffer.bank[:4] == [0xFF, 0x80, 0x7F, 0x00]
    buffer.from_twos_complement()
    assert buffer.bank[:4] == [-1, -128, 127, 0]


def test_veu_scalar_enable_uses_raddr1():
    """Verify scalar-enable fills input buffer from raddr1."""
    veu = VEU(unit_id=0, unit_size=16)
    addr = veu.csr_addr
    cfg = concat_csr(mode=0, clear_out=1, write_back=1, scalar_enable=1)
    veu.set_csr(True, 0, addr.VEU_CFG, cfg, 0, 0)
    veu.set_csr(True, 0, addr.VEU_RADDR1, 5, 0, 0)
    veu.update_config()
    veu.update_input_buffer1([0] * 16)
    assert veu.config.scalar_enable == 1
    assert all(v == 5 for v in veu.input_buffer1.bank)


@pytest.mark.parametrize(
    "mode,add_type,vec1,vec2",
    [
        (0, 1, [220] * 16, [60] * 16),
        (1, 1, [100] * 16, [120] * 16),
        (2, 2, [-100] * 16, [50] * 16),
        (3, 1, [-60] * 16, [70] * 16),
    ],
    ids=["uint8_add", "uint16_add", "int8_sub", "int16_add"],
)
def test_veu_compute_modes_coverage(rig, mode, add_type, vec1, vec2):
    """Cover add/sub behavior under uint8/uint16/int8/int16 modes."""
    out, sram_out = run_add_sub_case_with_sram(
        rig,
        mode=mode,
        add_type=add_type,
        clear_out=1,
        vec1=vec1,
        vec2=vec2,
    )

    if add_type == 1:
        arithmetic = [x + y for x, y in zip(vec1, vec2)]
    else:
        arithmetic = [x - y for x, y in zip(vec1, vec2)]
    clipped = clip_values(arithmetic, mode)
    expected_bytes = encode_expected_bytes(clipped)
    expected = [signed8(v) for v in expected_bytes] if mode in (2, 3) else expected_bytes

    got = [signed8(v) for v in out] if mode in (2, 3) else out
    assert got == expected
    assert sram_out == out


def test_veu_output_accumulate_when_not_cleared(rig):
    """Verify clear_out=0 accumulates with previous output."""
    run_add_sub_case_with_sram(rig, mode=0, add_type=1, clear_out=1, vec1=[1] * 16, vec2=[2] * 16)
    out, sram_out = run_add_sub_case_with_sram(rig, mode=0, add_type=2, clear_out=0, vec1=[9] * 16, vec2=[3] * 16)

    # First result 3, second delta 6, accumulate -> 9.
    assert out == [9] * 16
    assert sram_out == [9] * 16


def test_veu_vslide_up_and_down_with_sram(rig):
    """Verify slide-up and slide-down via the same SRAM integration flow."""
    data2 = list(range(16))
    scalar_up = 3
    scalar_down = 4

    out_up, sram_up = run_veu_case_with_sram(
        rig,
        csr_status=(1 << 9),
        mode=0,
        scalar_enable=1,
        raddr1=scalar_up,
        vec1=[0] * 16,
        vec2=data2,
    )
    expected_up = data2[scalar_up:] + [0] * scalar_up
    assert out_up == expected_up
    assert sram_up == expected_up

    out_down, sram_down = run_veu_case_with_sram(
        rig,
        csr_status=(2 << 9),
        mode=0,
        scalar_enable=1,
        raddr1=scalar_down,
        vec1=[0] * 16,
        vec2=data2,
    )
    expected_down = [0] * scalar_down + data2[:-scalar_down]
    assert out_down == expected_down
    assert sram_down == expected_down


def configure_veu_by_status_bits(
    rig,
    *,
    csr_status,
    mode=0,
    clear_out=1,
    scalar_enable=0,
    raddr1=0,
    raddr2=0x10,
    vlen=16,
    mask=0xFFFF,
):
    """Configure VEU CSR fields and decode config/status in one place."""
    cfg = concat_csr(mode=mode, clear_out=clear_out, write_back=1, scalar_enable=scalar_enable)
    addr = rig.veu.csr_addr
    rig.veu.set_csr(True, 0, addr.VEU_CFG, cfg, 0, 0)
    rig.veu.set_csr(True, 0, addr.VEU_VLEN, vlen, 0, 0)
    rig.veu.set_csr(True, 0, addr.VEU_MASK, mask, 0, 0)
    rig.veu.set_csr(True, 3, addr.VEU_STATUS, raddr1, raddr2, csr_status)
    rig.veu.update_config()
    rig.veu.update_status()


@pytest.mark.parametrize(
    "csr_status,vec1,vec2,expected",
    [
        (4, [1, 10, 2, 0] + [0] * 12, [3, 9, 8, 0] + [0] * 12, [1, 9, 2, 0] + [0] * 12),
        (8, [1, 10, 2, 0] + [0] * 12, [3, 9, 8, 0] + [0] * 12, [3, 10, 8, 0] + [0] * 12),
    ],
    ids=["pscu_min", "pscu_max"],
)
def test_veu_pscu_via_csr(rig, csr_status, vec1, vec2, expected):
    """Verify pscu branch (min/max) via CSR-driven VEU execution."""
    out, sram_out = run_veu_case_with_sram(rig, csr_status=csr_status, mode=0, vec1=vec1, vec2=vec2)
    assert out == expected
    assert sram_out == expected


@pytest.mark.parametrize(
    "csr_status,vec1,vec2,expected",
    [
        (64, [0b1010, 0b1100, 0b0111, 0] + [0] * 12, [0b0101, 0b1010, 0b0000, 0] + [0] * 12, [0, 8, 0, 0] + [0] * 12),
        (128, [0b1010, 0b1100, 0b0111, 0] + [0] * 12, [0b0101, 0b1010, 0b0000, 0] + [0] * 12, [15, 14, 7, 0] + [0] * 12),
        (256, [0b1010, 0b1100, 0b0111, 0] + [0] * 12, [0b0101, 0b1010, 0b0000, 0] + [0] * 12, [15, 6, 7, 0] + [0] * 12),
    ],
    ids=["pslu_and", "pslu_or", "pslu_xor"],
)
def test_veu_pslu_via_csr(rig, csr_status, vec1, vec2, expected):
    """Verify pslu branch (and/or/xor) via CSR-driven VEU execution."""
    out, sram_out = run_veu_case_with_sram(rig, csr_status=csr_status, mode=0, vec1=vec1, vec2=vec2)
    assert out == expected
    assert sram_out == expected


def test_veu_psmu_move_via_csr(rig):
    """Verify psmu move behavior via CSR-driven VEU execution."""
    vec2 = list(range(16))
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=2048,
        mode=0,
        scalar_enable=1,
        raddr1=99,
        vec1=[0] * 16,
        vec2=vec2,
    )
    expected = [99] * 16
    assert out == expected
    assert sram_out == expected


@pytest.mark.parametrize(
    "csr_status,scalar,expected",
    [
        (512, 3, list(range(3, 16)) + [0, 0, 0]),
        (1024, 2, [0, 0] + list(range(14))),
    ],
    ids=["psmu_slide_up", "psmu_slide_down"],
)
def test_veu_psmu_slide_via_csr(rig, csr_status, scalar, expected):
    """Verify psmu slide up/down behavior via CSR-driven VEU execution."""
    vec2 = list(range(16))
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=csr_status,
        mode=0,
        scalar_enable=1,
        raddr1=scalar,
        vec1=[0] * 16,
        vec2=vec2,
    )
    assert out == expected
    assert sram_out == expected


@pytest.mark.parametrize(
    "csr_status,vector,expected",
    [
        (4096, [0xF0, 0x7F, 0x80, 0] + [0] * 12, [0x1E, 0x0F, 0x10, 0] + [0] * 12),
        (8192, [0xF0, 0x7F, 0x80, 0] + [0] * 12, [0x1E, 0x0F, 0x10, 0] + [0] * 12),
    ],
    ids=["pssru_unsigned", "pssru_signed_nonneg"],
)
def test_veu_pssru_via_csr(rig, csr_status, vector, expected):
    """Verify pssru branch via CSR-driven VEU execution."""
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=csr_status,
        mode=0,
        scalar_enable=1,
        raddr1=3,
        vec1=[0] * 16,
        vec2=vector,
    )
    assert out == expected
    assert sram_out == expected


@pytest.mark.parametrize(
    "mode,scalar,vector,expected",
    [
        (0, (100 << 16) | 10, [0, 10, 50, 200] + [0] * 12, [10, 10, 50, 100] + [10] * 12),
        (3, (1000 << 16) | 0xFFF6, [0, 5, 50, 200] + [0] * 12, [0, 5, 50, 200] + [0] * 12),
    ],
    ids=["pscdu_u8", "pscdu_i16_window"],
)
def test_veu_pscdu_via_csr(rig, mode, scalar, vector, expected):
    """Verify pscdu branch via CSR-driven VEU execution."""
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=16384,
        mode=mode,
        raddr1=scalar,
        vec1=[0] * 16,
        vec2=vector,
    )
    assert out == expected
    assert sram_out == expected


def test_veu_pswrsu_via_csr(rig):
    """Verify pswrsu branch via CSR-driven VEU execution."""
    out, sram_out = run_veu_case_with_sram(rig, csr_status=32768, mode=0, vec1=[1] * 16, vec2=[0] * 16)
    assert out[15] == 16
    assert out[14] == 0
    assert sram_out[15] == 16
    assert sram_out[14] == 0


def test_veu_psrsu_via_csr(rig):
    """Verify psrsu branch via CSR-driven VEU execution."""
    rig.veu.cache_buffer = Buffer(bank=[0] * 12 + [0x00, 0x00, 0x01, 0x00])
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=65536,
        mode=0,
        vec1=[1] * 16,
        vec2=[0] * 16,
    )
    assert out[15] == 16
    assert out[14] == 1
    assert sram_out[15] == 16
    assert sram_out[14] == 1


def test_veu_psccu_via_csr(rig):
    """Verify psccu branch via CSR-driven VEU execution."""
    vec1 = list(range(16))
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=131072,
        mode=0,
        mask=0x00FF,
        vec1=vec1,
        vec2=[0] * 16,
    )
    assert out == vec1
    assert sram_out == vec1[:8] + [0] * 8
    assert rig.veu.csr.waddr == rig.addr_out + 8


def test_veu_accumulate_clips_after_sum(rig):
    """Verify accumulation applies saturation after the sum."""
    run_add_sub_case_with_sram(rig, mode=0, add_type=1, clear_out=1, vec1=[200] * 16, vec2=[20] * 16)
    out, sram_out = run_add_sub_case_with_sram(
        rig,
        mode=0,
        add_type=1,
        clear_out=0,
        vec1=[100] * 16,
        vec2=[10] * 16,
    )
    assert out == [255] * 16
    assert sram_out == [255] * 16


def test_veu_psfpmu_via_csr(rig):
    """Verify psfpmu branch via CSR-driven VEU execution."""
    out, sram_out = run_veu_case_with_sram(
        rig,
        csr_status=262144,
        mode=0,
        vec1=[10, 8, 20, 3] + [0] * 12,
        vec2=[10, 8, 15, 2] + [0] * 12,
    )
    assert out[:4] == [100, 64, 255, 6]
    assert sram_out[:4] == [100, 64, 255, 6]
