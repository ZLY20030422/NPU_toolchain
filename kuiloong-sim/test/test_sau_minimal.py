"""Minimal SAU smoke tests."""

import numpy as np

from src.SAU.SAU import SAU


def _program_minimal_add(
    sau: SAU,
    shift_mode: int = 0,
    cutbit: int = 0,
    work_mode: int = 3,
    d_address: int = 0,
) -> None:
    addr = sau.csr_addr
    ins1_lsb = shift_mode << 5  # register_mode=0, conv_kernel=0, stride=0
    ins1_msb = cutbit << 2  # transpose_mode=0
    ins2_lsb = 0x00010101  # B/A/D xstep = 1
    ins2_msb = 0x00010101  # B/A/D chstep = 1
    ins3_lsb = 0x00000000  # B address
    ins3_msb = 0x00000000  # A address
    ins4_msb = (work_mode << 20) | (1 << 24)  # flow_mode=0, flow_loop_times=1
    ins4_lsb = 1 | (1 << 1) | ((d_address & 0xFFFFF) << 9)  # start=1, ins_id=1

    sau.set_csr(1, 1, addr.INS1_LSB, ins1_lsb, ins1_msb)
    sau.set_csr(1, 1, addr.INS2_LSB, ins2_lsb, ins2_msb)
    sau.set_csr(1, 1, addr.INS3_LSB, ins3_lsb, ins3_msb)
    sau.set_csr(1, 1, addr.INS4_LSB, ins4_lsb, ins4_msb)
    sau.update_status()


def test_sau_minimal_init():
    sau = SAU(unit_id=0, unit_size=8)

    assert sau.unit_id == 0
    assert sau.unit_size == 8
    assert sau.status.running == 0
    assert sau.status.running_time == 0


def test_sau_minimal_add_smoke():
    sau = SAU(unit_id=0, unit_size=8)
    _program_minimal_add(sau)

    rows_a = [[1] * 16 for _ in range(8)]
    rows_b = [[2] * 16 for _ in range(8)]

    sau.update_input_m1(rows_a)
    sau.update_input_m2(rows_b)
    sau.update_input_m3([[0] * 16])
    sau.run()

    assert sau.output_matrix.matrix == [[3] * 16 for _ in range(8)]
    assert sau.status.flow_i == 1

    sau.repair_backward()
    assert sau.status.running == 0


def test_sau_shift_mode_1_keeps_a_high_bytes():
    sau = SAU(unit_id=0, unit_size=8)
    _program_minimal_add(sau, shift_mode=1)

    row_one_i16 = [0, 1] * 8
    sau.update_input_m1([row_one_i16[:] for _ in range(sau.status.A_count * sau.status.A_kernel)])
    sau.update_input_m2([[2] * 16 for _ in range(sau.status.B_count * sau.status.B_kernel)])
    sau.update_input_m3([[0] * 16])
    sau.run()

    assert sau.output_matrix.matrix == [[0, 3] * 8 for _ in range(8)]


def test_sau_c_plus_shifts_bias_in_int32():
    sau = SAU(unit_id=0, unit_size=8)
    sau.config.work_mode = 2
    sau.config.cutbit = 15
    sau.C_matrix = np.array([[1] * 8], dtype=np.int16)

    sau.c_plus()

    assert int(sau.D_matrix[0][0]) == 32768


def test_sau_rejects_unaligned_d_half_row_address():
    sau = SAU(unit_id=0, unit_size=8)

    try:
        _program_minimal_add(sau, d_address=1)
    except ValueError as exc:
        assert "D address" in str(exc)
    else:
        raise AssertionError("Expected unaligned D address to be rejected")
