# 本文件为SRAM模块的单元测试用例，使用pytest框架。
# 覆盖了SRAM的初始化、读写、异常处理、文件读入等主要功能。
import os
import pytest
from src.SRAM.SRAM import SramSp

# ==================== 基础功能测试 ====================

def test_sram_init():
    """测试SRAM初始化参数，检查宽度、高度和数据结构"""
    sram = SramSp(16, 4)
    assert sram.width == 16
    assert sram.height == 4
    assert sram.bytes == 2  # 16 / 8 = 2
    assert sram.words == 4  # 16 / 4 = 4
    assert len(sram.data) == 4
    assert len(sram.data[0]) == 2


def test_sram_init_invalid_width():
    """测试非8倍数宽度初始化应该抛出异常"""
    with pytest.raises(ValueError, match="SRAM width must be a multiple of 8"):
        sram = SramSp(13, 4)


def test_sram_write_and_read():
    """测试SRAM基本写入和读取功能"""
    sram = SramSp(16, 4, base_addr=0x0)
    data = [0x12, 0x34]
    sram.write(True, 0x3, address=0, data=data)
    out = sram.read(True, address=0)
    assert out == data


def test_sram_write_with_wstrb():
    """测试SRAM带写掩码的写入功能"""
    sram = SramSp(32, 4, base_addr=0x0)
    # 初始数据
    initial_data = [0xFF, 0xFF, 0xFF, 0xFF]
    sram.write(True, 0xF, address=0, data=initial_data)
    
    # 使用wstrb部分写入
    new_data = [0x12, 0x34, 0x56, 0x78]
    sram.write(True, 0x5, address=0, data=new_data)  # 只写第0和第2字节
    
    result = sram.read(True, address=0)
    assert result[0] == 0x12  # 写入
    assert result[1] == 0xFF  # 未写入，保持原值
    assert result[2] == 0x56  # 写入
    assert result[3] == 0xFF  # 未写入，保持原值


def test_sram_read_disabled():
    """测试禁用读取时返回全0"""
    sram = SramSp(16, 4, base_addr=0x0)
    data = [0x12, 0x34]
    sram.write(True, 0x3, address=0, data=data)
    
    # en=False时应返回全0
    out = sram.read(False, address=0)
    assert out == [0, 0]


def test_sram_write_disabled():
    """测试禁用写入时不修改数据"""
    sram = SramSp(16, 4, base_addr=0x0)
    initial_data = [0xAA, 0xBB]
    sram.write(True, 0x3, address=0, data=initial_data)
    
    # en=False时不应修改数据
    new_data = [0x12, 0x34]
    sram.write(False, 0x3, address=0, data=new_data)
    
    result = sram.read(True, address=0)
    assert result == initial_data


# ==================== CPU读写测试 ====================

def test_sram_cpu_write_and_read():
    """测试CPU 32位读写功能"""
    sram = SramSp(128, 16, base_addr=0x0)
    
    # 写入32位数据
    test_value = 0x12345678
    sram.write_cpu(True, 0xF, address=0x0, data=test_value)
    
    # 读取并验证
    result = sram.read_cpu(True, address=0x0)
    assert result == test_value


def test_sram_cpu_write_with_offset():
    """测试CPU带偏移地址的写入"""
    sram = SramSp(128, 16, base_addr=0x0)
    
    # 在偏移地址写入（使用正数避免符号问题）
    test_value = 0x12345678
    sram.write_cpu(True, 0xF, address=0x4, data=test_value)
    
    # 读取并验证
    result = sram.read_cpu(True, address=0x4)
    assert result == test_value


def test_sram_cpu_write_with_wstrb():
    """测试CPU带写掩码的部分写入"""
    sram = SramSp(128, 16, base_addr=0x0)
    
    # 先写入初始值
    sram.write_cpu(True, 0xF, address=0x0, data=0xFFFFFFFF)
    
    # 部分写入（只写入低2字节）
    sram.write_cpu(True, 0x3, address=0x0, data=0x12345678)
    
    result = sram.read_cpu(True, address=0x0)
    # 高2字节保持0xFF，低2字节为新值
    assert (result & 0xFFFF) == 0x5678


def test_sram_cpu_read_disabled():
    """测试CPU禁用读取"""
    sram = SramSp(128, 16, base_addr=0x0)
    sram.write_cpu(True, 0xF, address=0x0, data=0x12345678)
    
    # en=False时应返回0
    result = sram.read_cpu(False, address=0x0)
    assert result == 0


# ==================== Burst操作测试 ====================

def test_sram_burst_write_and_read():
    """测试burst写入和读取功能"""
    sram = SramSp(128, 64, base_addr=0x0)
    
    # 准备测试数据
    test_data = []
    for i in range(5):
        data_row = [(i * 16 + j) % 256 for j in range(16)]
        test_data.append(data_row)
    
    # burst写入
    start_addr = 0x40
    stride = 0x20
    burst_count = 5
    wstrb = [0xFFFF] * burst_count
    
    sram.write_burst(True, wstrb, start_addr, stride, burst_count, test_data, k=1)
    
    # burst读取
    read_data = sram.read_burst(True, start_addr, stride, burst_count, k=1)
    
    # 验证数据
    assert len(read_data) == burst_count
    for i in range(burst_count):
        assert read_data[i] == test_data[i]


def test_sram_burst_with_k_parameter():
    """测试burst操作的k参数（每次burst读写k行连续数据）"""
    sram = SramSp(128, 64, base_addr=0x0)
    
    # 准备6行数据（3次burst，每次2行）
    test_data = []
    for i in range(6):
        data_row = [(i * 10 + j) % 256 for j in range(16)]
        test_data.append(data_row)
    
    # burst写入，k=2
    start_addr = 0x100
    stride = 0x40
    burst_count = 3
    k_value = 2
    wstrb = [0xFFFF] * burst_count
    
    sram.write_burst(True, wstrb, start_addr, stride, burst_count, test_data, k=k_value)
    
    # burst读取，k=2
    read_data = sram.read_burst(True, start_addr, stride, burst_count, k=k_value)
    
    # 验证数据
    assert len(read_data) == 6
    for i in range(6):
        assert read_data[i] == test_data[i]


def test_sram_burst_disabled():
    """测试禁用burst操作"""
    sram = SramSp(128, 64, base_addr=0x0)
    
    test_data = [[(i * 16 + j) % 256 for j in range(16)] for i in range(3)]
    
    # en=False时burst读取应返回全0
    read_data = sram.read_burst(False, 0x0, 0x10, 3, k=1)
    assert len(read_data) == 3
    for row in read_data:
        assert row == [0] * 16


def test_sram_burst_with_partial_wstrb():
    """测试burst操作带部分写掩码"""
    sram = SramSp(128, 64, base_addr=0x0)
    
    # 先写入初始数据
    initial_data = [[0xFF] * 16 for _ in range(3)]
    sram.write_burst(True, [0xFFFF] * 3, 0x0, 0x10, 3, initial_data, k=1)
    
    # 使用部分wstrb写入新数据
    new_data = [[(i * 16 + j) % 256 for j in range(16)] for i in range(3)]
    wstrb = [0x00FF] * 3  # 只写低8字节
    sram.write_burst(True, wstrb, 0x0, 0x10, 3, new_data, k=1)
    
    # 读取验证
    read_data = sram.read_burst(True, 0x0, 0x10, 3, k=1)
    
    for i in range(3):
        # 低8字节应该是新值
        for j in range(8):
            assert read_data[i][j] == new_data[i][j]
        # 高8字节应该保持0xFF
        for j in range(8, 16):
            assert read_data[i][j] == 0xFF


# ==================== 异常处理测试 ====================

def test_sram_read_out_of_range():
    """测试读取地址越界时的处理"""
    sram = SramSp(128, 4, base_addr=0x0)
    
    # 读取超出范围的地址应返回全0而不抛出异常
    result = sram.read(True, address=0x1000)
    assert result == [0] * 16


def test_sram_write_out_of_range():
    """测试写入地址越界应抛出异常"""
    sram = SramSp(128, 4, base_addr=0x0)
    
    # SRAM的write方法在越界时会抛出IndexError或ValueError
    with pytest.raises((ValueError, IndexError)):
        sram.write(True, 0xFFFF, address=0x1000, data=[0] * 16)


def test_sram_write_data_size_mismatch():
    """测试写入数据大小不匹配应抛出异常"""
    sram = SramSp(128, 4, base_addr=0x0)
    
    with pytest.raises(ValueError, match="Data size does not match SRAM width"):
        sram.write(True, 0xFFFF, address=0x0, data=[0, 1, 2])  # 只有3字节，应该是16字节


def test_sram_burst_write_out_of_range():
    """测试burst写入地址越界应抛出异常"""
    sram = SramSp(128, 4, base_addr=0x0)
    
    test_data = [[(i * 16 + j) % 256 for j in range(16)] for i in range(3)]
    
    with pytest.raises(ValueError, match="out of range"):
        sram.write_burst(True, [0xFFFF] * 3, 0x1000, 0x10, 3, test_data, k=1)


def test_sram_burst_data_length_mismatch():
    """测试burst写入数据长度不匹配应抛出异常"""
    sram = SramSp(128, 64, base_addr=0x0)
    
    # 数据长度与burst_count * k不匹配
    wrong_data = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]]
    
    with pytest.raises(ValueError, match="does not match burst count"):
        sram.write_burst(True, [0xFFFF] * 3, 0x0, 0x10, 3, wrong_data, k=1)


def test_sram_cpu_read_out_of_range():
    """测试CPU读取地址越界应抛出异常"""
    sram = SramSp(128, 4, base_addr=0x0)
    
    # CPU读取在越界时会抛出IndexError或ValueError
    with pytest.raises((ValueError, IndexError)):
        sram.read_cpu(True, address=0x1000)


def test_sram_cpu_write_out_of_range():
    """测试CPU写入地址越界应抛出异常"""
    sram = SramSp(128, 4, base_addr=0x0)
    
    # CPU写入在越界时会抛出IndexError或ValueError
    with pytest.raises((ValueError, IndexError)):
        sram.write_cpu(True, 0xF, address=0x1000, data=0x12345678)


# ==================== 文件读取测试 ====================

def test_sram_read_from_file():
    """测试从文件读取数据"""
    sram = SramSp(128, 8192)
    file_path = "firmware/gcc_backend/instruction.hex"
    
    # 如果文件存在则测试读取
    if os.path.exists(file_path):
        sram.read_from_file(file_path)
        # 验证至少第一行有数据
        assert sram.data[0] != [0] * 16
    else:
        # 文件不存在时跳过测试
        pytest.skip(f"Test file {file_path} not found")


def test_sram_read_from_file_none():
    """测试传入None文件路径的处理"""
    sram = SramSp(128, 64, base_addr=0x0)
    
    # 传入None不应抛出异常
    sram.read_from_file(None)
    
    # 数据应该保持全0
    assert sram.data[0] == [0] * 16


# ==================== 计数器测试 ====================

def test_sram_read_write_counter():
    """测试读写计数器功能"""
    sram = SramSp(128, 16, base_addr=0x0)
    
    initial_read_count = sram.read_count
    initial_write_count = sram.write_count
    
    # 执行几次读写操作
    test_data = [i % 256 for i in range(16)]
    sram.write(True, 0xFFFF, address=0x0, data=test_data)
    sram.read(True, address=0x0)
    sram.write(True, 0xFFFF, address=0x10, data=test_data)
    sram.read(True, address=0x10)
    
    # 验证计数器增加
    assert sram.write_count == initial_write_count + 2
    assert sram.read_count == initial_read_count + 2


# ==================== 基地址测试 ====================

def test_sram_base_address():
    """测试带基地址的SRAM操作"""
    base_addr = 0x10000000
    sram = SramSp(128, 16, base_addr=base_addr)
    
    # 使用基地址+偏移写入
    test_data = [i % 256 for i in range(16)]
    sram.write(True, 0xFFFF, address=base_addr, data=test_data)
    
    # 读取验证
    result = sram.read(True, address=base_addr)
    assert result == test_data
    
    # 测试基地址+偏移
    sram.write(True, 0xFFFF, address=base_addr + 0x10, data=test_data)
    result = sram.read(True, address=base_addr + 0x10)
    assert result == test_data


# ==================== 大规模配置测试 (128bit宽 × 8192深) ====================

def test_sram_large_config_init():
    """测试128bit宽度、8192深度的SRAM初始化"""
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 验证配置参数
    assert sram.width == 128
    assert sram.height == 8192
    assert sram.bytes == 16  # 128 / 8 = 16
    assert sram.words == 32  # 128 / 4 = 32
    assert len(sram.data) == 8192
    assert len(sram.data[0]) == 16


def test_sram_large_config_basic_write_read():
    """测试大规模SRAM配置的基本读写"""
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 写入16字节数据（128bit）
    test_data = [i % 256 for i in range(16)]
    sram.write(True, 0xFFFF, address=0x40000000, data=test_data)
    
    # 读取并验证
    result = sram.read(True, address=0x40000000)
    assert result == test_data
    
    # 测试多个地址
    for addr_offset in [0x10, 0x20, 0x100, 0x1000]:
        address = 0x40000000 + addr_offset
        sram.write(True, 0xFFFF, address=address, data=test_data)
        result = sram.read(True, address=address)
        assert result == test_data


def test_sram_large_config_burst_basic():
    """测试128bit SRAM的基本burst操作
    
    Burst参数说明：
    - start_address: 起始地址 (0x40000000)
    - stride: 地址步长 (0x10 = 16字节，即一个行的大小)
    - burst_count: 执行5次burst操作
    - k=1: 每次burst操作读写1行数据
    - wstrb: 0xFFFF = 所有16字节都写入
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 准备5行测试数据（每行16字节）
    test_data = []
    for i in range(5):
        row = [(i * 16 + j) % 256 for j in range(16)]
        test_data.append(row)
    
    # Burst写入参数详解：
    # start_address = 0x40000000: 起始地址
    # stride = 0x10: 每次burst操作的地址步长（16字节）
    # burst_count = 5: 执行5次独立的burst操作
    # k = 1: 每次burst操作读写1行
    # 实际地址: 0x40000000, 0x40000010, 0x40000020, 0x40000030, 0x40000040
    
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 5,      # 5次burst，每次都写入所有16字节
        start_address=0x40000000,
        stride=0x10,              # 地址步长 = 16 bytes
        burst_count=5,
        data_list=test_data,
        k=1                       # 每次burst读写1行
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x10,
        burst_count=5,
        k=1
    )
    
    assert len(read_data) == 5
    for i in range(5):
        assert read_data[i] == test_data[i]


def test_sram_large_config_burst_with_large_stride():
    """测试burst操作的大步长
    
    参数说明：
    - stride = 0x100 (256字节): 每次burst地址间隔更大
    - burst_count = 10: 执行10次burst
    - 实际地址: 0x40000000, 0x40000100, 0x40000200, ...
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 准备10行测试数据
    test_data = []
    for i in range(10):
        row = [(i * 20 + j) % 256 for j in range(16)]
        test_data.append(row)
    
    # 使用大步长的burst操作
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 10,
        start_address=0x40000000,
        stride=0x100,             # 大步长：256字节
        burst_count=10,
        data_list=test_data,
        k=1
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x100,
        burst_count=10,
        k=1
    )
    
    assert len(read_data) == 10
    for i in range(10):
        assert read_data[i] == test_data[i]


def test_sram_large_config_burst_with_k_multi_rows():
    """测试burst操作的k参数（多行读写）
    
    参数说明：
    - k = 4: 每次burst操作读写4行连续数据
    - burst_count = 3: 执行3次burst
    - 总共读写 3 × 4 = 12行
    - 每行地址 = start_address + burst_idx * stride + row_idx * 16
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 准备12行数据（3次burst，每次4行）
    test_data = []
    for i in range(12):
        row = [(i * 15 + j) % 256 for j in range(16)]
        test_data.append(row)
    
    # 使用k=4的burst操作
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 3,       # 只需要3个wstrb值（burst_count=3）
        start_address=0x40000000,
        stride=0x40,              # burst间的步长：64字节（4行）
        burst_count=3,
        data_list=test_data,
        k=4                       # 每次burst读写4行连续数据
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x40,              # 必须和写入时的stride一致
        burst_count=3,
        k=4
    )
    
    assert len(read_data) == 12
    for i in range(12):
        assert read_data[i] == test_data[i]


def test_sram_large_config_burst_partial_write_mask():
    """测试burst操作的部分写掩码
    
    参数说明：
    - wstrb值: [0x00FF, 0xFF00, 0xFFFF] 
    - wstrb = 0x00FF: 只写入低8字节（字节0-7）
    - wstrb = 0xFF00: 只写入高8字节（字节8-15）
    - wstrb = 0xFFFF: 写入所有16字节
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 先初始化为0xFF
    init_data = [[0xFF] * 16 for _ in range(3)]
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 3,
        start_address=0x40000000,
        stride=0x10,
        burst_count=3,
        data_list=init_data,
        k=1
    )
    
    # 准备新数据，使用不同的写掩码
    new_data = []
    for i in range(3):
        row = [(100 + i * 20 + j) % 256 for j in range(16)]
        new_data.append(row)
    
    # 使用部分写掩码进行burst写入
    wstrb_patterns = [0x00FF, 0xFF00, 0xFFFF]  # 低8字节、高8字节、全部
    sram.write_burst(
        en=True,
        wstrb=wstrb_patterns,
        start_address=0x40000000,
        stride=0x10,
        burst_count=3,
        data_list=new_data,
        k=1
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x10,
        burst_count=3,
        k=1
    )
    
    # 验证第1个burst（只写低8字节）
    for j in range(8):
        assert read_data[0][j] == new_data[0][j]
    for j in range(8, 16):
        assert read_data[0][j] == 0xFF
    
    # 验证第2个burst（只写高8字节）
    for j in range(8):
        assert read_data[1][j] == 0xFF
    for j in range(8, 16):
        assert read_data[1][j] == new_data[1][j]
    
    # 验证第3个burst（写入全部）
    for j in range(16):
        assert read_data[2][j] == new_data[2][j]


def test_sram_large_config_burst_maximum_scale():
    """测试大规模burst操作（接近SRAM容量）
    
    SRAM配置：128bit × 8192深度
    - burst_count = 100: 执行100次burst操作
    - stride = 0x100: 256字节步长
    - 总共访问 100 × 16 = 1600字节
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 准备100行测试数据
    test_data = []
    for i in range(100):
        row = [(i * 33 + j) % 256 for j in range(16)]
        test_data.append(row)
    
    # 大规模burst写入
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 100,
        start_address=0x40000000,
        stride=0x100,              # 256字节步长
        burst_count=100,
        data_list=test_data,
        k=1
    )
    
    # 大规模burst读取
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x100,
        burst_count=100,
        k=1
    )
    
    # 验证数据
    assert len(read_data) == 100
    for i in range(100):
        assert read_data[i] == test_data[i]


def test_sram_large_config_burst_complex_k_stride():
    """测试复杂的k和stride组合
    
    参数说明：
    - k = 8: 每次burst读写8行连续数据
    - burst_count = 5: 执行5次burst
    - stride = 0x80: burst之间的地址步长（128字节）
    - 总共读写 5 × 8 = 40行数据
    
    地址映射示例：
    burst 0: 行 0-7   (0x40000000 + 0x00-0x70)
    burst 1: 行 8-15  (0x40000000 + 0x80-0xF0)
    burst 2: 行 16-23 (0x40000000 + 0x100-0x170)
    ...
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 准备40行测试数据（5次burst，每次8行）
    test_data = []
    for i in range(40):
        row = [(i * 25 + j * 2) % 256 for j in range(16)]
        test_data.append(row)
    
    # 复杂配置的burst操作
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 5,       # 5个burst操作
        start_address=0x40000000,
        stride=0x80,              # 128字节步长（8行）
        burst_count=5,
        data_list=test_data,
        k=8                       # 每次burst读写8行
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x80,
        burst_count=5,
        k=8
    )
    
    assert len(read_data) == 40
    for i in range(40):
        assert read_data[i] == test_data[i]


def test_sram_large_config_sequential_access():
    """测试128bit SRAM的顺序访问模式
    
    模拟从0x40000000开始的顺序访问：
    - 连续地址：0x40000000, 0x40000010, 0x40000020, ...
    - 用stride=0x10和k=1实现顺序访问
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 准备256行顺序数据
    test_data = []
    for i in range(256):
        row = [(i + j) % 256 for j in range(16)]
        test_data.append(row)
    
    # 使用burst操作实现顺序访问
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 256,
        start_address=0x40000000,
        stride=0x10,              # 顺序访问的步长
        burst_count=256,
        data_list=test_data,
        k=1
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x10,
        burst_count=256,
        k=1
    )
    
    assert len(read_data) == 256
    for i in range(256):
        assert read_data[i] == test_data[i]


def test_sram_large_config_different_wstrb_values():
    """测试不同的wstrb写掩码值
    
    wstrb是一个16bit的掩码，对应16个字节：
    - 0x0000: 不写任何字节
    - 0x0001: 只写字节0
    - 0xFF00: 只写字节8-15
    - 0xFFFF: 写所有字节
    - 0xAAAA (1010...): 交替写入奇数字节
    - 0x5555 (0101...): 交替写入偶数字节
    """
    sram = SramSp(128, 8192, base_addr=0x40000000)
    
    # 初始化所有数据为0xFF
    init_data = [[0xFF] * 16 for _ in range(5)]
    sram.write_burst(
        en=True,
        wstrb=[0xFFFF] * 5,
        start_address=0x40000000,
        stride=0x10,
        burst_count=5,
        data_list=init_data,
        k=1
    )
    
    # 准备新数据
    new_data = []
    for i in range(5):
        row = [(i * 100 + j) % 256 for j in range(16)]
        new_data.append(row)
    
    # 使用不同的wstrb模式
    wstrb_patterns = [
        0x0000,  # 不写任何字节
        0x0001,  # 只写字节0
        0xAAAA,  # 写奇数字节
        0x5555,  # 写偶数字节
        0xFFFF   # 写所有字节
    ]
    
    sram.write_burst(
        en=True,
        wstrb=wstrb_patterns,
        start_address=0x40000000,
        stride=0x10,
        burst_count=5,
        data_list=new_data,
        k=1
    )
    
    # 读取验证
    read_data = sram.read_burst(
        en=True,
        start_address=0x40000000,
        stride=0x10,
        burst_count=5,
        k=1
    )
    
    # 验证第0个burst（wstrb=0x0000，不写）
    for j in range(16):
        assert read_data[0][j] == 0xFF
    
    # 验证第1个burst（wstrb=0x0001，只写字节0）
    assert read_data[1][0] == new_data[1][0]
    for j in range(1, 16):
        assert read_data[1][j] == 0xFF
    
    # 验证第2个burst（wstrb=0xAAAA，写奇数字节）
    for j in range(16):
        if j % 2 == 1:  # 奇数位置
            assert read_data[2][j] == new_data[2][j]
        else:  # 偶数位置
            assert read_data[2][j] == 0xFF
    
    # 验证第3个burst（wstrb=0x5555，写偶数字节）
    for j in range(16):
        if j % 2 == 0:  # 偶数位置
            assert read_data[3][j] == new_data[3][j]
        else:  # 奇数位置
            assert read_data[3][j] == 0xFF
    
    # 验证第4个burst（wstrb=0xFFFF，写所有字节）
    for j in range(16):
        assert read_data[4][j] == new_data[4][j]
