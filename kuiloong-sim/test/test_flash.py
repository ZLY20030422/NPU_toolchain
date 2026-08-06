import pytest
import os
import tempfile
from src.FLASH.FLASH import FlashSp


class TestFlashSpInitialization:
    """测试 FlashSp 初始化"""
    
    def test_basic_init(self):
        """测试基本初始化"""
        flash = FlashSp(width=128, depth=1024)
        assert flash.width == 128
        assert flash.height == 1024
        assert flash.bytes == 16
        assert flash.words == 32
        assert flash.base_addr == 0x00000000
        assert flash.allow_write == False
        
    def test_custom_base_addr(self):
        """测试自定义基地址"""
        flash = FlashSp(width=128, depth=512, base_addr=0x1000_0000)
        assert flash.base_addr == 0x1000_0000
        
    def test_allow_write_flag(self):
        """测试允许写标志"""
        flash = FlashSp(width=128, depth=512, allow_write=True)
        assert flash.allow_write == True
        
    def test_invalid_width(self):
        """测试无效的宽度（不是8的倍数）"""
        with pytest.raises(ValueError, match="FLASH width must be a multiple of 8"):
            FlashSp(width=100, depth=1024)
            
    def test_data_initialization(self):
        """测试数据初始化为全0"""
        flash = FlashSp(width=128, depth=4)
        for row in flash.data:
            assert row == [0] * 16


class TestFlashSpFileIO:
    """测试文件读写功能"""
    
    def test_read_from_file(self):
        """测试从文件加载数据"""
        # 创建临时 hex 文件
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.hex') as f:
            # 写入测试数据（128bit = 16 bytes = 32 hex chars）
            # 假设 words=32, 每行8个字符，需要4行组成一个完整行
            f.write("01020304\n")
            f.write("05060708\n")
            f.write("090A0B0C\n")
            f.write("0D0E0F10\n")
            temp_file = f.name
            
        try:
            flash = FlashSp(width=128, depth=1024, allow_write=True)
            flash.read_from_file(temp_file)
            
            # 验证第一行数据
            expected = [0x10, 0x0F, 0x0E, 0x0D, 0x0C, 0x0B, 0x0A, 0x09,
                       0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01]
            assert flash.data[0] == expected
        finally:
            os.unlink(temp_file)
            
    def test_flush_flash(self):
        """测试刷新 FLASH 为 0xFF"""
        flash = FlashSp(width=128, depth=4, allow_write=True)
        
        # 先写入一些数据
        flash.write(True, 0xFFFF, flash.base_addr, list(range(16)))
        
        # 刷新
        flash.flush_flash()
        
        # 验证所有数据都是 0xFF
        for row in flash.data:
            assert row == [0xFF] * 16


class TestFlashSpBasicReadWrite:
    """测试基本读写功能"""
    
    def test_write_and_read_full_row(self):
        """测试整行写入和读取"""
        flash = FlashSp(width=128, depth=1024, base_addr=0x1000_0000, allow_write=True)
        
        write_addr = flash.base_addr + 0x20
        test_data = list(range(16))
        
        flash.write(True, 0xFFFF, write_addr, test_data)
        read_data = flash.read(True, write_addr)
        
        assert read_data == test_data
        assert flash.write_count == 1
        assert flash.read_count == 1
        
    def test_write_with_wstrb(self):
        """测试带字节使能的写入"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        # 只写入前4个字节
        write_addr = flash.base_addr
        test_data = [0xAA] * 16
        
        flash.write(True, 0x000F, write_addr, test_data)  # 只使能前4位
        read_data = flash.read(True, write_addr)
        
        # 前4个字节应该是0xAA，其余是0
        assert read_data[:4] == [0xAA] * 4
        assert read_data[4:] == [0] * 12
        
    def test_write_disabled(self):
        """测试写使能为False时的写入"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        write_addr = flash.base_addr
        test_data = list(range(16))
        
        flash.write(False, 0xFFFF, write_addr, test_data)
        read_data = flash.read(True, write_addr)
        
        # 数据应该仍然是0
        assert read_data == [0] * 16
        assert flash.write_count == 0
        
    def test_read_disabled(self):
        """测试读使能为False时的读取"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        write_addr = flash.base_addr
        flash.write(True, 0xFFFF, write_addr, list(range(16)))
        
        # 读使能为False
        read_data = flash.read(False, write_addr)
        
        # 应该返回全0
        assert read_data == [0] * 16
        assert flash.read_count == 0
        
    def test_read_out_of_range(self):
        """测试读取超出范围的地址"""
        flash = FlashSp(width=128, depth=4, base_addr=0x1000_0000)
        
        # 读取超出范围的地址
        invalid_addr = flash.base_addr + 0x100  # 超出深度
        read_data = flash.read(True, invalid_addr)
        
        # 应该返回全0
        assert read_data == [0] * 16
        
    def test_readonly_mode(self):
        """测试只读模式"""
        flash = FlashSp(width=128, depth=1024, allow_write=False)
        
        write_addr = flash.base_addr
        test_data = list(range(16))
        
        # 尝试写入
        flash.write(True, 0xFFFF, write_addr, test_data)
        
        # 读取，应该仍然是0
        read_data = flash.read(True, write_addr)
        assert read_data == [0] * 16


class TestFlashSpCPUInterface:
    """测试 CPU 32bit 接口"""
    
    def test_cpu_write_and_read(self):
        """测试 CPU 写入和读取"""
        flash = FlashSp(width=128, depth=1024, base_addr=0x1000_0000, allow_write=True)
        
        cpu_addr = flash.base_addr + 0x40
        test_value = 0x1234ABCD
        
        flash.write_cpu(True, 0b1111, cpu_addr, test_value)
        read_value = flash.read_cpu(True, cpu_addr)
        
        assert read_value == test_value
        
    def test_cpu_write_with_partial_wstrb(self):
        """测试 CPU 部分字节写入"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        cpu_addr = flash.base_addr
        
        # 只写入低2字节
        flash.write_cpu(True, 0b0011, cpu_addr, 0x12345678)
        
        # 读取并验证
        # 注意：由于字节序处理，需要检查实际存储
        read_value = flash.read_cpu(True, cpu_addr)
        
        # 低2字节应该被写入
        assert (read_value & 0xFFFF) == 0x5678
        
    def test_cpu_read_disabled(self):
        """测试 CPU 读使能为False"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        cpu_addr = flash.base_addr
        flash.write_cpu(True, 0b1111, cpu_addr, 0xAABBCCDD)
        
        # 读使能为False
        read_value = flash.read_cpu(False, cpu_addr)
        
        assert read_value == 0
        
    def test_cpu_write_disabled(self):
        """测试 CPU 写使能为False"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        cpu_addr = flash.base_addr
        flash.write_cpu(False, 0b1111, cpu_addr, 0xAABBCCDD)
        
        read_value = flash.read_cpu(True, cpu_addr)
        assert read_value == 0
        
    def test_cpu_address_alignment(self):
        """测试 CPU 地址对齐"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        # 非对齐地址
        unaligned_addr = flash.base_addr + 0x42
        test_value = 0x11223344
        
        flash.write_cpu(True, 0b1111, unaligned_addr, test_value)
        
        # 读取对齐后的地址
        aligned_addr = unaligned_addr & 0xFFFF_FFFC
        read_value = flash.read_cpu(True, aligned_addr)
        
        assert read_value == test_value


class TestFlashSpBurstInterface:
    """测试 Burst 接口"""
    
    def test_write_burst_and_read_burst(self):
        """测试 burst 写入和读取"""
        flash = FlashSp(width=128, depth=1024, base_addr=0x1000_0000, allow_write=True)
        
        burst_start = flash.base_addr + 0x100
        burst_count = 4
        stride = flash.bytes
        
        # 准备测试数据
        test_data = []
        for i in range(burst_count):
            data = [(i * 16 + j) % 256 for j in range(flash.bytes)]
            test_data.append(data)
            
        # 写入
        flash.write_burst(
            True,
            wstrb=[0xFFFF] * burst_count,
            start_address=burst_start,
            stride=stride,
            burst_count=burst_count,
            data_list=test_data,
            k=1
        )
        
        # 读取
        read_data = flash.read_burst(
            True,
            start_address=burst_start,
            stride=stride,
            burst_count=burst_count,
            k=1
        )
        
        # 验证
        assert read_data == test_data
        assert flash.write_count == 4
        assert flash.read_count == 4
        
    def test_burst_with_k_parameter(self):
        """测试带 k 参数的 burst 操作"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        burst_start = flash.base_addr
        burst_count = 2
        stride = flash.bytes * 2
        k = 2
        
        # 准备数据：burst_count * k = 4 行
        test_data = []
        for i in range(burst_count * k):
            data = [i] * flash.bytes
            test_data.append(data)
            
        flash.write_burst(
            True,
            wstrb=[0xFFFF] * burst_count,
            start_address=burst_start,
            stride=stride,
            burst_count=burst_count,
            data_list=test_data,
            k=k
        )
        
        read_data = flash.read_burst(
            True,
            start_address=burst_start,
            stride=stride,
            burst_count=burst_count,
            k=k
        )
        
        assert read_data == test_data
        
    def test_burst_read_disabled(self):
        """测试 burst 读使能为False"""
        flash = FlashSp(width=128, depth=1024)
        
        burst_start = flash.base_addr
        burst_count = 4
        
        read_data = flash.read_burst(
            False,
            start_address=burst_start,
            stride=flash.bytes,
            burst_count=burst_count,
            k=1
        )
        
        # 应该返回全0
        assert len(read_data) == 4
        for row in read_data:
            assert row == [0] * flash.bytes
            
    def test_burst_write_data_size_mismatch(self):
        """测试 burst 写入数据大小不匹配"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        burst_start = flash.base_addr
        burst_count = 4
        
        # 准备错误大小的数据
        test_data = [[0] * flash.bytes for _ in range(2)]  # 只有2个，应该是4个
        
        with pytest.raises(ValueError, match="does not match burst count"):
            flash.write_burst(
                True,
                wstrb=[0xFFFF] * burst_count,
                start_address=burst_start,
                stride=flash.bytes,
                burst_count=burst_count,
                data_list=test_data,
                k=1
            )
            
    def test_burst_read_out_of_range(self):
        """测试 burst 读取超出范围"""
        flash = FlashSp(width=128, depth=4)  # 只有4行
        
        burst_start = flash.base_addr
        burst_count = 10  # 超出深度
        
        read_data = flash.read_burst(
            True,
            start_address=burst_start,
            stride=flash.bytes,
            burst_count=burst_count,
            k=1
        )
        
        # 应该返回10行数据，超出部分为0
        assert len(read_data) == 10
        # 前4行是有效数据（初始为0）
        for i in range(4):
            assert read_data[i] == [0] * flash.bytes
        # 后6行也是0（超出范围）
        for i in range(4, 10):
            assert read_data[i] == [0] * flash.bytes


class TestFlashSpCPUBurstInterface:
    """测试 CPU Burst 接口"""
    
    def test_cpu_burst_write_and_read(self):
        """测试 CPU burst 写入和读取"""
        flash = FlashSp(width=128, depth=1024, base_addr=0x1000_0000, allow_write=True)
        
        burst_start = flash.base_addr + 0x500
        burst_count = 4
        stride = 4  # 32bit = 4 bytes
        
        write_data = [0x11112222, 0x33334444, 0x55556666, 0x77778888]
        wstrb_list = [0b1111] * burst_count
        
        # 写入
        flash.cpu_write_burst(
            True,
            wstrb_list,
            burst_start,
            stride,
            burst_count,
            write_data
        )
        
        # 读取
        read_data = flash.cpu_read_burst(
            True,
            burst_start,
            stride,
            burst_count
        )
        
        assert read_data == write_data
        
    def test_cpu_burst_read_disabled(self):
        """测试 CPU burst 读使能为False"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        burst_start = flash.base_addr
        burst_count = 4
        
        read_data = flash.cpu_read_burst(False, burst_start, 4, burst_count)
        
        assert read_data == [0] * burst_count
        
    def test_cpu_burst_write_disabled(self):
        """测试 CPU burst 写使能为False"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        burst_start = flash.base_addr
        burst_count = 4
        write_data = [0x11111111] * 4
        wstrb_list = [0b1111] * burst_count
        
        flash.cpu_write_burst(False, wstrb_list, burst_start, 4, burst_count, write_data)
        
        # 读取应该是0
        read_data = flash.cpu_read_burst(True, burst_start, 4, burst_count)
        assert read_data == [0] * burst_count
        
    def test_cpu_burst_size_mismatch(self):
        """测试 CPU burst 数据大小不匹配"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        burst_count = 4
        write_data = [0x11111111, 0x22222222]  # 只有2个，应该4个
        wstrb_list = [0b1111] * burst_count
        
        with pytest.raises(ValueError, match="size mismatch"):
            flash.cpu_write_burst(
                True,
                wstrb_list,
                flash.base_addr,
                4,
                burst_count,
                write_data
            )
            
    def test_cpu_burst_with_stride(self):
        """测试 CPU burst 带步长"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        burst_start = flash.base_addr
        burst_count = 3
        stride = 8  # 跳跃式访问
        
        write_data = [0xAAAAAAAA, 0xBBBBBBBB, 0xCCCCCCCC]
        wstrb_list = [0b1111] * burst_count
        
        flash.cpu_write_burst(True, wstrb_list, burst_start, stride, burst_count, write_data)
        
        # 验证每个位置
        for i, expected in enumerate(write_data):
            addr = burst_start + i * stride
            actual = flash.read_cpu(True, addr)
            assert actual == expected


class TestFlashSpEdgeCases:
    """测试边界情况"""
    
    def test_zero_depth_flash(self):
        """测试深度为0的Flash"""
        flash = FlashSp(width=128, depth=0)
        assert flash.height == 0
        assert len(flash.data) == 0
        
    def test_large_flash(self):
        """测试大容量Flash"""
        flash = FlashSp(width=256, depth=65536)
        assert flash.width == 256
        assert flash.height == 65536
        assert flash.bytes == 32
        
    def test_write_count_tracking(self):
        """测试写计数"""
        flash = FlashSp(width=128, depth=1024, allow_write=True)
        
        assert flash.write_count == 0
        
        flash.write(True, 0xFFFF, flash.base_addr, [0] * 16)
        assert flash.write_count == 1
        
        flash.write_cpu(True, 0b1111, flash.base_addr + 0x10, 0x12345678)
        assert flash.write_count == 2
        
    def test_read_count_tracking(self):
        """测试读计数"""
        flash = FlashSp(width=128, depth=1024)
        
        assert flash.read_count == 0
        
        flash.read(True, flash.base_addr)
        assert flash.read_count == 1
        
        flash.read_cpu(True, flash.base_addr + 0x10)
        assert flash.read_count == 2


class TestFlashSpIntegration:
    """集成测试"""
    
    def test_mixed_access_pattern(self):
        """测试混合访问模式"""
        flash = FlashSp(width=128, depth=1024, base_addr=0x2000_0000, allow_write=True)
        
        # 整行写入
        flash.write(True, 0xFFFF, flash.base_addr, list(range(16)))
        
        # CPU 写入
        flash.write_cpu(True, 0b1111, flash.base_addr + 0x20, 0xDEADBEEF)
        
        # Burst 写入
        burst_data = [[i] * 16 for i in range(4)]
        flash.write_burst(
            True,
            [0xFFFF] * 4,
            flash.base_addr + 0x100,
            flash.bytes,
            4,
            burst_data,
            1
        )
        
        # 验证所有写入
        row0 = flash.read(True, flash.base_addr)
        assert row0 == list(range(16))
        
        cpu_val = flash.read_cpu(True, flash.base_addr + 0x20)
        assert cpu_val == 0xDEADBEEF
        
        burst_read = flash.read_burst(True, flash.base_addr + 0x100, flash.bytes, 4, 1)
        assert burst_read == burst_data
        
    def test_readonly_to_writable_transition(self):
        """测试只读到可写的转换"""
        flash = FlashSp(width=128, depth=1024, allow_write=False)
        
        # 尝试写入（应该失败）
        flash.write(True, 0xFFFF, flash.base_addr, [0xAA] * 16)
        assert flash.read(True, flash.base_addr) == [0] * 16
        
        # 切换到可写
        flash.allow_write = True
        
        # 再次写入（应该成功）
        flash.write(True, 0xFFFF, flash.base_addr, [0xAA] * 16)
        assert flash.read(True, flash.base_addr) == [0xAA] * 16


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])