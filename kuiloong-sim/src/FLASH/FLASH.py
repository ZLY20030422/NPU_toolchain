from dataclasses import dataclass, field
from typing import List
import logging

import os

log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

logger_flash = logging.getLogger("flash")
logger_flash.setLevel(logging.INFO)
if not logger_flash.handlers:
    fh = logging.FileHandler('log/flash_running.log', mode='w', encoding='utf-8')
    fh.setFormatter(logging.Formatter('[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]'))
    logger_flash.addHandler(fh)
    logger_flash.propagate = False


class FlashSp:
    """
    单端口 FLASH 仿真模型

    设计目标：
      - Slave 接口与 SramSp 完全一致(read / write / read_cpu / write_cpu / read_burst / write_burst)
      - 添加了cpu接口的burst读写(read_cpu_burst/write_cpu_burst)
      - 默认只读, 用于存放 LMA 数据
      - 提供 allow_write 开关, 便于仿真阶段“烧录/擦写”
    """
    def __init__(self, width, depth, base_addr=0x00000000, burst_bytes=16, allow_write=False, inputfile=None):
        """
        Byte-aligned FLASH

        :param width:  数据宽度(bit), 必须是 8 的倍数, 如 128
        :param depth:  行数
        :param base_addr: 基地址
        :param burst_bytes: 每次 burst 读写的字节数
        :param allow_write: 是否允许写入(默认 False, 只读)
        """
        logger_flash.debug(f"Initializing FLASH with width {width} depth {depth}")
        if width % 8 != 0:
            raise ValueError(f"FLASH width must be a multiple of 8, but got {width}.")

        self.name = "FLASH_SP"
        self.width = width
        self.height = depth           # 深度
        self.words = width // 4       # 每个字 4 字节
        self.bytes = width // 8       # 每行多少字节
        self.burst_bytes = burst_bytes
        self.base_addr = base_addr
        self.data = [[0 for _ in range(self.bytes)] for _ in range(self.height)]
        self.write_count = 0
        self.read_count = 0

        # 只读 / 可写开关
        self.allow_write = allow_write

        if inputfile is not None:
            self.read_from_file(inputfile)

    # ======================== 工具函数 ========================

    def _check_row(self, row_index: int):
        if row_index < 0 or row_index >= self.height:
            raise ValueError(f"Address row_index {row_index} out of range (height={self.height})")

    def _write_allowed(self) -> bool:
        if not self.allow_write:
            logger_flash.warning("FLASH is readonly now, write ignored.")
            return False
        return True

    # ======================== 初始化：从文件加载 LMA ========================

    def read_from_file(self, inputfile: str):
        """
        从 hex 文件加载 FLASH 内容。
        文件格式默认与 SramSp 的 read_from_file 一致：
          - 每行是若干字节的 16 进制字符串
          - 若干行拼成一行的总宽度(self.width)
        """
        with open(inputfile, 'r') as f:
            lines = [line.strip() for line in f if line.strip()]
            if not lines:
                return

            group_size = self.words // len(lines[0])

            for idx in range(0, len(lines), group_size):
                group = lines[idx:idx + group_size]
                if len(group) < group_size:
                    raise ValueError("数据行数不足, 无法拼接成完整宽度")

                hex_str = ''.join(group[::-1])
                bytes_list = [int(hex_str[i:i + 2], 16) for i in range(0, len(hex_str), 2)]

                if len(bytes_list) != self.bytes:
                    raise ValueError(f"第{idx // group_size}组数据长度与FLASH宽度不符")
                if idx // group_size >= self.height:
                    raise ValueError("文件数据超出FLASH深度")

                self.data[idx // group_size] = bytes_list

        logger_flash.info(f"FLASH image loaded from {inputfile}")


    def flush_flash(self):
        """
        将存储部分全部刷新为FF
        """
        for row in range(self.height):
            self.data[row] = [0xFF] * self.bytes
        logger_flash.info("FLASH flushed to all FF.")

    # ======================== VEU/总线接口：整行读写 ========================

    def write(self, en: bool, wstrb: int, address: int, data: List[int]):
        """
        与 SramSp 一致的整行写接口。
        只在 allow_write 为 True 时生效。
        """
        row_index = (address - self.base_addr) // self.bytes
        self._check_row(row_index)
        cache_data = self.data[row_index][:]

        if en:
            if not self._write_allowed():
                return

            if len(data) != self.bytes:
                raise ValueError("Data size does not match FLASH width")

            for i in range(self.bytes):
                if (wstrb >> i) & 0x1:
                    cache_data[i] = data[i]

            self.data[row_index] = cache_data
            self.write_count += 1
        else:
            logger_flash.debug("🐱--FLASH write is miss, en is 0.")

    def read(self, en: bool, address: int):
        """
        与 SramSp 一致的整行读接口。
        """
        row_index = (address - self.base_addr) // self.bytes
        output = [0] * self.bytes
        if en:
            if row_index < 0 or row_index >= self.height:
                logger_flash.info("🐱--FLASH read error (out of range)")
                logger_flash.error(f"🐱--FLASH read address 0x{address:X} out of range, row_index={row_index}, height={self.height}")
                output = [0] * self.bytes
            else:
                output = self.data[row_index][:]

            self.read_count += 1
        else:
            logger_flash.debug("🐱--FLASH read is miss, en is 0.")

        return output

    # ======================== CPU 32bit 接口 ========================

    def write_cpu(self, en: bool, wstrb: int, address: int, data: int):
        """
        CPU 32bit 写接口, 与 SramSp 保持一致。
        """
        # 4 字节对齐
        align_address = address & 0xFFFF_FFFC
        row = (align_address - self.base_addr) // self.bytes
        self._check_row(row)
        offset = (align_address - self.base_addr) % self.bytes

        cache_data = self.data[row][:]
        if en:
            if not self._write_allowed():
                return

            data_bytes = list(data.to_bytes(4, byteorder='big', signed=True))
            for i in range(4):
                if (wstrb >> i) & 0x1:
                    if offset + i < self.bytes:
                        # hex 左高右低, list 左低右高, 沿用 SramSp 的写法
                        cache_data[self.bytes - 1 - offset - i] = data_bytes[3 - i]
                    else:
                        raise ValueError("Write exceeds row boundary")
            self.data[row] = cache_data
            self.write_count += 1
        else:
            logger_flash.debug("🐱--FLASH cpu write is miss, en is 0.")

    def read_cpu(self, en: bool, address: int) -> int:
        """
        CPU 32bit 读接口, 与 SramSp 保持一致。
        """
        align_address = address & 0xFFFF_FFFC
        row = (align_address - self.base_addr) // self.bytes
        offset = (align_address - self.base_addr) % self.bytes

        self._check_row(row)
        cache_data = self.data[row][:]
        output = [0] * 4

        if en:
            if offset + 4 <= self.bytes:
                start_index = self.bytes - offset - 4
                end_index = self.bytes - offset
                output = cache_data[start_index:end_index]
            else:
                raise ValueError("Read exceeds row boundary")
            self.read_count += 1
        else:
            logger_flash.debug("🐱--FLASH cpu read is miss, en is 0.")

        return int.from_bytes(output, byteorder='big', signed=True)

    # ======================== Burst 接口 ========================

    def write_burst(self, en: bool, wstrb: List[int], start_address: int, stride: int,
                    burst_count: int, data_list: List[List[int]], k: int = 1):
        """
        与 SramSp 接口保持一致的 burst 写。
        默认只在 allow_write=True 时生效。
        """
        if not en:
            logger_flash.debug("🐱--FLASH burst write is miss, en is 0.")
            return

        if not self._write_allowed():
            return

        if len(data_list) != burst_count * k:
            raise ValueError(
                f"Data list length ({len(data_list)}) does not match burst count * k ({burst_count * k})"
            )

        data_index = 0
        for i in range(burst_count):
            burst_start_address = start_address + i * stride
            burst_start_row = (burst_start_address - self.base_addr) // self.bytes

            for j in range(k):
                row_index = burst_start_row + j
                current_address = burst_start_address + j * self.bytes

                self._check_row(row_index)

                if len(data_list[data_index]) != self.bytes:
                    raise ValueError(f"Data size at burst {i}, row {j} does not match FLASH width")

                cache_data = self.data[row_index][:]

                for byte_idx in range(self.bytes):
                    if (wstrb[i] >> byte_idx) & 0x1:
                        cache_data[byte_idx] = data_list[data_index][byte_idx]

                self.data[row_index] = cache_data
                logger_flash.debug(
                    f"🐱--FLASH Burst write {i+1}/{burst_count}, row {j+1}/{k} at address {current_address}"
                )
                data_index += 1

        self.write_count += burst_count * k

    def read_burst(self, en: bool, start_address: int, stride: int,
                   burst_count: int, k: int = 1, burst_bytes: int = None) -> List[List[int]]:
        """
        与 SramSp 接口保持一致的 burst 读。
        """
        output_list: List[List[int]] = []

        if not en:
            logger_flash.debug("🐱--FLASH burst read is miss, en is 0.")
            return [[0] * self.bytes for _ in range(burst_count * k)]

        if burst_bytes is None:
            burst_bytes = self.bytes

        for i in range(burst_count):
            burst_start_address = start_address + i * stride

            for j in range(k):
                current_address = burst_start_address + j * burst_bytes
                row_index = (current_address - self.base_addr) // self.bytes

                if row_index < 0 or row_index >= self.height:
                    output_list.append([0] * self.bytes)
                    logger_flash.info(
                        f"🐱--FLASH burst read error at burst {i+1}, row {j+1}, address {current_address}"
                    )
                    logger_flash.error(
                        f"🐱--FLASH burst read address {current_address} out of range, "
                        f"row_index: {row_index}, height: {self.height}"
                    )
                else:
                    output_list.append(self.data[row_index][:])
                    logger_flash.debug(
                        f"🐱--FLASH Burst read {i+1}/{burst_count}, row {j+1}/{k} at address {current_address}"
                    )

        self.read_count += burst_count * k
        return output_list
    
    # ======================== CPU Burst 接口 ========================
    def cpu_read_burst(self, en: bool, start_address: int, stride: int,
                       burst_count: int) -> List[int]:
        """
        CPU 32-bit burst read
        返回 burst_count 个 int（32bit）
        """
        output_list = []

        if not en:
            logger_flash.debug("🐱--FLASH cpu burst read is miss, en=0.")
            return [0] * burst_count

        for i in range(burst_count):
            addr = start_address + i * stride
            val = self.read_cpu(True, addr)
            output_list.append(val)

        return output_list

    def cpu_write_burst(self, en: bool, wstrb_list: List[int],
                        start_address: int, stride: int,
                        burst_count: int, data_list: List[int]):
        """
        CPU 32-bit burst write
        data_list: [int32, int32, ...]
        """
        if not en:
            logger_flash.debug("🐱--FLASH cpu burst write is miss, en=0.")
            return

        if len(wstrb_list) != burst_count or len(data_list) != burst_count:
            raise ValueError("wstrb_list / data_list size mismatch with burst_count")

        for i in range(burst_count):
            addr = start_address + i * stride
            wstrb = wstrb_list[i]
            data = data_list[i]
            self.write_cpu(True, wstrb, addr, data)


if __name__ == "__main__":
    print("=== FlashSp Test Start ===")

    # 创建一个 128bit 宽 × 1024 行 的 Flash
    flash = FlashSp(width=128, depth=1024, base_addr=0x1000_0000, allow_write=True)

    print(f"Flash width:  {flash.width}")
    print(f"Flash height: {flash.height}")
    print(f"Flash bytes per row: {flash.bytes}")
    print("-" * 50)

    # -----------------------------------------------------
    # 1. 从文件加载测试（若文件不存在, 则跳过）
    # -----------------------------------------------------
    try:
        flash.read_from_file("./flash_image.hex")
        print("Loaded flash_image.hex successfully")
    except FileNotFoundError:
        print("⚠️ flash_image.hex not found, skip file load")

    # -----------------------------------------------------
    # 2. 整行写 / 读测试
    # -----------------------------------------------------
    print("\n[TEST] Single row write/read")
    write_addr = flash.base_addr + 0x20
    test_row = [i for i in range(flash.bytes)]  # 0..15

    flash.write(True, 0xFFFF, write_addr, test_row)
    read_back = flash.read(True, write_addr)

    print(f"Write row: {test_row}")
    print(f"Read  row: {read_back}")
    print("→ PASS" if read_back == test_row else "→ FAIL")

    # -----------------------------------------------------
    # 3. CPU 接口测试（32bit 读写）
    # -----------------------------------------------------
    print("\n[TEST] CPU 32-bit read/write")
    cpu_addr = flash.base_addr + 0x40
    flash.write_cpu(True, 0b1111, cpu_addr, 0x1234ABCD)
    cpu_read = flash.read_cpu(True, cpu_addr)

    print(f"CPU write: 0x1234ABCD")
    print(f"CPU read : 0x{cpu_read:08X}")
    print("→ PASS" if cpu_read == 0x1234ABCD else "→ FAIL")

    # -----------------------------------------------------
    # 4. burst 写/读 测试
    # -----------------------------------------------------
    print("\n[TEST] Burst read/write")

    burst_start = flash.base_addr + 0x100
    burst_count = 4
    stride = flash.bytes  # 每行连续
    test_burst_data = []

    for i in range(burst_count):
        data = [(i * 16 + j) % 256 for j in range(flash.bytes)]
        test_burst_data.append(data)

    flash.write_burst(
        True,
        wstrb=[0xFFFF] * burst_count,
        start_address=burst_start,
        stride=stride,
        burst_count=burst_count,
        data_list=test_burst_data,
        k=1
    )

    read_burst = flash.read_burst(
        True,
        start_address=burst_start,
        stride=stride,
        burst_count=burst_count,
        k=1
    )

    ok = True
    for idx in range(burst_count):
        if read_burst[idx] == test_burst_data[idx]:
            print(f"  Row {idx}: PASS")
        else:
            ok = False
            print(f"  Row {idx}: FAIL")

    # -----------------------------------------------------
    # 5. 测试只读模式
    # -----------------------------------------------------
    print("\n[TEST] Readonly behavior")
    flash.allow_write = False  # 切到只读模式
    readonly_addr = flash.base_addr + 0x300

    # 尝试写入
    flash.write(True, 0xFFFF, readonly_addr, [0xAA] * flash.bytes)

    # 读回来
    ro_data = flash.read(True, readonly_addr)

    # 检查是否未被写入（仍是全0）
    if ro_data == [0] * flash.bytes:
        print("Readonly check → PASS")
    else:
        print("Readonly check → FAIL")

    print("\n=== FlashSp Test Finished ===")

    # -----------------------------------------------------
    # 5. 测试cpu burst模式
    # -----------------------------------------------------
    print("\n[TEST] CPU burst read/write")

    flash.allow_write = True  # 确保允许写
    burst_start = flash.base_addr + 0x500
    burst_count = 4
    stride = 4  # 连续 32bit

    write_data = [0x11112222, 0x33334444, 0x55556666, 0x77778888]
    wstrb_list = [0b1111] * burst_count

    print("Writing:", [hex(x) for x in write_data])

    flash.cpu_write_burst(True, wstrb_list,
                          burst_start, stride,
                          burst_count, write_data)

    read_back = flash.cpu_read_burst(True, burst_start, stride, burst_count)

    print("Read back:", [hex(x) for x in read_back])

    if read_back == write_data:
        print("CPU burst RW → PASS")
    else:
        print("CPU burst RW → FAIL")