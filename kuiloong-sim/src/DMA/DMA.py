import logging
from dataclasses import dataclass, field
from ctypes import c_int32

from ..SRAM.SRAM import SramSp
from ..FLASH.FLASH import FlashSp


@dataclass
class cpu_bus:
    bus_en: bool = False
    bus_wstrb: int = 0
    bus_addr: int = 0
    bus_wdata: int = 0
    bus_rdata: int = 0

@dataclass
class DMAReg:
    ccr:      list = field(default_factory=lambda: [0] * 4)
    ren:      list = field(default_factory=lambda: [0] * 4)
    ctms:     list = field(default_factory=lambda: [0] * 4)
    src_addr: list = field(default_factory=lambda: [0] * 4)
    dst_addr: list = field(default_factory=lambda: [0] * 4)
    ctrl:     int = 0
    irq_cfg:  int = 0
    irq_read: int = 0
    

@dataclass
class DmaAddr:
    CHANNEL_STRIDE: int = 0x14
    CCR:            int = 0x00
    REN:            int = 0x04
    CTMS:           int = 0x08
    SRC_ADDR:       int = 0x0C
    DST_ADDR:       int = 0x10
    REG_GLBL_CTRL:  int = 0x50
    DMA_IRQ_CFG:    int = 0x54
    REG_IRQ_READ:   int = 0x58


class DmaController:
    """
    简单的 FLASH -> SRAM DMA 控制器

    特点：
      - 通过 CPU 配置寄存器启动一次搬运
      - 支持从 FlashSp 到 SramSp 的线性搬运(以 32bit 为粒度)
      - 使用与 UART 一致的 peripherals_bus 接口:
            set_peripherals_bus_enable()
            set_peripherals_bus_wstrb()
            set_peripherals_bus_addr()
            set_peripherals_bus_wdata()
            get_peripherals_bus_rdata()
            run()
    """

    # CTRL 寄存器位定义
    CTRL_START_BIT    = 0      # 写 1 启动一次 DMA
    CTRL_BUSY_BIT     = 1      # 只读,1 表示 DMA 正在进行
    CTRL_DONE_BIT     = 2      # 只读,1 表示上一次 DMA 完成
    CTRL_CLR_DONE_BIT = 3      # 写 1 清除 DONE 标志
    
    # Trigger SW 模式定义,最高位为 1 表示软件触发
    TRIG_SW_BIT = 31

    # GLOBAL CTRL 寄存器定义
    GLOBAL_EN_BIT = 0
    CCR_EN_BIT = 0

    @staticmethod
    def _init_logger(log_path: str = 'log/dma_running.log') -> logging.Logger:
        logger = logging.getLogger("dma")
        logger.setLevel(logging.WARNING)
        if not logger.handlers:
            fh = logging.FileHandler(log_path, mode='w', encoding='utf-8')
            fh.setFormatter(logging.Formatter('[%(levelname)s] : %(message)s (line:%(lineno)d [%(filename)s]'))
            logger.addHandler(fh)
        return logger

    def __init__(self, unit_id, flash: FlashSp, srams: list, base_addr: int = 0x40019E00,
                 log_transfer_summary: bool = False, log_path: str = 'log/dma_running.log'):
        """
        :param unit_id:              DMA 单元 ID
        :param flash:                FLASH 实例(FlashSp)
        :param srams:                SRAM 实例列表 [SramSp, SramSp, ...]
        :param base_addr:            DMA 寄存器映射的基地址,高 16bit 用于外部解码
        :param log_transfer_summary: True 时每次传输结束后在 WARNING 级别打印地址范围汇总
        :param log_path:             日志文件路径
        """
        self._logger = self._init_logger(log_path)
        self.log_transfer_summary = log_transfer_summary
        # DMA 连接组件
        self.flash = flash
        self.srams = srams if isinstance(srams, list) else [srams]
        self.unit_id = unit_id

        # 构建地址映射表 (用于快速查找地址对应的存储对象)
        self.memory_map = self._build_memory_map()

        # DMA 控制寄存器地址
        self.base_addr = base_addr

        # 状态
        self.busy: bool = False
        self.done: bool = False

        # CPU bus 暂存
        self.bus = cpu_bus()

        # 寄存器实例
        self.reg = DMAReg()
        self.reg_addr = DmaAddr()

        # print init info
        self.init()
    
    def _build_memory_map(self):
        """构建内存地址映射表，用于根据地址快速查找对应的存储对象"""
        memory_map = []
        
        # 添加 FLASH 地址范围
        flash_size = self.flash.height * self.flash.bytes
        memory_map.append({
            'obj': self.flash,
            'type': 'flash',
            'start': self.flash.base_addr,
            'end': self.flash.base_addr + flash_size - 1
        })
        self._logger.debug(f"Memory Map: FLASH [0x{self.flash.base_addr:08X} - 0x{self.flash.base_addr + flash_size - 1:08X}]")
        
        # 添加所有 SRAM 地址范围
        for idx, sram in enumerate(self.srams):
            sram_size = sram.height * sram.bytes
            memory_map.append({
                'obj': sram,
                'type': 'sram',
                'idx': idx,
                'start': sram.base_addr,
                'end': sram.base_addr + sram_size - 1
            })
            self._logger.debug(f"Memory Map: SRAM{idx} [0x{sram.base_addr:08X} - 0x{sram.base_addr + sram_size - 1:08X}]")
        
        return memory_map
    
    def _get_memory_obj(self, addr):
        """根据地址获取对应的存储对象"""
        for mem in self.memory_map:
            if mem['start'] <= addr <= mem['end']:
                return mem['obj'], mem['type']
        
        self._logger.error(f"Address 0x{addr:08X} not found in memory map!")
        return None, None
    
    def init(self):
        # 目前没有需要init的功能
        print("🐱--DMA Unit has been initialized.")
        print("🐱--DMA Unit ID is :", self.unit_id)
        print(f"🐱--Connected: 1 FLASH + {len(self.srams)} SRAM(s)")
        logging.debug("🐱--DMA Unit has been initialized.")
        logging.debug(f"🐱--DMA Unit ID is :{self.unit_id}")
        logging.debug(f"🐱--Connected: 1 FLASH + {len(self.srams)} SRAM(s)")

    # ========= peripherals_bus 接口 =========
    def set_peripherals_bus_enable(self, en: int):
        self.bus.bus_en = bool(en)

    def set_peripherals_bus_wstrb(self, wstrb: int):
        # 32bit 总线
        self.bus.bus_wstrb = wstrb & 0xF

    def set_peripherals_bus_addr(self, addr: int):
        self.bus.bus_addr = addr

    def set_peripherals_bus_wdata(self, data: int):
        # 假定上层已保证 data 为 32bit
        self.bus.bus_wdata = data & 0xFFFF_FFFF

    def get_peripherals_bus_rdata(self) -> int:
        # 使用c_int32 确保返回值为 32bit，不会和 C++ 端的int产生冲突
        # python中的int是 64 bit c++中是 32 bit
        return c_int32(self.bus.bus_rdata & 0xFFFF_FFFF).value

    def get_irq_mask(self) -> int:
        return self.reg.irq_read & self.reg.irq_cfg & 0xF

    def get_irq_o(self) -> bool:
        return self.get_irq_mask() != 0

    # ===================== 寄存器读 =====================
    def read_reg(self, en, addr):
        if not en:
            return 0
        else:
            offset = addr - self.base_addr
            channel, reg_offset = self._decode_channel_reg(offset)
            if channel is not None:
                return self._read_channel_reg(channel, reg_offset)

            read_res_map = {
                self.reg_addr.REG_GLBL_CTRL: self.reg.ctrl,
                self.reg_addr.DMA_IRQ_CFG: self.reg.irq_cfg,
                self.reg_addr.REG_IRQ_READ: self.reg.irq_read,
            }
            read_res = read_res_map.get(offset, 0)
            return read_res

    # ===================== 寄存器写 =====================
    def write_reg(self, en, wstrb, addr, data):
        if not en or wstrb == 0:
            return
        
        offset = addr - self.base_addr
        channel, reg_offset = self._decode_channel_reg(offset)
        if channel is not None:
            self._write_channel_reg(channel, reg_offset, data)
            return
        if offset == self.reg_addr.REG_IRQ_READ:
            self.reg.irq_read &= ~(data & 0xF)
            return

        reg_write_map = {
            self.reg_addr.REG_GLBL_CTRL: 'ctrl',
            self.reg_addr.DMA_IRQ_CFG: 'irq_cfg',
        }

        field = reg_write_map.get(offset, None)

        if field is None:
            return

        # 普通寄存器写入
        setattr(self.reg, field, data & 0xFFFFFFFF)

        if offset == self.reg_addr.REG_GLBL_CTRL:
            self._write_glbl_ctrl(data)


    # ===================== 特殊寄存器的启动轮询等行为 =====================
    def _decode_channel_reg(self, offset):
        if 0 <= offset < self.reg_addr.REG_GLBL_CTRL:
            channel = offset // self.reg_addr.CHANNEL_STRIDE
            reg_offset = offset % self.reg_addr.CHANNEL_STRIDE
            if channel < 4:
                return channel, reg_offset
        return None, None

    def _read_channel_reg(self, channel, reg_offset):
        read_res_map = {
            self.reg_addr.CCR: self.reg.ccr[channel],
            self.reg_addr.REN: self.reg.ren[channel],
            self.reg_addr.CTMS: self.reg.ctms[channel],
            self.reg_addr.SRC_ADDR: self.reg.src_addr[channel],
            self.reg_addr.DST_ADDR: self.reg.dst_addr[channel],
        }
        return read_res_map.get(reg_offset, 0)

    def _write_channel_reg(self, channel, reg_offset, data):
        if reg_offset == self.reg_addr.CCR:
            self.reg.ccr[channel] = data & 0xFFFFFFFF
        elif reg_offset == self.reg_addr.REN:
            self.reg.ren[channel] = data & 0xFFFFFFFF
            self._try_start_channel(channel)
        elif reg_offset == self.reg_addr.CTMS:
            self.reg.ctms[channel] = data & 0xFFFFFFFF
        elif reg_offset == self.reg_addr.SRC_ADDR:
            self.reg.src_addr[channel] = data & 0xFFFFFFFF
        elif reg_offset == self.reg_addr.DST_ADDR:
            self.reg.dst_addr[channel] = data & 0xFFFFFFFF


    def _write_glbl_ctrl(self, data):
        if(data >> self.GLOBAL_EN_BIT) & 1:
            for channel in range(4):
                self._try_start_channel(channel)

    def _try_start_channel(self, channel):
        if ((self.reg.ctrl >> self.GLOBAL_EN_BIT) & 1) == 0:
            return
        if ((self.reg.ccr[channel] >> self.CCR_EN_BIT) & 1) == 0:
            return
        if ((self.reg.ren[channel] >> self.TRIG_SW_BIT) & 1) == 0:
            return
        self._start_dma(channel)
        self.reg.ren[channel] &= ~(1 << self.TRIG_SW_BIT)
        self.reg.ccr[channel] &= ~(1 << self.CCR_EN_BIT)

    # ========= DMA 搬运核心逻辑 =========
    def _start_dma(self, channel):
        """
        CPU 写 DMA1_CTRL 启动已由 RENn 置位的软件触发通道。
        """
        if self.busy:
            return

        word_count = self.reg.ctms[channel]
        if word_count == 0:
            self.done = True
            self.reg.irq_read |= (1 << channel)
            return

        # 根据源地址获取源存储对象
        src_addr = self.reg.src_addr[channel]
        dst_addr = self.reg.dst_addr[channel]
        src_obj, src_type = self._get_memory_obj(src_addr)
        if src_obj is None:
            self._logger.error(f"Invalid source address 0x{src_addr:08X}")
            self.done = True
            return
        
        # 根据目标地址获取目标存储对象
        dst_obj, dst_type = self._get_memory_obj(dst_addr)
        if dst_obj is None:
            self._logger.error(f"Invalid destination address 0x{dst_addr:08X}")
            self.done = True
            return

        self._logger.debug(f"DMA START ch{channel}: {src_type}[0x{src_addr:X}] -> {dst_type}[0x{dst_addr:X}], words={word_count}")
        self.busy = True
        self.done = False

        # ============ 真正的搬运动作 ============
        # 仿真环境：一次性完成
        try:
            self._do_dma_transfer(channel, src_obj, src_type, dst_obj, dst_type)
        finally:
            self.busy = False
            self.done = True
            self.reg.irq_read |= (1 << channel)
            self._logger.debug("DMA DONE")
            
            if self.log_transfer_summary:
                bytes_xfered = word_count * 4
                src_end = src_addr + bytes_xfered - 1
                dst_end = dst_addr + bytes_xfered - 1
                self._logger.debug(
                    f"DMA SUMMARY ch{channel}: {src_type}[0x{src_addr:08X}~0x{src_end:08X}]"
                    f" -> {dst_type}[0x{dst_addr:08X}~0x{dst_end:08X}]"
                    f"  ({bytes_xfered} bytes)"
                )

    def _do_dma_transfer(self, channel, src_obj, src_type, dst_obj, dst_type):
        word_count = self.reg.ctms[channel]
        src_addr = self.reg.src_addr[channel]
        dst_addr = self.reg.dst_addr[channel]

        for i in range(word_count):
            s = src_addr + i * 4
            d = dst_addr + i * 4

            # 从源地址读取数据
            val = src_obj.read_cpu(True, s)
            
            # 转换为无符号32位整数，与cpu仿真器保持一致（这其实是cpu仿真器的bug，先这样吧）
            val_unsigned = val & 0xFFFFFFFF
            
            # 写入目标地址
            dst_obj.write_cpu(True, 0xF, d, val_unsigned)

            # log 记录
            self._logger.info(f"DMA[{i}/{word_count}]: {src_type}[0x{s:X}] -> {dst_type}[0x{d:X}] = 0x{val_unsigned:08X}")

    # ========= run(): 只执行寄存器访问,不做搬运 =========
    def set_ctrl_reg(self):
        """
        每周期由上层调用。
        run() 仅用于：
          1. 响应 CPU 的寄存器读写
          2. 输出寄存器内容
        绝不在 run() 中执行 DMA 数据搬运。
        """
        if not self.bus.bus_en:
            return

        self._logger.debug(f"🐱--DMA Get a req From cpu!")
        # 写寄存器
        if self.bus.bus_wstrb != 0:
            self.write_reg(self.bus.bus_en, self.bus.bus_wstrb, self.bus.bus_addr, self.bus.bus_wdata)

        # 读寄存器
        self.bus.bus_rdata = self.read_reg(self.bus.bus_en, self.bus.bus_addr)
