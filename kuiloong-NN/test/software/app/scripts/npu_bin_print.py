#!/usr/bin/env python3
"""
BIN文件读取和打印工具
支持多种显示格式:十六进制、ASCII、反汇编风格等
"""

import sys
import struct
from typing import BinaryIO

def print_hex_dump(data: bytes, offset: int = 0, bytes_per_line: int = 16, show_ascii: bool = True):
    """
    以十六进制格式打印二进制数据(类似 hexdump)
    
    参数:
        data: 要打印的字节数据
        offset: 起始地址偏移
        bytes_per_line: 每行显示的字节数
        show_ascii: 是否显示ASCII列
    """
    for i in range(0, len(data), bytes_per_line):
        # 地址列
        addr = offset + i
        line = data[i:i + bytes_per_line]
        
        # 十六进制列
        hex_part = ' '.join(f'{b:02x}' for b in line)
        hex_part = hex_part.ljust(bytes_per_line * 3 - 1)
        
        # ASCII列
        if show_ascii:
            ascii_part = ''.join(chr(b) if 32 <= b < 127 else '.' for b in line)
            print(f'{addr:08x}  {hex_part}  |{ascii_part}|')
        else:
            print(f'{addr:08x}  {hex_part}')

def print_hex_c_array(data: bytes, array_name: str = "firmware_data", bytes_per_line: int = 12):
    """
    以C数组格式打印(用于嵌入代码)
    """
    print(f'const unsigned char {array_name}[] = {{')
    for i in range(0, len(data), bytes_per_line):
        line = data[i:i + bytes_per_line]
        hex_values = ', '.join(f'0x{b:02x}' for b in line)
        if i + bytes_per_line < len(data):
            print(f'    {hex_values},')
        else:
            print(f'    {hex_values}')
    print(f'}};')
    print(f'const unsigned int {array_name}_len = {len(data)};')

def print_instructions(data: bytes, offset: int = 0, arch: str = 'riscv32'):
    """
    以指令格式打印(简化版,仅显示十六进制)
    
    对于RISC-V,指令是4字节对齐的
    """
    if arch == 'riscv32':
        instruction_size = 4
        print(f"{'地址':<12} {'机器码':<12} {'说明'}")
        print("-" * 50)
        
        for i in range(0, len(data), instruction_size):
            if i + instruction_size <= len(data):
                addr = offset + i
                instr_bytes = data[i:i + instruction_size]
                # RISC-V是小端序
                instr_word = struct.unpack('<I', instr_bytes)[0]
                print(f'{addr:08x}    {instr_word:08x}    ; bytes: {" ".join(f"{b:02x}" for b in instr_bytes)}')
            else:
                # 处理不完整的指令
                remaining = data[i:]
                addr = offset + i
                hex_str = " ".join(f"{b:02x}" for b in remaining)
                print(f'{addr:08x}    (incomplete) {hex_str}')

def print_statistics(data: bytes):
    """打印文件统计信息"""
    print("\n" + "=" * 60)
    print("文件统计信息")
    print("=" * 60)
    print(f"总字节数: {len(data)} bytes ({len(data)/1024:.2f} KB)")
    
    # 统计字节值分布
    byte_counts = [0] * 256
    for b in data:
        byte_counts[b] += 1
    
    # 找出最常见的字节
    common_bytes = sorted(enumerate(byte_counts), key=lambda x: x[1], reverse=True)[:5]
    print(f"\n最常见的字节值:")
    for value, count in common_bytes:
        percentage = (count / len(data)) * 100
        print(f"  0x{value:02x}: {count} 次 ({percentage:.1f}%)")
    
    # 检查是否全是0
    zero_count = byte_counts[0]
    if zero_count > len(data) * 0.5:
        print(f"\n⚠️  警告: {zero_count} 字节为0 ({zero_count/len(data)*100:.1f}%), 可能存在大量空白区域")
    
    # 熵分析(简单版)
    non_zero = len(data) - zero_count
    print(f"\n非零字节: {non_zero} ({non_zero/len(data)*100:.1f}%)")

def find_sections(data: bytes, threshold: int = 256):
    """
    尝试识别文件中的不同区域
    基于连续零字节的长度来分割
    """
    sections = []
    start = 0
    zero_count = 0
    in_zero_region = False
    
    for i, b in enumerate(data):
        if b == 0:
            zero_count += 1
            if not in_zero_region and zero_count >= threshold:
                # 发现大片零区域
                if i - zero_count > start:
                    sections.append(('DATA', start, i - zero_count))
                in_zero_region = True
                start = i - zero_count
        else:
            if in_zero_region and zero_count >= threshold:
                # 零区域结束
                sections.append(('ZERO', start, i))
                start = i
                in_zero_region = False
            zero_count = 0
    
    # 处理最后一个区域
    if start < len(data):
        if in_zero_region:
            sections.append(('ZERO', start, len(data)))
        else:
            sections.append(('DATA', start, len(data)))
    
    return sections

def print_sections(data: bytes, sections: list):
    """打印识别出的区域"""
    print("\n" + "=" * 60)
    print("识别的文件区域")
    print("=" * 60)
    print(f"{'类型':<10} {'起始地址':<12} {'结束地址':<12} {'大小':<15}")
    print("-" * 60)
    
    for section_type, start, end in sections:
        size = end - start
        print(f"{section_type:<10} 0x{start:08x}   0x{end:08x}   {size:>6} bytes ({size/1024:.1f} KB)")

def main():
    if len(sys.argv) < 2:
        print("用法: python bin_reader.py <bin文件> [选项]")
        print("\n选项:")
        print("  --format=hex       : 十六进制转储(默认)")
        print("  --format=c-array   : C数组格式")
        print("  --format=instr     : 指令格式(RISC-V)")
        print("  --offset=<地址>    : 起始地址偏移(十六进制)")
        print("  --length=<字节数>  : 只显示前N个字节")
        print("  --no-ascii         : 不显示ASCII列")
        print("  --stats            : 显示统计信息")
        print("  --sections         : 尝试识别文件区域")
        print("  --output=<文件>    : 将输出写入指定文件")
        print("\n示例:")
        print("  python scripts/npu_bin_print.py firmware.bin")
        print("  python scripts/npu_bin_print.py firmware.bin --format=c-array")
        print("  python scripts/npu_bin_print.py firmware.bin --offset=0x400 --length=256")
        print("  python scripts/npu_bin_print.py firmware.bin --stats --sections")
        print("  python scripts/npu_bin_print.py firmware.bin --output=build/dump.txt")
        print("  python scripts/npu_bin_print.py firmware.bin --format=c-array --output=build/firmware.h")
        sys.exit(1)
    
    filename = sys.argv[1]
    
    # 解析选项
    format_type = 'hex'
    offset = 0
    length = None
    show_ascii = True
    show_stats = False
    show_sections = False
    output_file = None
    
    for arg in sys.argv[2:]:
        if arg.startswith('--format='):
            format_type = arg.split('=')[1]
        elif arg.startswith('--offset='):
            offset_str = arg.split('=')[1]
            offset = int(offset_str, 16) if offset_str.startswith('0x') else int(offset_str)
        elif arg.startswith('--length='):
            length = int(arg.split('=')[1])
        elif arg == '--no-ascii':
            show_ascii = False
        elif arg == '--stats':
            show_stats = True
        elif arg == '--sections':
            show_sections = True
        elif arg.startswith('--output='):
            output_file = arg.split('=')[1]
    
    # 读取文件
    try:
        with open(filename, 'rb') as f:
            data = f.read()
    except FileNotFoundError:
        print(f"错误: 文件 '{filename}' 不存在")
        sys.exit(1)
    except Exception as e:
        print(f"错误: 无法读取文件: {e}")
        sys.exit(1)
    
    # 设置输出目标
    output = None
    if output_file:
        try:
            output = open(output_file, 'w', encoding='utf-8')
            # 重定向标准输出到文件
            original_stdout = sys.stdout
            sys.stdout = output
        except Exception as e:
            print(f"错误: 无法创建输出文件 '{output_file}': {e}")
            sys.exit(1)
    
    print(f"读取文件: {filename}")
    print(f"文件大小: {len(data)} bytes ({len(data)/1024:.2f} KB)")
    print()
    
    # 截取数据
    if length:
        data = data[:length]
        print(f"显示前 {length} 字节\n")
    
    # 显示统计信息
    if show_stats:
        print_statistics(data)
    
    # 识别区域
    if show_sections:
        sections = find_sections(data)
        print_sections(data, sections)
    
    # 根据格式显示数据
    print("\n" + "=" * 60)
    if format_type == 'hex':
        print("十六进制转储")
        print("=" * 60)
        print_hex_dump(data, offset, show_ascii=show_ascii)
    elif format_type == 'c-array':
        print("C数组格式")
        print("=" * 60)
        array_name = filename.replace('.bin', '').replace('.', '_')
        print_hex_c_array(data, array_name)
    elif format_type == 'instr':
        print("指令格式 (RISC-V)")
        print("=" * 60)
        print_instructions(data, offset)
    else:
        print(f"未知格式: {format_type}")
        if output:
            sys.stdout = original_stdout
            output.close()
        sys.exit(1)
    
    # 恢复标准输出并关闭文件
    if output:
        sys.stdout = original_stdout
        output.close()
        print(f"\n✅ 输出已保存到: {output_file}")

if __name__ == "__main__":
    main()