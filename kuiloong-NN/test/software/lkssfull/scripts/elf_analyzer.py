#!/usr/bin/env python3
"""
ELF符号大小分析脚本 - 增强版 (带64KB READONLY段限制)
分析从objdump或nm输出的符号表，计算代码段、数据段和只读数据段的符号大小
并检查READONLY段是否超过64KB限制
"""

import sys
import re
import argparse
from typing import List, Tuple, Dict

# 内存段大小限制 (根据链接脚本 firmware.lds)
RAM_A_SIZE_LIMIT = 32 * 1024  # ram_a: rodata + data
RAM_B_SIZE_LIMIT = 32 * 1024  # ram_b: bss
ROM_SIZE_LIMIT = 16 * 1024    # rom: text (code)

def parse_symbol_line(line: str) -> Tuple[str, int, str, str]:
    """解析符号表行，返回(地址, 地址值, 类型, 符号名)"""
    match = re.match(r'^([0-9a-fA-F]{8,16})\s+([TtRrBbDdWwAaVvCcSsUu])\s+(.+)$', line.strip())
    if match:
        addr_str, symbol_type, symbol_name = match.groups()
        addr_value = int(addr_str, 16)
        return (addr_str, addr_value, symbol_type, symbol_name)
    return None

def clean_symbol_name(name: str) -> str:
    """清理符号名，解码C++修饰名"""
    replacements = {
        '*Z': '_Z',
        '*': '',
    }
    
    cleaned = name
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)
    
    if cleaned.startswith('_Z'):
        if 'malloc' in cleaned:
            return 'malloc_related'
        elif 'printf' in cleaned:
            return 'printf_related'
        elif 'Kui' in cleaned:
            return cleaned
        else:
            return cleaned
    
    return cleaned

def get_symbol_section_name(symbol_type: str) -> str:
    """根据符号类型返回段名称"""
    section_mapping = {
        'T': 'Text (Global Code)',
        't': 'Text (Local Code)', 
        'D': 'Data (Global Initialized)',
        'd': 'Data (Local Initialized)',
        'B': 'BSS (Global Uninitialized)',
        'b': 'BSS (Local Uninitialized)',
        'R': 'Read-only Data (Global)',
        'r': 'Read-only Data (Local)',
        'W': 'Weak Symbol',
        'w': 'Weak Symbol (Local)',
        'A': 'Absolute Symbol',
        'V': 'Weak Object (Global)',
        'v': 'Weak Object (Local)',
        'C': 'Common Symbol',
        'S': 'Small Object (Global)',
        's': 'Small Object (Local)',
        'U': 'Undefined Symbol',
        'u': 'Undefined Symbol (Local)'
    }
    return section_mapping.get(symbol_type, f'Unknown ({symbol_type})')

def analyze_symbols_by_section(symbol_data: str) -> Dict[str, List[Dict]]:
    """按段分析符号大小"""
    lines = symbol_data.strip().split('\n')
    all_symbols = []
    
    # 边界标记符号（不占实际空间）
    boundary_markers = {'__text_start__', '__text_end__', '__rodata_start__', '__rodata_end__',
                       '__data_start__', '__data_end__', '__bss_start__', '__bss_end__'}
    
    for line in lines:
        if line.strip():
            parsed = parse_symbol_line(line)
            if parsed:
                addr_str, addr_value, symbol_type, symbol_name = parsed
                all_symbols.append({
                    'address': addr_value,
                    'addr_str': addr_str,
                    'type': symbol_type,
                    'section': get_symbol_section_name(symbol_type),
                    'name': symbol_name,
                    'clean_name': clean_symbol_name(symbol_name),
                    'size': 0,
                    'is_boundary': symbol_name in boundary_markers
                })
    
    sections = {
        'code': [s for s in all_symbols if s['type'] in ['T', 't']],
        'data': [s for s in all_symbols if s['type'] in ['D', 'd']],
        'readonly': [s for s in all_symbols if s['type'] in ['R', 'r']],
        'bss': [s for s in all_symbols if s['type'] in ['B', 'b']],
        'other': [s for s in all_symbols if s['type'] not in ['T', 't', 'D', 'd', 'R', 'r', 'B', 'b']]
    }
    
    # 定义合理的地址空间范围（用于检测跨空间跳跃）
    MAX_REASONABLE_SIZE = 1 * 1024 * 1024  # 1MB，超过此值认为是跨地址空间
    
    for section_name, symbols in sections.items():
        if symbols:
            symbols.sort(key=lambda x: x['address'])
            
            for i in range(len(symbols) - 1):
                curr = symbols[i]
                next_sym = symbols[i + 1]
                
                # 跳过边界标记符号的大小计算
                if curr['is_boundary']:
                    curr['size'] = 0
                    continue
                
                calculated_size = next_sym['address'] - curr['address']
                
                # 检测跨地址空间（异常大的间隔）
                if calculated_size > MAX_REASONABLE_SIZE:
                    curr['size'] = 0  # 标记为未知大小
                else:
                    curr['size'] = calculated_size
            
            symbols[-1]['size'] = 0
    
    return sections

def analyze_memory_overflow(sections: Dict[str, List[Dict]]) -> Dict:
    """分析各内存段是否超过限制，并提供优化建议"""
    results = {}
    
    # 检查 ROM (code段)
    code_symbols = [s for s in sections.get('code', []) if s['size'] > 0]
    code_size = sum(s['size'] for s in code_symbols)
    results['rom'] = {
        'name': 'ROM (代码段)',
        'limit': ROM_SIZE_LIMIT,
        'total_size': code_size,
        'overflow': code_size > ROM_SIZE_LIMIT,
        'excess': code_size - ROM_SIZE_LIMIT if code_size > ROM_SIZE_LIMIT else 0,
        'symbols': code_symbols
    }
    
    # 检查 RAM_A (rodata + data)
    readonly_symbols = [s for s in sections.get('readonly', []) if s['size'] > 0]
    data_symbols = [s for s in sections.get('data', []) if s['size'] > 0]
    ram_a_symbols = readonly_symbols + data_symbols
    ram_a_size = sum(s['size'] for s in ram_a_symbols)
    results['ram_a'] = {
        'name': 'RAM_A (.rodata + .data)',
        'limit': RAM_A_SIZE_LIMIT,
        'total_size': ram_a_size,
        'overflow': ram_a_size > RAM_A_SIZE_LIMIT,
        'excess': ram_a_size - RAM_A_SIZE_LIMIT if ram_a_size > RAM_A_SIZE_LIMIT else 0,
        'symbols': ram_a_symbols,
        'rodata_size': sum(s['size'] for s in readonly_symbols),
        'data_size': sum(s['size'] for s in data_symbols)
    }
    
    # 检查 RAM_B (bss段)
    bss_symbols = [s for s in sections.get('bss', []) if s['size'] > 0]
    bss_size = sum(s['size'] for s in bss_symbols)
    results['ram_b'] = {
        'name': 'RAM_B (.bss)',
        'limit': RAM_B_SIZE_LIMIT,
        'total_size': bss_size,
        'overflow': bss_size > RAM_B_SIZE_LIMIT,
        'excess': bss_size - RAM_B_SIZE_LIMIT if bss_size > RAM_B_SIZE_LIMIT else 0,
        'symbols': bss_symbols
    }
    
    # 为每个溢出段找出需要移除的符号
    for region_key, region_info in results.items():
        if region_info['overflow'] and region_info['symbols']:
            sorted_symbols = sorted(region_info['symbols'], key=lambda x: x['size'], reverse=True)
            symbols_to_remove = []
            cumulative_removed = 0
            for symbol in sorted_symbols:
                symbols_to_remove.append(symbol)
                cumulative_removed += symbol['size']
                if cumulative_removed >= region_info['excess']:
                    break
            region_info['symbols_to_remove'] = symbols_to_remove
        else:
            region_info['symbols_to_remove'] = []
    
    return results

def format_size(size: int) -> str:
    """格式化大小显示"""
    if size == 0:
        return "Unknown"
    elif size < 1024:
        return f"{size} bytes"
    else:
        return f"{size} bytes ({size/1024:.1f} KB)"

def analyze_data_patterns(symbols: List[Dict]) -> Dict:
    """分析数据符号的模式"""
    patterns = {
        'string_literals': [],
        'constants': [],
        'arrays': [],
        'vtables': [],
        'global_vars': [],
        'other': []
    }
    
    for symbol in symbols:
        name = symbol['name'].lower()
        clean_name = symbol['clean_name'].lower()
        
        if any(keyword in name for keyword in ['str', 'string', '.LC']):
            patterns['string_literals'].append(symbol)
        elif any(keyword in name for keyword in ['const', 'CONST']):
            patterns['constants'].append(symbol)
        elif any(keyword in name for keyword in ['array', 'table', 'list']):
            patterns['arrays'].append(symbol)
        elif any(keyword in name for keyword in ['vtbl', 'vtable', '_ZTV']):
            patterns['vtables'].append(symbol)
        elif symbol['type'] in ['D', 'd'] and not any(keyword in name for keyword in ['_Z', '__']):
            patterns['global_vars'].append(symbol)
        else:
            patterns['other'].append(symbol)
    
    return patterns

def print_memory_overflow_analysis(memory_results: Dict):
    """打印内存段溢出分析"""
    print(f"\n🔍 内存段容量检查 (基于 firmware.lds):")
    print("=" * 80)
    
    for region_key in ['rom', 'ram_a', 'ram_b']:
        if region_key not in memory_results:
            continue
            
        info = memory_results[region_key]
        print(f"\n📦 {info['name']}:")
        print("-" * 80)
        print(f"   段大小限制: {format_size(info['limit'])}")
        print(f"   当前总大小: {format_size(info['total_size'])}")
        
        # RAM_A特殊显示 rodata+data 分布
        if region_key == 'ram_a' and 'rodata_size' in info:
            print(f"   ├─ .rodata: {format_size(info['rodata_size'])}")
            print(f"   └─ .data:   {format_size(info['data_size'])}")
        
        if info['overflow']:
            print(f"   ⚠️  状态: 超出限制!")
            print(f"   超出大小: {format_size(info['excess'])}")
            
            if info['symbols_to_remove']:
                print(f"\n   ❌ 需要移除/优化的符号 (共{len(info['symbols_to_remove'])}个):")
                print("   " + "-" * 76)
                print(f"   {'地址':<12} {'大小':<16} {'符号名'}")
                print("   " + "-" * 76)
                
                for symbol in info['symbols_to_remove'][:10]:  # 只显示前10个
                    print(f"   {symbol['addr_str']:<12} {format_size(symbol['size']):<16} {symbol['clean_name'][:45]}")
                
                if len(info['symbols_to_remove']) > 10:
                    print(f"   ... 还有 {len(info['symbols_to_remove']) - 10} 个符号")
                
                # 优化建议
                patterns = analyze_data_patterns(info['symbols_to_remove'])
                suggestions = []
                
                if patterns['string_literals']:
                    total = sum(s['size'] for s in patterns['string_literals'])
                    suggestions.append(f"• 字符串字面量占 {format_size(total)} - 考虑压缩或移除调试信息")
                
                if patterns['constants']:
                    total = sum(s['size'] for s in patterns['constants'])
                    suggestions.append(f"• 常量数据占 {format_size(total)} - 考虑代码生成或外部存储")
                
                if patterns['arrays']:
                    total = sum(s['size'] for s in patterns['arrays'])
                    suggestions.append(f"• 数组/表占 {format_size(total)} - 考虑运行时计算")
                
                if suggestions:
                    print(f"\n   💡 优化建议:")
                    for suggestion in suggestions:
                        print(f"      {suggestion}")
        else:
            print(f"   ✅ 状态: 符合限制")
            remaining = info['limit'] - info['total_size']
            usage_percent = (info['total_size'] / info['limit'] * 100) if info['limit'] > 0 else 0
            print(f"   剩余空间: {format_size(remaining)} ({usage_percent:.1f}% 已用)")

def print_section_analysis(section_name: str, symbols: List[Dict], show_details: bool = True):
    """打印特定段的分析结果"""
    if not symbols:
        print(f"\n📂 {section_name.upper()} 段: 无符号")
        return
    
    symbols_with_size = [s for s in symbols if s['size'] > 0]
    total_symbols = len(symbols)
    analyzable_symbols = len(symbols_with_size)
    
    print(f"\n📂 {section_name.upper()} 段分析:")
    print("=" * 60)
    print(f"   总符号数量: {total_symbols}")
    print(f"   可分析大小: {analyzable_symbols}")
    
    if symbols_with_size:
        total_size = sum(s['size'] for s in symbols_with_size)
        avg_size = total_size // analyzable_symbols
        print(f"   总段大小: {format_size(total_size)}")
        print(f"   平均符号大小: {format_size(avg_size)}")
        
        large_symbols = sorted(symbols_with_size, key=lambda x: x['size'], reverse=True)
        print(f"\n🔝 最大的10个符号:")
        print("-" * 60)
        print(f"{'地址':<12} {'大小':<16} {'类型':<20} {'符号名'}")
        print("-" * 60)
        
        for symbol in large_symbols[:10]:
            size_str = format_size(symbol['size'])
            print(f"{symbol['addr_str']:<12} {size_str:<16} {symbol['section']:<20} {symbol['clean_name'][:40]}")
        
        if section_name in ['data', 'readonly']:
            patterns = analyze_data_patterns(symbols_with_size)
            print(f"\n🎯 {section_name.upper()}段模式分析:")
            print("-" * 60)
            
            pattern_names = {
                'string_literals': '字符串字面量',
                'constants': '常量',
                'arrays': '数组/表',
                'vtables': '虚函数表',
                'global_vars': '全局变量',
                'other': '其他'
            }
            
            for pattern_key, pattern_symbols in patterns.items():
                if pattern_symbols:
                    pattern_size = sum(s['size'] for s in pattern_symbols)
                    pattern_count = len(pattern_symbols)
                    print(f"   {pattern_names[pattern_key]}: {pattern_count}个, {format_size(pattern_size)}")
                    
                    top_symbols = sorted(pattern_symbols, key=lambda x: x['size'], reverse=True)[:3]
                    for sym in top_symbols:
                        print(f"     • {sym['addr_str']}: {format_size(sym['size'])} - {sym['clean_name'][:50]}")
    
    if show_details:
        print(f"\n📋 完整符号列表:")
        print("-" * 60)
        print(f"{'地址':<12} {'大小':<12} {'类型':<20} {'符号名'}")
        print("-" * 60)
        
        for symbol in symbols:
            size_str = format_size(symbol['size'])
            print(f"{symbol['addr_str']:<12} {size_str:<12} {symbol['section']:<20} {symbol['clean_name'][:40]}")

def print_comprehensive_analysis(sections: Dict[str, List[Dict]]):
    """打印综合分析结果"""
    print("=" * 80)
    print("ELF符号综合分析报告 (基于 firmware.lds 内存布局)")
    print("=" * 80)
    
    total_symbols = sum(len(symbols) for symbols in sections.values())
    print(f"\n📊 总体统计:")
    print(f"   符号总数: {total_symbols}")
    
    for section_name, symbols in sections.items():
        if symbols:
            symbols_with_size = [s for s in symbols if s['size'] > 0]
            total_size = sum(s['size'] for s in symbols_with_size)
            print(f"   {section_name.upper()}段: {len(symbols)}个符号, {format_size(total_size)}")
    
    # 内存段溢出检查
    memory_results = analyze_memory_overflow(sections)
    print_memory_overflow_analysis(memory_results)
    
    # 各段详细分析
    section_order = ['code', 'data', 'readonly', 'bss', 'other']
    for section_name in section_order:
        if section_name in sections:
            print_section_analysis(section_name, sections[section_name], show_details=False)
    
    # 跨段分析
    print(f"\n🔍 跨段分析:")
    print("=" * 60)
    
    all_symbols_with_size = []
    for symbols in sections.values():
        all_symbols_with_size.extend([s for s in symbols if s['size'] > 0])
    
    kui_symbols = [s for s in all_symbols_with_size if 'Kui' in s['name']]
    if kui_symbols:
        kui_by_section = {}
        for sym in kui_symbols:
            section = sym['section']
            if section not in kui_by_section:
                kui_by_section[section] = []
            kui_by_section[section].append(sym)
        
        print(f"KuiLoong相关符号分布:")
        for section, syms in kui_by_section.items():
            total_size = sum(s['size'] for s in syms)
            print(f"   {section}: {len(syms)}个, {format_size(total_size)}")

def generate_enhanced_report(sections: Dict[str, List[Dict]], report_filename: str = "enhanced_elf_analysis_report.txt") -> bool:
    """生成增强的ELF分析报告文件"""
    try:
        with open(report_filename, 'w', encoding='utf-8') as f:
            old_stdout = sys.stdout
            sys.stdout = f
            print_comprehensive_analysis(sections)
            
            for section_name, symbols in sections.items():
                if symbols:
                    print(f"\n" + "="*80)
                    print(f"{section_name.upper()}段详细符号列表")
                    print("="*80)
                    print_section_analysis(section_name, symbols, show_details=True)
            
            sys.stdout = old_stdout
        
        print(f"\n✅ 详细报告已保存到: {report_filename}")
        return True
    except Exception as e:
        print(f"⚠️  保存报告时出错: {e}")
        return False

def main():
    parser = argparse.ArgumentParser(
        description='ELF符号大小分析脚本 - 分析代码段、数据段内存使用情况',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python elf_analyzer.py symbols.txt
  python elf_analyzer.py symbols.txt -o report.txt
  python elf_analyzer.py -i symbols.txt --output analysis_report.txt

符号表文件可以通过以下命令生成:
  nm -S your_binary > symbols.txt
  objdump -t your_binary > symbols.txt
        """
    )
    
    parser.add_argument('input_file', nargs='?', metavar='符号表文件',
                        help='符号表文件路径 (nm或objdump输出)')
    parser.add_argument('-i', '--input', dest='input_file_flag',
                        help='符号表文件路径 (替代位置参数)')
    parser.add_argument('-o', '--output', default='enhanced_elf_analysis_report.txt',
                        help='输出报告文件路径 (默认: enhanced_elf_analysis_report.txt)')
    
    args = parser.parse_args()
    
    # 优先使用 -i 参数，否则使用位置参数
    input_file = args.input_file_flag or args.input_file
    
    if not input_file:
        parser.print_help()
        sys.exit(1)
    
    try:
        with open(input_file, 'r') as f:
            symbol_data = f.read()
    except FileNotFoundError:
        print(f"错误: 文件 '{input_file}' 不存在")
        sys.exit(1)
    
    sections = analyze_symbols_by_section(symbol_data)
    print_comprehensive_analysis(sections)
    generate_enhanced_report(sections, args.output)

if __name__ == "__main__":
    main()