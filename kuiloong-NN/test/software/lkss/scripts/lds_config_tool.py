import re
import os
import sys
import json
from typing import Dict, Optional, Union

class LinkerScriptModifier:
    """
    专门用于修改RISC-V链接脚本的工具类
    """
    
    def __init__(self, file_path: str):
        self.file_path = file_path
        self.backup_path = file_path + '.backup'
        with open(file_path, 'r', encoding='utf-8') as f:
            self.content = f.read()
        self.original_content = self.content
    
    def backup_original(self):
        """创建原始文件的备份"""
        with open(self.backup_path, 'w', encoding='utf-8') as f:
            f.write(self.original_content)
        print(f"原始文件已备份到: {self.backup_path}")
    
    def modify_memory_section(self, section_name: str, origin: Optional[str] = None, 
                            length: Optional[str] = None, attributes: Optional[str] = None):
        """
        修改MEMORY段中的参数
        
        Args:
            section_name: 内存段名称 ('rom' 或 'ram')
            origin: 起始地址，如 '0x00000000'
            length: 长度，如 '256k', '512K', '1M'
            attributes: 属性，如 'x!raiw', 'rw!xai'
        """
        # 构建正则表达式模式
        pattern = rf'({section_name}\s*\()([^)]+)(\)\s*:\s*ORIGIN\s*=\s*)([^,]+)(,\s*LENGTH\s*=\s*)([^\s\n]+)'
        
        def replacer(match):
            name_part = match.group(1)  # "rom ("
            old_attrs = match.group(2)  # 原属性
            middle_part = match.group(3)  # ") : ORIGIN = "
            old_origin = match.group(4)  # 原起始地址
            length_part = match.group(5)  # ", LENGTH = "
            old_length = match.group(6)  # 原长度
            
            new_attrs = attributes if attributes is not None else old_attrs
            new_origin = origin if origin is not None else old_origin
            new_length = length if length is not None else old_length
            
            return f"{name_part}{new_attrs}{middle_part}{new_origin}{length_part}{new_length}"
        
        self.content = re.sub(pattern, replacer, self.content)
        print(f"已修改 {section_name} 段: origin={origin}, length={length}, attributes={attributes}")
    
    def modify_stack_address(self, stack_address: str):
        """
        修改堆栈起始地址
        
        Args:
            stack_address: 新的堆栈地址，如 '0x1003FFFC'
        """
        pattern = r'(linker_stack_start\s*=\s*)([^;]+)(;)'
        replacement = rf'\g<1>{stack_address}\g<3>'
        self.content = re.sub(pattern, replacement, self.content)
        print(f"已修改堆栈地址为: {stack_address}")
    
    def modify_base_address(self, base_address: str):
        """
        修改基础地址 (. = 0x00000000;)
        
        Args:
            base_address: 新的基础地址，如 '0x08000000'
        """
        pattern = r'(\.\s*=\s*)0x00000000(;)'
        replacement = rf'\g<1>{base_address}\g<2>'
        self.content = re.sub(pattern, replacement, self.content)
        print(f"已修改基础地址为: {base_address}")
    
    def get_current_memory_layout(self) -> Dict[str, Dict[str, str]]:
        """
        获取当前的内存布局信息
        
        Returns:
            包含内存段信息的字典
        """
        memory_info = {}
        
        # 匹配MEMORY块中的所有段
        memory_block = re.search(r'MEMORY\s*\{([^}]+)\}', self.content, re.DOTALL)
        if memory_block:
            memory_content = memory_block.group(1)
            
            # 匹配每个内存段
            pattern = r'(\w+)\s*\(([^)]+)\)\s*:\s*ORIGIN\s*=\s*([^,]+),\s*LENGTH\s*=\s*([^\s\n]+)'
            matches = re.findall(pattern, memory_content)
            
            for name, attrs, origin, length in matches:
                memory_info[name.strip()] = {
                    'attributes': attrs.strip(),
                    'origin': origin.strip(),
                    'length': length.strip()
                }
        
        return memory_info
    
    def get_stack_address(self) -> str:
        """获取当前堆栈地址"""
        match = re.search(r'linker_stack_start\s*=\s*([^;]+);', self.content)
        return match.group(1).strip() if match else "未找到"
    
    def print_current_config(self):
        """打印当前配置信息"""
        print("=== 当前链接脚本配置 ===")
        
        # 内存布局
        memory_layout = self.get_current_memory_layout()
        print("\n内存布局:")
        for name, info in memory_layout.items():
            print(f"  {name}:")
            print(f"    属性: {info['attributes']}")
            print(f"    起始: {info['origin']}")
            print(f"    长度: {info['length']}")
        
        # 堆栈地址
        stack_addr = self.get_stack_address()
        print(f"\n堆栈地址: {stack_addr}")
        
        # 基础地址
        base_match = re.search(r'\.\s*=\s*([^;]+);', self.content)
        base_addr = base_match.group(1).strip() if base_match else "未找到"
        print(f"基础地址: {base_addr}")
    
    def save(self, output_path: Optional[str] = None):
        """
        保存修改后的文件
        
        Args:
            output_path: 输出路径，如果为None则覆盖原文件
        """
        save_path = output_path or self.file_path
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write(self.content)
        print(f"文件已保存到: {save_path}")
    
    def reset(self):
        """重置为原始内容"""
        self.content = self.original_content
        print("已重置为原始内容")


def read_json(file_path: str, debug: bool) -> Dict[str, Union[str, Dict[str, str]]]:
    """读取JSON配置文件"""
    with open('rv32_linker.json', 'r', encoding='utf-8') as f:
        config = json.load(f)

    if debug==True:
        print(type(config))
        print(config)
        print(sys.getsizeof(config), "bytes")

    return config

# 使用示例
def modify_lds():
    config = read_json('rv32_linker.json', debug=True)
    
    # 创建修改器实例
    modifier = LinkerScriptModifier('firmware_example.lds')
    
    # 备份原始文件
    # modifier.backup_original()
    
    # 查看当前配置
    print("修改前的配置:")
    modifier.print_current_config()
    
    # 修改ROM段 - 增加到512K
    modifier.modify_memory_section('rom', origin=config["rom"]["origin"], length=config["rom"]["length"])

    # 修改RAM段 - 调整起始地址和大小
    modifier.modify_memory_section('ram', origin=config["ram"]["origin"], length=config["ram"]["length"])

    # 修改基础地址
    modifier.modify_base_address(config["base_address"])
    
    # 修改堆栈地址
    modifier.modify_stack_address(config["stack_address"])

    print("\n" + "="*50)
    print("修改后的配置:")
    modifier.print_current_config()
    
    # 保存到新文件
    modifier.save('firmware.lds')
    
    # 如果需要恢复原始内容
    # modifier.reset()
    # modifier.save()

if __name__ == "__main__":
    modify_lds()