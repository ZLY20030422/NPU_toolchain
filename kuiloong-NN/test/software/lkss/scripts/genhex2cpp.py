#!/usr/bin/env python3
"""
Hex to C++ Converter
Converts hex files and TOML configuration to C++ global arrays
"""

import os
import sys
import toml
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Any
import struct
import textwrap

class HexToCppConverter:
    """Converter class for hex files to C++ arrays based on TOML configuration"""
    
    def __init__(self, toml_config: Dict[str, Any]):
        """
        Initialize converter with TOML configuration
        
        Args:
            toml_config: Dictionary containing TOML configuration
        """
        self.config = toml_config['quant_node_profile']
        self.name = self.config['name']
        self.type = self.config['type']
        self.scale = self.config['scale']
        
        # Parse shapes
        self.input_shape = self.config['input_shape']
        self.weight_shape = self.config['weight_shape']
        self.bias_shape = self.config['bias_shape']
        self.output_shape = self.config['output_shape']
        
        # Parse data types
        self.activation_width = self.config['activation_width']
        self.weight_width = self.config['weight_width']
        self.bias_width = self.config['bias_width']
        
        # Parse other configurations
        self.memory_endianness = self.config['memory_endianness']
        self.storage_format = self.config['storage_format']
        self.file_list = self.config['file_list']
        
        # Map data widths to C++ types
        self.type_mapping = {
            'int8': 'int8_t',
            'uint8': 'uint8_t',
            'int16': 'int16_t',
            'uint16': 'uint16_t',
            'int32': 'int32_t',
            'uint32': 'uint32_t'
        }
        
    def calculate_element_count(self, shape: List[int]) -> int:
        """
        Calculate total number of elements from shape
        
        Args:
            shape: List of dimensions
            
        Returns:
            Total element count
        """
        count = 1
        for dim in shape:
            if dim > 0:  # Ignore zero dimensions
                count *= dim
        return count
    
    def parse_hex_file(self, hex_file_path: str) -> List[int]:
        """
        Parse hex file and return list of byte values
        
        Args:
            hex_file_path: Path to hex file
            
        Returns:
            List of byte values
        """
        bytes_list = []
        
        try:
            with open(hex_file_path, 'r') as f:
                for line in f:
                    # Remove any whitespace and newlines
                    line = line.strip()
                    if not line:
                        continue
                    
                    # Process hex string in chunks of 2 (1 byte)
                    for i in range(0, len(line), 2):
                        if i + 1 < len(line):
                            hex_byte = line[i:i+2]
                            bytes_list.append(int(hex_byte, 16))
        except FileNotFoundError:
            print(f"Warning: File {hex_file_path} not found")
            return []
        except Exception as e:
            print(f"Error parsing {hex_file_path}: {e}")
            return []
            
        return bytes_list
    
    def convert_bytes_to_values(self, bytes_list: List[int], data_type: str, 
                              element_count: int) -> List[int]:
        """
        Convert byte list to typed values based on data type and endianness
        
        Args:
            bytes_list: List of bytes
            data_type: Data type (e.g., 'int8', 'int16')
            element_count: Number of elements expected
            
        Returns:
            List of converted values
        """
        values = []
        
        # Determine byte size and format string for struct
        is_little_endian = 'Small' in self.memory_endianness or 'Little' in self.memory_endianness
        endian_prefix = '<' if is_little_endian else '>'
        
        if 'int8' in data_type or 'uint8' in data_type:
            byte_size = 1
            format_char = 'b' if 'int8' == data_type else 'B'
        elif 'int16' in data_type or 'uint16' in data_type:
            byte_size = 2
            format_char = 'h' if 'int16' == data_type else 'H'
        elif 'int32' in data_type or 'uint32' in data_type:
            byte_size = 4
            format_char = 'i' if 'int32' == data_type else 'I'
        else:
            byte_size = 1
            format_char = 'b'
        
        # Convert bytes to values
        for i in range(0, len(bytes_list), byte_size):
            if i + byte_size <= len(bytes_list):
                byte_chunk = bytes(bytes_list[i:i+byte_size])
                if len(byte_chunk) == byte_size:
                    value = struct.unpack(endian_prefix + format_char, byte_chunk)[0]
                    values.append(value)
            
            if len(values) >= element_count:
                break
        
        # Pad with zeros if necessary
        while len(values) < element_count:
            values.append(0)
            
        return values[:element_count]
    
    def format_array_values(self, values: List[int], columns: int = 16) -> str:
        """
        Format values into C++ array initialization format
        
        Args:
            values: List of values
            columns: Number of values per line
            
        Returns:
            Formatted string for array initialization
        """
        lines = []
        for i in range(0, len(values), columns):
            chunk = values[i:i+columns]
            # Format values with proper width
            formatted_values = [f"{v:4d}" for v in chunk]
            line = "    " + ", ".join(formatted_values)
            if i + columns < len(values):
                line += ","
            lines.append(line)
        
        return "\n".join(lines)
    
    def generate_cpp_array(self, array_name: str, data_type: str, 
                         values: List[int], shape: List[int]) -> str:
        """
        Generate C++ array declaration and initialization
        
        Args:
            array_name: Name of the array
            data_type: C++ data type
            values: List of values
            shape: Shape of the array
            
        Returns:
            C++ array declaration string
        """
        cpp_type = self.type_mapping.get(data_type, 'int8_t')
        element_count = len(values)
        
        # Generate shape comment
        shape_str = "x".join([str(d) for d in shape if d > 0])
        
        # Generate array declaration
        declaration = f"/* Shape: [{', '.join(map(str, shape))}] = {shape_str} = {element_count} elements */\n"
        declaration += f"const {cpp_type} {array_name}[{element_count}] = {{\n"
        declaration += self.format_array_values(values)
        declaration += "\n};"
        
        return declaration
    
    def generate_cpp_file(self, hex_files_dir: str = ".") -> str:
        """
        Generate complete C++ file with all arrays
        
        Args:
            hex_files_dir: Directory containing hex files
            
        Returns:
            Complete C++ file content
        """
        cpp_content = []
        
        # Add header
        cpp_content.append("/*")
        cpp_content.append(f" * Auto-generated C++ arrays from TOML configuration and hex files")
        cpp_content.append(f" * Model: {self.name}")
        cpp_content.append(f" * Type: {self.type}")
        cpp_content.append(f" * Scale: {self.scale}")
        cpp_content.append(f" * Memory Endianness: {self.memory_endianness}")
        cpp_content.append(f" * Storage Format: {self.storage_format}")
        cpp_content.append(" */")
        cpp_content.append("")
        cpp_content.append("#include <cstdint>")
        cpp_content.append("")
        
        # Process each file in the file list
        file_mapping = {
            'input': (self.input_shape, self.activation_width),
            'weight': (self.weight_shape, self.weight_width),
            'bias': (self.bias_shape, self.bias_width),
            'output': (self.output_shape, self.activation_width)
        }
        
        for file_name in self.file_list:
            # Determine file type from name
            file_type = None
            for key in file_mapping.keys():
                if key in file_name.lower():
                    file_type = key
                    break
            
            if not file_type:
                # Special handling for output files that might have been incorrectly classified
                if 'output' in file_name.lower():
                    file_type = 'output'
                else:
                    print(f"Warning: Could not determine type for file {file_name}")
                    continue
            
            shape, data_type = file_mapping[file_type]
            element_count = self.calculate_element_count(shape)
            
            # Try to find and parse hex file
            hex_file_path = os.path.join(hex_files_dir, f"{file_name}.hex")
            bytes_list = self.parse_hex_file(hex_file_path)
            
            if bytes_list:
                values = self.convert_bytes_to_values(bytes_list, data_type, element_count)
                cpp_content.append(f"// {file_type.capitalize()} array from {file_name}.hex")
            else:
                # Create placeholder array with zeros
                values = [0] * element_count
                cpp_content.append(f"// {file_type.capitalize()} array - placeholder (file not found: {file_name}.hex)")
            
            array_declaration = self.generate_cpp_array(file_name, data_type, values, shape)
            cpp_content.append(array_declaration)
            cpp_content.append("")
        
        # Add namespace wrapper if needed
        namespace_content = []
        namespace_content.append(f"namespace {self.type.lower()}_arrays {{")
        namespace_content.append("")
        
        # Add convenience structure
        namespace_content.append("    // Convenience structure to hold all arrays")
        namespace_content.append(f"    struct {self.type}Arrays {{")
        
        for file_name in self.file_list:
            file_type = None
            for key in file_mapping.keys():
                if key in file_name.lower():
                    file_type = key
                    break
            if file_type:
                _, data_type = file_mapping[file_type]
                cpp_type = self.type_mapping.get(data_type, 'int8_t')
                # Use proper variable name from file_name, not generic type
                var_name = file_name.split('_')[-1]  # Get last part (input, output, weight, bias)
                namespace_content.append(f"        const {cpp_type}* {var_name};")
        
        namespace_content.append("    };")
        namespace_content.append("")
        namespace_content.append(f"}} // namespace {self.type.lower()}_arrays")
        
        # Combine all content
        full_content = "\n".join(cpp_content) + "\n" + "\n".join(namespace_content)
        
        return full_content


def main():
    """Main function to run the converter"""
    parser = argparse.ArgumentParser(description='Convert hex files to C++ arrays based on TOML configuration')
    parser.add_argument('toml_file', help='Path to TOML configuration file')
    parser.add_argument('--hex-dir', default='.', help='Directory containing hex files (default: current directory)')
    parser.add_argument('--output', default='generated_arrays.cpp', help='Output C++ file name')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose output')
    
    args = parser.parse_args()
    
    # Load TOML configuration
    try:
        with open(args.toml_file, 'r') as f:
            toml_config = toml.load(f)
    except FileNotFoundError:
        print(f"Error: TOML file '{args.toml_file}' not found")
        sys.exit(1)
    except toml.TomlDecodeError as e:
        print(f"Error parsing TOML file: {e}")
        sys.exit(1)
    
    # Create converter
    converter = HexToCppConverter(toml_config)
    
    if args.verbose:
        print(f"Processing model: {converter.name}")
        print(f"Type: {converter.type}")
        print(f"Files to process: {converter.file_list}")
    
    # Generate C++ file
    cpp_content = converter.generate_cpp_file(args.hex_dir)
    
    # Write output file
    with open(args.output, 'w') as f:
        f.write(cpp_content)
    
    print(f"Successfully generated C++ file: {args.output}")
    
    if args.verbose:
        print(f"Total lines written: {len(cpp_content.splitlines())}")


if __name__ == "__main__":
    main()