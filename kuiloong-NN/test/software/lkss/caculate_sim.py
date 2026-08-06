#!/usr/bin/env python3
"""
Neural Network Model Data Processor
Reads TOML configuration, loads hex files into numpy arrays, and provides data processing capabilities
"""

import os
import sys
import argparse
import struct
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import json

# Import required libraries
try:
	import numpy as np
except ImportError:
	print("Error: numpy not installed. Please run: pip install numpy")
	sys.exit(1)

try:
	import toml
except ImportError:
	print("Error: toml not installed. Please run: pip install toml")
	sys.exit(1)


class ModelDataProcessor:
	"""Process model data from hex files based on TOML configuration"""
	
	def __init__(self, toml_path: str, hex_dir: str = "."):
		"""
		Initialize the processor with TOML configuration
		
		Args:
			toml_path: Path to TOML configuration file
			hex_dir: Directory containing hex files
		"""
		self.hex_dir = Path(hex_dir)
		self.config = self._load_toml(toml_path)
		self.profile = self.config.get('quant_node_profile', {})
		
		# Extract configuration
		self.name = self.profile.get('name', 'unknown_model')
		self.model_type = self.profile.get('type', 'Unknown')
		self.scale = self.profile.get('scale', 1)
		
		# Extract shapes
		self.input_shape = self.profile.get('input_shape', [])
		self.weight_shape = self.profile.get('weight_shape', [])
		self.bias_shape = self.profile.get('bias_shape', [])
		self.output_shape = self.profile.get('output_shape', [])
		
		# Extract data types
		self.activation_width = self.profile.get('activation_width', 'int8')
		self.weight_width = self.profile.get('weight_width', 'int8')
		self.bias_width = self.profile.get('bias_width', 'int16')
		
		# Extract additional properties
		self.memory_endianness = self.profile.get('memory_endianness', 'Little Endian')
		self.storage_format = self.profile.get('storage_format', 'NCHW')
		
		# Initialize numpy arrays (will be populated by load_data)
		self.input_array = None
		self.weight_array = None
		self.bias_array = None
		self.output_array = None
		
		# Data type mapping for numpy
		self.numpy_dtype_map = {
			'int8': np.int8,
			'uint8': np.uint8,
			'int16': np.int16,
			'uint16': np.uint16,
			'int32': np.int32,
			'uint32': np.uint32,
			'float32': np.float32,
			'float64': np.float64
		}
		
	def _load_toml(self, toml_path: str) -> Dict:
		"""Load and parse TOML configuration file"""
		try:
			with open(toml_path, 'r') as f:
				return toml.load(f)
		except FileNotFoundError:
			print(f"Error: TOML file '{toml_path}' not found")
			sys.exit(1)
		except toml.TomlDecodeError as e:
			print(f"Error parsing TOML file: {e}")
			sys.exit(1)
	
	def _get_hex_filename(self, suffix: str) -> str:
		"""Generate hex filename from model name and suffix"""
		return f"input_hex/{self.name}_{suffix}.hex"
	
	def _parse_hex_file(self, filepath: Path) -> List[int]:
		"""Parse hex file and return list of bytes"""
		bytes_list = []
		
		if not filepath.exists():
			print(f"Warning: File {filepath} not found")
			return bytes_list
		
		try:
			with open(filepath, 'r') as f:
				for line in f:
					line = line.strip()
					if not line or line.startswith('#'):
						continue
					
					# Remove spaces and parse hex
					line = line.replace(' ', '')
					for i in range(0, len(line), 2):
						if i + 1 < len(line):
							hex_byte = line[i:i+2]
							try:
								bytes_list.append(int(hex_byte, 16))
							except ValueError:
								print(f"Warning: Invalid hex value '{hex_byte}' in {filepath}")
		except Exception as e:
			print(f"Error reading {filepath}: {e}")
		
		return bytes_list
	
	def _bytes_to_numpy(self, bytes_list: List[int], shape: List[int], 
					   dtype_str: str) -> np.ndarray:
		"""
		Convert bytes to numpy array with specified shape and dtype
		
		Args:
			bytes_list: List of bytes
			shape: Target shape for the array
			dtype_str: Data type string (e.g., 'int8', 'int16')
			
		Returns:
			Numpy array with specified shape and dtype
		"""
		# Get numpy dtype
		np_dtype = self.numpy_dtype_map.get(dtype_str, np.int8)
		
		# Determine if little endian
		is_little_endian = 'Little' in self.memory_endianness or 'Small' in self.memory_endianness
		
		# Convert bytes based on data type
		if dtype_str in ['int8', 'uint8']:
			# For signed int8, need to handle values > 127
			if dtype_str == 'int8':
				# Convert unsigned bytes to signed int8
				converted = []
				for b in bytes_list:
					if b > 127:
						converted.append(b - 256)  # Convert to signed
					else:
						converted.append(b)
				array = np.array(converted, dtype=np_dtype)
			else:
				# Direct conversion for uint8
				array = np.array(bytes_list, dtype=np_dtype)
		else:
			# Multi-byte types need proper byte order handling
			byte_size = np_dtype().itemsize
			values = []
			
			for i in range(0, len(bytes_list), byte_size):
				if i + byte_size <= len(bytes_list):
					byte_chunk = bytes(bytes_list[i:i+byte_size])
					
					# Determine format string for struct.unpack
					endian_prefix = '<' if is_little_endian else '>'
					format_map = {
						'int16': 'h', 'uint16': 'H',
						'int32': 'i', 'uint32': 'I',
						'float32': 'f', 'float64': 'd'
					}
					format_char = format_map.get(dtype_str, 'b')
					
					if len(byte_chunk) == byte_size:
						value = struct.unpack(endian_prefix + format_char, byte_chunk)[0]
						values.append(value)
			
			array = np.array(values, dtype=np_dtype)
		
		# Calculate expected size
		expected_size = np.prod([s for s in shape if s > 0])
		
		# Pad or truncate if necessary
		if len(array) < expected_size:
			array = np.pad(array, (0, expected_size - len(array)), constant_values=0)
		elif len(array) > expected_size:
			array = array[:expected_size]
		
		# Reshape to target shape (filter out zero dimensions)
		target_shape = [s for s in shape if s > 0]
		if target_shape:
			array = array.reshape(target_shape)
		
		return array
	
	def load_data(self, verbose: bool = False) -> Dict[str, np.ndarray]:
		"""
		Load all hex files into numpy arrays
		
		Args:
			verbose: Print loading information
			
		Returns:
			Dictionary containing all loaded arrays
		"""
		arrays = {}
		
		# Define what to load
		components = [
			('input', self.input_shape, self.activation_width),
			('weight', self.weight_shape, self.weight_width),
			('bias', self.bias_shape, self.bias_width),
			('output', self.output_shape, self.activation_width)
		]
		
		for component, shape, dtype in components:
			# Generate filename
			hex_filename = self._get_hex_filename(component)
			hex_filepath = self.hex_dir / hex_filename
			
			if verbose:
				print(f"Loading {component}:")
				print(f"  File: {hex_filename}")
				print(f"  Shape: {shape}")
				print(f"  Dtype: {dtype}")
			
			# Parse hex file
			bytes_list = self._parse_hex_file(hex_filepath)
			
			if bytes_list:
				# Convert to numpy array
				array = self._bytes_to_numpy(bytes_list, shape, dtype)
				arrays[component] = array
				
				# Store in instance variables
				setattr(self, f"{component}_array", array)
				
				if verbose:
					print(f"  Loaded: {array.shape} ({array.dtype})")
					print(f"  Min: {array.min()}, Max: {array.max()}, Mean: {array.mean():.2f}")
			else:
				# Create zero array if file not found
				np_dtype = self.numpy_dtype_map.get(dtype, np.int8)
				target_shape = [s for s in shape if s > 0]
				if target_shape:
					array = np.zeros(target_shape, dtype=np_dtype)
				else:
					array = np.array([], dtype=np_dtype)
				
				arrays[component] = array
				setattr(self, f"{component}_array", array)
				
				if verbose:
					print(f"  Created zero array: {array.shape}")
			
			if verbose:
				print()
		
		return arrays
	
	def print_summary(self):
		"""Print summary of loaded model data"""
		print("=" * 70)
		print(f"MODEL DATA SUMMARY")
		print("=" * 70)
		print(f"Model Name: {self.name}")
		print(f"Model Type: {self.model_type}")
		print(f"Scale: {self.scale}")
		print(f"Storage Format: {self.storage_format}")
		print(f"Endianness: {self.memory_endianness}")
		print()
		
		print("ARRAY INFORMATION:")
		print("-" * 40)
		
		components = [
			('Input', self.input_array, self.input_shape),
			('Weight', self.weight_array, self.weight_shape),
			('Bias', self.bias_array, self.bias_shape),
			('Output', self.output_array, self.output_shape)
		]
		
		for name, array, shape in components:
			if array is not None:
				print(f"\n{name}:")
				print(f"  Original Shape: {shape}")
				print(f"  Numpy Shape: {array.shape}")
				print(f"  Dtype: {array.dtype}")
				print(f"  Size: {array.size} elements ({array.nbytes} bytes)")
				
				if array.size > 0:
					print(f"  Statistics:")
					print(f"    Min: {array.min()}")
					print(f"    Max: {array.max()}")
					print(f"    Mean: {array.mean():.4f}")
					print(f"    Std: {array.std():.4f}")
					
					# Show histogram for non-zero values
					non_zero = array[array != 0]
					if len(non_zero) > 0:
						print(f"    Non-zero elements: {len(non_zero)} ({100*len(non_zero)/array.size:.1f}%)")
			else:
				print(f"\n{name}: Not loaded")
	
	def visualize_distribution(self, component: str = 'all'):
		"""
		Visualize data distribution using text-based histogram
		
		Args:
			component: Which component to visualize ('input', 'weight', 'bias', 'output', or 'all')
		"""
		try:
			import matplotlib.pyplot as plt
			has_matplotlib = True
		except ImportError:
			has_matplotlib = False
			print("Note: Install matplotlib for better visualizations (pip install matplotlib)")
		
		components = []
		if component == 'all':
			components = [
				('Input', self.input_array),
				('Weight', self.weight_array),
				('Bias', self.bias_array),
				('Output', self.output_array)
			]
		else:
			array = getattr(self, f"{component}_array", None)
			if array is not None:
				components = [(component.capitalize(), array)]
		
		for name, array in components:
			if array is not None and array.size > 0:
				print(f"\n{name} Distribution:")
				print("-" * 40)
				
				# Text-based histogram
				hist, bins = np.histogram(array.flatten(), bins=20)
				max_count = max(hist)
				
				for i, count in enumerate(hist):
					bar_length = int(40 * count / max_count) if max_count > 0 else 0
					bar = '#' * bar_length
					print(f"[{bins[i]:6.1f} to {bins[i+1]:6.1f}]: {bar} ({count})")
	
	def process_gemm(self):
		a = self.input_array.astype(np.int32)
		b = self.weight_array.astype(np.int32)
		c = self.bias_array.astype(np.int32)
		dot_product = np.dot(a, b)
		result_array = dot_product + c
		result_cut = result_array // 64
		
		print("gemm proc")
		print("")


	def process_example(self):
		"""
		Example processing function using numpy operations
		This is where you can add your custom processing logic
		"""
		print("\n" + "=" * 70)
		print("EXAMPLE PROCESSING")
		print("=" * 70)
		
		if self.input_array is not None and self.weight_array is not None:
			print("\n1. Simple Matrix Multiplication Example:")
			print("-" * 40)
			
			# Example: Flatten and do simple dot product
			if self.input_array.size > 0 and self.weight_array.size > 0:
				# Take first few elements for demo
				input_sample = self.input_array.flatten()[:10]
				weight_sample = self.weight_array.flatten()[:10]
				
				if len(input_sample) == len(weight_sample):
					dot_product = np.dot(input_sample, weight_sample)
					print(f"Dot product of first 10 elements: {dot_product}")
					print(f"Input sample: {input_sample}")
					print(f"Weight sample: {weight_sample}")
		
		if self.bias_array is not None and self.bias_array.size > 0:
			print("\n2. Bias Analysis:")
			print("-" * 40)
			print(f"Bias range: [{self.bias_array.min()}, {self.bias_array.max()}]")
			print(f"Bias values: {self.bias_array.flatten()[:10]}...")  # Show first 10
		
		# Example: Quantization analysis
		print("\n3. Quantization Analysis:")
		print("-" * 40)
		print(f"Model scale factor: {self.scale}")
		
		if self.weight_array is not None and self.weight_array.size > 0:
			# Simulate dequantization
			dequantized = self.weight_array.astype(np.float32) / self.scale
			print(f"Dequantized weight range: [{dequantized.min():.4f}, {dequantized.max():.4f}]")
			print(f"Dequantized weight mean: {dequantized.mean():.4f}")
	
	def perform_custom_processing(self):
		"""
		Custom processing function - extend this for your specific needs
		"""
		print("\n" + "=" * 70)
		print("CUSTOM PROCESSING SPACE")
		print("=" * 70)
		print("Add your custom numpy processing here...")
		
		# Example custom operations:
		
		# 1. Compute correlation between input and weight
		if self.input_array is not None and self.weight_array is not None:
			if self.input_array.size == self.weight_array.size:
				correlation = np.corrcoef(
					self.input_array.flatten(), 
					self.weight_array.flatten()
				)[0, 1]
				print(f"\nCorrelation between input and weight: {correlation:.4f}")
		
		# 2. Compute sparsity
		for name, array in [('Input', self.input_array), 
						   ('Weight', self.weight_array),
						   ('Bias', self.bias_array)]:
			if array is not None and array.size > 0:
				sparsity = np.sum(array == 0) / array.size
				print(f"{name} sparsity: {sparsity:.2%}")
		
		# 3. Find outliers (values beyond 3 standard deviations)
		if self.weight_array is not None and self.weight_array.size > 0:
			mean = self.weight_array.mean()
			std = self.weight_array.std()
			outliers = np.abs(self.weight_array - mean) > 3 * std
			outlier_count = np.sum(outliers)
			print(f"\nWeight outliers (>3σ): {outlier_count} ({100*outlier_count/self.weight_array.size:.2f}%)")
		
		# Add your custom processing here:
		# - Neural network inference simulation
		# - Quantization error analysis
		# - Compression ratio calculation
		# - Pattern recognition
		# - Statistical analysis
		# etc.
	
	def save_as_npy(self, output_dir: str = "."):
		"""Save arrays as numpy .npy files for later use"""
		output_path = Path(output_dir)
		output_path.mkdir(exist_ok=True)
		
		saved_files = []
		for name in ['input', 'weight', 'bias', 'output']:
			array = getattr(self, f"{name}_array", None)
			if array is not None:
				filename = output_path / f"{self.name}_{name}.npy"
				np.save(filename, array)
				saved_files.append(filename)
				print(f"Saved {name} to {filename}")
		
		return saved_files
	
	def export_statistics(self, output_file: str = None):
		"""Export statistical analysis to JSON file"""
		if output_file is None:
			output_file = f"{self.name}_statistics.json"
		
		stats = {
			'model_info': {
				'name': self.name,
				'type': self.model_type,
				'scale': self.scale,
				'storage_format': self.storage_format,
				'endianness': self.memory_endianness
			},
			'arrays': {}
		}
		
		for name in ['input', 'weight', 'bias', 'output']:
			array = getattr(self, f"{name}_array", None)
			if array is not None and array.size > 0:
				stats['arrays'][name] = {
					'shape': list(array.shape),
					'dtype': str(array.dtype),
					'size': int(array.size),
					'bytes': int(array.nbytes),
					'min': float(array.min()),
					'max': float(array.max()),
					'mean': float(array.mean()),
					'std': float(array.std()),
					'sparsity': float(np.sum(array == 0) / array.size),
					'unique_values': int(len(np.unique(array)))
				}
		
		with open(output_file, 'w') as f:
			json.dump(stats, f, indent=2)
		
		print(f"Statistics exported to {output_file}")
		return stats


def main():
	"""Main function"""
	parser = argparse.ArgumentParser(
		description='Process neural network model data from hex files',
		formatter_class=argparse.RawDescriptionHelpFormatter,
		epilog="""
Examples:
  %(prog)s config.toml
  %(prog)s config.toml --hex-dir ./model_data
  %(prog)s config.toml --visualize --save-npy
  %(prog)s config.toml --export-stats model_stats.json
		"""
	)
	
	parser.add_argument('toml_file', help='Path to TOML configuration file')
	parser.add_argument('--hex-dir', default='.', help='Directory containing hex files (default: current directory)')
	parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
	parser.add_argument('--visualize', action='store_true', help='Show data distribution')
	parser.add_argument('--save-npy', action='store_true', help='Save arrays as .npy files')
	parser.add_argument('--export-stats', metavar='FILE', help='Export statistics to JSON file')
	parser.add_argument('--no-processing', action='store_true', help='Skip example processing')
	
	args = parser.parse_args()
	
	# Create processor
	processor = ModelDataProcessor(args.toml_file, args.hex_dir)
	
	print(f"Loading model: {processor.name}")
	print(f"Type: {processor.model_type}")
	print()
	
	# Load data
	arrays = processor.load_data(verbose=args.verbose)
	
	# Print summary
	processor.print_summary()
	
	# Visualize if requested
	if args.visualize:
		processor.visualize_distribution('all')
	
	# Run example processing
	if not args.no_processing:
		processor.process_gemm()
		processor.process_example()
		processor.perform_custom_processing()
	
	# Save as numpy files if requested
	if args.save_npy:
		print("\nSaving arrays as .npy files...")
		processor.save_as_npy()
	
	# Export statistics if requested
	if args.export_stats:
		print(f"\nExporting statistics to {args.export_stats}...")
		processor.export_statistics(args.export_stats)
	
	print("\n" + "=" * 70)
	print("Processing complete!")
	print("=" * 70)


if __name__ == "__main__":
	main()