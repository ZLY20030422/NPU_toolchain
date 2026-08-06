
# 仿真器编译使用，不要随便执行
#  
import os
import shutil
from setuptools import setup
from Cython.Build import cythonize


python_file_list = [
	'src/SAU/SAU.py',
	'src/VEU/VEU.py',
	'src/SRAM/SRAM.py'
]


def rename_py_to_pyx(file_list):
	"""将文件列表中的.py文件重命名为.pyx"""
	pyx_file_list = []
	
	for py_file in file_list:
		if py_file.endswith('.py'):
			pyx_file = py_file[:-3] + '.pyx'  # 将.py替换为.pyx
			
			# 检查原文件是否存在
			if os.path.exists(py_file):
				# 如果目标.pyx文件已存在，先删除
				if os.path.exists(pyx_file):
					os.remove(pyx_file)
				
				# 重命名文件
				shutil.move(py_file, pyx_file)
				print(f"重命名: {py_file} -> {pyx_file}")
				pyx_file_list.append(pyx_file)
			else:
				print(f"警告: 文件 {py_file} 不存在")
		else:
			# 非.py文件直接添加到列表
			pyx_file_list.append(py_file)
	
	return pyx_file_list

# 清理.pyx文件
def cleanup_pyx_files(pyx_file_list):
	"""清理.pyx文件，直接删除"""
	for pyx_file in pyx_file_list:
		if pyx_file.endswith('.pyx'):
			# 检查.pyx文件是否存在
			if os.path.exists(pyx_file):
				# 删除.pyx文件
				os.remove(pyx_file)
				print(f"删除: {pyx_file}")
			else:
				print(f"警告: 文件 {pyx_file} 不存在")


if __name__ == "__main__":
	# 重命名.py文件为.pyx
	pyx_file_list = rename_py_to_pyx(python_file_list)
	setup(
		name='lpnpu_sim',
		package_dir={'': 'src'},
		ext_modules=cythonize(pyx_file_list),
		include_package_data=True,
	)
	# 执行清理
	cleanup_pyx_files(pyx_file_list)