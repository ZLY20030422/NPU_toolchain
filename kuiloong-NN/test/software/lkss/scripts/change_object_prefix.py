#!/usr/bin/env python3
import os
import sys
import subprocess
import re
from pathlib import Path

def rename_rodata_sections(work_dir: str):
    """
    遍历 work_dir 下所有 slice*.o 文件，
    将 .rodata 重命名为 .<basename>.rodata
    例如: slice1.o -> .slice1.rodata
    """
    work_path = Path(work_dir)
    if not work_path.exists():
        print(f"错误: 工作目录不存在: {work_dir}", file=sys.stderr)
        sys.exit(1)

    # 查找所有 slice*.o 文件
    slice_files = list(work_path.glob("slice*.o"))
    if not slice_files:
        print(f"警告: 在 {work_dir} 中未找到 slice*.o 文件", file=sys.stderr)
        return

    objcopy = "riscv32-unknown-linux-gnu-objcopy"

    for o_file in sorted(slice_files):
        basename = o_file.stem  # e.g., "slice1"
        new_section_name = f".{basename}.rodata"

        print(f"处理: {o_file.name} -> 重命名 .rodata 为 {new_section_name}")

        # 构建 objcopy 命令
        cmd = [
            objcopy,
            "--rename-section", f".rodata={new_section_name}",
            # 可选：丢弃调试信息（减小体积，加快链接）
            "--remove-section", ".debug*",
            "--remove-section", ".note.GNU-stack",
            "--remove-section", ".riscv.attributes",
            str(o_file),
            str(o_file)  # in-place
        ]

        try:
            result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as e:
            print(f"错误: 处理 {o_file} 失败", file=sys.stderr)
            print(e.stderr, file=sys.stderr)
            sys.exit(1)
        except FileNotFoundError:
            print(f"错误: 未找到 objcopy 工具 '{objcopy}'，请确保它在 PATH 中", file=sys.stderr)
            sys.exit(1)

    print(f"✅ 成功处理 {len(slice_files)} 个 .o 文件")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("用法: python rename_slice_sections.py <工作目录>")
        print("示例: python rename_slice_sections.py ./nn/")
        sys.exit(1)

    work_dir = sys.argv[1]
    rename_rodata_sections(work_dir)