#!/usr/bin/env python3

import argparse
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


DEFAULT_LAYOUTS: Sequence[Tuple[str, int, int]] = (
    ("instruction.hex", 6144, 0x00000000),
    ("globala.hex", 14336, 0x00006000),
    ("globalb.hex", 6144, 0x00022000),
    ("flash.hex", (232 * 1024) // 4, 0x00000000),
)


def read_bin(binfile: str) -> bytes:
    with open(binfile, "rb") as f:
        return f.read()


def make_hex_lines(bindata: bytes, nwords: int, base: int) -> List[str]:
    if base < 0:
        raise ValueError("base must be >= 0")
    if nwords < 0:
        raise ValueError("nwords must be >= 0")

    lines: List[str] = []
    for i in range(nwords):
        offset = base + 4 * i
        if offset < len(bindata):
            w = bindata[offset : offset + 4].ljust(4, b"\0")
            lines.append(f"{w[3]:02x}{w[2]:02x}{w[1]:02x}{w[0]:02x}")
        else:
            lines.append("00000000")
    return lines


def write_hex_file(path: Path, lines: Iterable[str]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(f"{line}\n")


def split_mod4(input_file: Path) -> None:
    stem = str(input_file).rsplit(".", 1)[0]
    output_files = [open(f"{stem}_mod4_{i}.hex", "w", encoding="utf-8") for i in range(4)]
    try:
        with input_file.open("r", encoding="utf-8") as infile:
            for line_number, line in enumerate(infile):
                output_files[line_number % 4].write(line)
    finally:
        for out in output_files:
            out.close()


def build_all(binfile: str, out_dir: str, with_mod4: bool = False) -> None:
    bindata = read_bin(binfile)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    generated_files = []
    for filename, nwords, base in DEFAULT_LAYOUTS:
        if filename == "flash.hex":
            required_bytes = max(len(bindata) - base, 0)
            capacity_bytes = nwords * 4
            if required_bytes > capacity_bytes:
                raise ValueError(
                    f"{filename} capacity is {capacity_bytes} bytes "
                    f"but {binfile} needs {required_bytes} bytes from base 0x{base:x}"
                )

        file_path = out_path / filename
        lines = make_hex_lines(bindata, nwords, base)
        write_hex_file(file_path, lines)
        generated_files.append(file_path)

    if with_mod4:
        for file_path in generated_files:
            split_mod4(file_path)


def mod4_all(out_dir: str, inputs: Sequence[str]) -> None:
    out_path = Path(out_dir)
    for filename in inputs:
        split_mod4(out_path / filename)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate hex files and mod4 splits.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_all_parser = subparsers.add_parser("build-all", help="Generate standard hex files from a binary.")
    build_all_parser.add_argument("--bin", required=True, dest="binfile")
    build_all_parser.add_argument("--out-dir", default=".")
    build_all_parser.add_argument("--with-mod4", action="store_true")

    mod4_all_parser = subparsers.add_parser("mod4-all", help="Split standard hex files into mod4 files.")
    mod4_all_parser.add_argument("--out-dir", default=".")
    mod4_all_parser.add_argument(
        "--inputs",
        nargs="+",
        default=["instruction.hex", "globala.hex", "globalb.hex", "flash.hex"],
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.command == "build-all":
        build_all(args.binfile, args.out_dir, args.with_mod4)
    elif args.command == "mod4-all":
        mod4_all(args.out_dir, args.inputs)
    else:
        raise ValueError(f"Unsupported command: {args.command}")


if __name__ == "__main__":
    main()
