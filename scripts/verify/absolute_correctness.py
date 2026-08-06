#!/usr/bin/env python3
"""Validate current firmware output against generated-code integer golden.

Golden scope:
  simulator output produced by the generated firmware
  ==
  the quantized integer computation expressed by the current generated nn2/slice*.py

This deliberately does not run the original ONNX model. It executes the same
slice constants and slice DAG that the firmware was generated from, with Python
stubs for the current Kui_* integer ABIs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MLIR_DIR = ROOT / "kuiloong-mlir"
NN_DIR = ROOT / "kuiloong-NN" / "test" / "software" / "lkssfull"
SIM_DIR = ROOT / "kuiloong-sim"
SIM_LOG_DIR = SIM_DIR / "log"
ELF_PATH = NN_DIR / "build" / "firmware.elf"
DUMP_SYMBOL = "kuiloong_absolute_output_dump"
DUMP_PTR_SYMBOL = "kuiloong_absolute_output_dump_addr"
DUMP_BYTES_SYMBOL = "kuiloong_absolute_output_dump_bytes"

DEFAULT_CASES = [
    "kws_0509_16k",
    "vww_32_0511_32K",
    "resnet_32K_0513_nops",
    "ad01_96_0610_24K_I2",
    "best_r2_0527_24k",
    "mnist_0519_16K",
]


@dataclass
class RunResult:
    case: str
    status: str
    values: list[int]
    note: str = ""
    total_bytes: int = 0
    returned_slice: str = ""
    nn2_dir: Path | None = None
    log_dir: Path | None = None


def run_cmd(cmd: list[str], cwd: Path, log_file: Path, env: dict[str, str] | None = None) -> int:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    with log_file.open("w", encoding="utf-8") as f:
        f.write(f"cwd: {cwd}\n")
        f.write(f"cmd: {' '.join(cmd)}\n")
        f.write(f"started_at: {time.strftime('%F %T')}\n\n")
        f.flush()
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=merged_env)
        f.write(f"\nfinished_at: {time.strftime('%F %T')}\n")
        f.write(f"exit_code: {proc.returncode}\n")
        return proc.returncode


def tail_note(path: Path, lines: int = 10) -> str:
    if not path.exists():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return " | ".join(data[-lines:])


def prod(nums: Iterable[int]) -> int:
    out = 1
    for n in nums:
        out *= int(n)
    return out


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def exit_slices_from_main_graph(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    exits = re.findall(r"// ----- (slice\d+) -----[^\n]*\[EXIT\]", text)
    if exits:
        return exits
    matches = re.findall(r"return\s+(slice\d+)_output\s*;", text)
    if not matches:
        raise RuntimeError(f"could not find returned slice in {path}")
    return [matches[-1]]


def output_lengths_from_slice_json(nn2_dir: Path, slice_name: str) -> list[int]:
    graph_io = nn2_dir / f"main_{slice_name}_graph_io.json"
    data = read_json(graph_io)
    lengths = [prod(output.get("shape", [])) for output in data.get("outputs", [])]
    if not lengths:
        raise RuntimeError(f"no outputs found in {graph_io}")
    return lengths


def output_lengths(nn2_dir: Path) -> tuple[list[str], list[int]]:
    exits = exit_slices_from_main_graph(nn2_dir.parent / "main_graph.cpp")
    lengths: list[int] = []
    for slice_name in exits:
        lengths.extend(output_lengths_from_slice_json(nn2_dir, slice_name))
    return exits, lengths


def instrument_main_graph_cpp(
    path: Path,
    exit_slices: list[str],
    lengths: list[int],
    early_return: bool = False,
    pointer_dump: bool = False,
    placement_slices: list[str] | None = None,
    placement_at_section_end: bool = False,
) -> int:
    text = path.read_text(encoding="utf-8")
    total = sum(lengths)
    if total <= 0:
        raise RuntimeError("final output length is zero")
    if "kuiloong_copy_abs_mid_debug" in text:
        raise RuntimeError(f"stale mid-debug dump instrumentation found in {path}")
    if pointer_dump and len(lengths) != 1:
        raise RuntimeError("pointer dump supports exactly one output")

    instrumentation_symbol = DUMP_PTR_SYMBOL if pointer_dump else DUMP_SYMBOL
    if instrumentation_symbol not in text:
        insert_after = '#include "dma/memcpy.hpp"\n'
        if pointer_dump:
            helper = (
                f'\n\nextern "C" volatile uint32_t {DUMP_PTR_SYMBOL};\n'
                f'extern "C" volatile uint32_t {DUMP_BYTES_SYMBOL};\n'
                f'volatile uint32_t {DUMP_PTR_SYMBOL} = 0U;\n'
                f'volatile uint32_t {DUMP_BYTES_SYMBOL} = {total}U;\n\n'
                'static void kuiloong_mark_output_for_absolute_golden(const int8_t* src, uint32_t count)\n'
                '{\n'
                f'    {DUMP_PTR_SYMBOL} = (src == nullptr) ? 0U : (uint32_t)(uintptr_t)src;\n'
                f'    {DUMP_BYTES_SYMBOL} = count;\n'
                '}\n'
            )
        else:
            helper = (
                f'\n\nextern "C" volatile int8_t {DUMP_SYMBOL}[{total}];\n'
                f'extern "C" volatile uint32_t {DUMP_BYTES_SYMBOL};\n'
                f'volatile int8_t {DUMP_SYMBOL}[{total}];\n'
                f'volatile uint32_t {DUMP_BYTES_SYMBOL} = {total}U;\n\n'
                'static void kuiloong_copy_output_for_absolute_golden(uint32_t offset, const int8_t* src, uint32_t count)\n'
                '{\n'
                '    if (src == nullptr) {\n'
                '        return;\n'
                '    }\n'
                '    for (uint32_t i = 0; i < count; ++i) {\n'
                f'        {DUMP_SYMBOL}[offset + i] = src[i];\n'
                '    }\n'
                '}\n'
            )
        if insert_after not in text:
            raise RuntimeError(f"include anchor not found in {path}")
        text = text.replace(insert_after, insert_after + helper, 1)

    offset = 0
    length_index = 0
    nn2_dir = path.parent / "nn2"
    for slice_name in exit_slices:
        for count in output_lengths_from_slice_json(nn2_dir, slice_name):
            if pointer_dump:
                copy_line = f"\tkuiloong_mark_output_for_absolute_golden({slice_name}_output, {count}U);\n"
            else:
                copy_line = f"\tkuiloong_copy_output_for_absolute_golden({offset}U, {slice_name}_output, {count}U);\n"
            copy_block = copy_line
            if early_return:
                if placement_slices is not None:
                    copy_block += "\treturn nullptr;\n"
                else:
                    copy_block += f"\treturn {slice_name}_output;\n"
            if copy_line in text:
                offset += count
                length_index += 1
                continue
            placement_slice = (
                placement_slices[length_index]
                if placement_slices is not None
                else slice_name
            )
            inserted = False
            if not placement_at_section_end:
                check_re = re.compile(
                    rf"(\tif \(!KUILOONG_CHECK_I8_OUTPUT\({re.escape(placement_slice)}_output,\s*(?:\"slice\d+\"|\d+)\)\) \{{\n\t\treturn nullptr;\n\t\}}\n)"
                )
                match = check_re.search(text)
                if match is not None:
                    text = text[:match.end(1)] + copy_block + text[match.end(1):]
                    inserted = True
                else:
                    return_line = f"\treturn {placement_slice}_output;\n"
                    if placement_slice == slice_name and return_line in text:
                        text = text.replace(return_line, copy_line + return_line, 1)
                        inserted = True
            if not inserted:
                exit_re = re.compile(
                    rf"(\n\t// ----- {re.escape(placement_slice)} -----[^\n]*[\s\S]*?)(?=\n\t// ----- slice\d+ -----|\n\t// ===== 返回最终结果 =====|\n\}})",
                    re.MULTILINE,
                )
                match = exit_re.search(text)
                if match is None:
                    raise RuntimeError(f"output check block not found for {placement_slice} in {path}")
                insert_at = match.end(1)
                text = text[:insert_at] + copy_block + text[insert_at:]
            offset += count
            length_index += 1
    if length_index != len(lengths):
        raise RuntimeError("exit slice / output length mismatch")
    path.write_text(text, encoding="utf-8")
    return total

def remove_probe_slice_input_clones(path: Path, slice_name: str) -> None:
    text = path.read_text(encoding="utf-8")
    assign_re = re.compile(rf"(^\t{re.escape(slice_name)}_output\s*=\s*.*?;\n)", re.MULTILINE)
    match = assign_re.search(text)
    if match is None:
        return
    clone_re = re.compile(r"clone_i8_buffer\(([^(),]+),\s*[0-9]+U?\)")
    prefix, replacements = clone_re.subn(r"\1", text[:match.end(1)])
    if replacements == 0:
        return
    text = prefix + text[match.end(1):]
    path.write_text(text, encoding="utf-8")

def keep_main_output_alive_for_pointer_dump(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    marker = "absolute correctness pointer dump keeps final_output alive"
    if marker in text:
        return
    free_line = "\tfree(final_output);\n"
    replacement = (
        f"\t// {marker} until finish_npu triggers the SRAM dump.\n"
        "\tif (0) { free(final_output); }\n"
    )
    if free_line in text:
        text = text.replace(free_line, replacement, 1)
    else:
        free_re = re.compile(r"(^[ \t]*)free\(final_output\);\n", re.MULTILINE)
        text, replacements = free_re.subn(lambda m: m.group(1) + replacement.lstrip("\t"), text, count=1)
        if replacements != 1:
            raise RuntimeError(f"free(final_output) not found in {path}")
    path.write_text(text, encoding="utf-8")

def symbol_address(elf: Path, symbol: str) -> int:
    proc = subprocess.run(
        ["riscv32-unknown-linux-gnu-nm", "-S", str(elf)],
        cwd=str(ROOT),
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    for line in proc.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[3] == symbol:
            return int(parts[0], 16)
        if len(parts) >= 3 and parts[-1] == symbol:
            return int(parts[0], 16)
    raise RuntimeError(f"symbol {symbol} not found in {elf}")


def parse_sram_dump(path: Path) -> list[int]:
    values: list[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith(("ptr_addr", "addr", "bytes", "index")):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                values.append(int(parts[1]))
    return values


def copy_sim_logs(case_name: str, dst: Path) -> None:
    src = SIM_LOG_DIR / case_name
    if not src.exists():
        return
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)


def model_path(case: str) -> str:
    return f"model/{case}/"


def clean_generated_case(case_name: str) -> None:
    for path in (MLIR_DIR / "test" / case_name, NN_DIR / "tests" / case_name):
        if path.exists():
            shutil.rmtree(path)


def generated_input(shape: list[int]) -> np.ndarray:
    total = prod(shape)
    return np.arange(total, dtype=np.uint8).view(np.int8).astype(np.int64)


def save_values(path: Path, values: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i, value in enumerate(values):
            f.write(f"{i}\t{value}\n")


# -----------------------------------------------------------------------------
# Generated-code integer reference runtime
# -----------------------------------------------------------------------------

def round_up(value: int, block: int = 16) -> int:
    return ((int(value) + block - 1) // block) * block


def norm_dim(value: int) -> int:
    return int(value) if int(value) > 0 else 1


def clamp_i8(value: int) -> int:
    value = int(value)
    if value > 127:
        return 127
    if value < -128:
        return -128
    return value


def floor_shift(value: int, cutbit: int) -> int:
    value = int(value)
    cutbit = int(cutbit)
    if cutbit <= 0:
        return value
    if cutbit >= 31:
        return -1 if value < 0 else 0
    return value >> cutbit


def c_div(num: int, den: int) -> int:
    den = int(den)
    if den == 0:
        den = 1
    num = int(num)
    sign = -1 if (num < 0) ^ (den < 0) else 1
    return sign * (abs(num) // abs(den))


def raw(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value.reshape(-1).astype(np.int64, copy=False)
    if isinstance(value, (list, tuple)) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], list):
        return np.asarray(value[1], dtype=np.int64).reshape(-1)
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=np.int64).reshape(-1)
    return np.asarray([value], dtype=np.int64)


def scalar(value: Any, default: int = 0) -> int:
    arr = raw(value)
    return int(arr[0]) if arr.size else default


def logical_count(*dims: int) -> int:
    return prod(norm_dim(d) for d in dims)


def output_hw(in_h: int, in_w: int, kernel_h: int, kernel_w: int, stride: int, pad_h: int, pad_w: int) -> tuple[int, int]:
    in_h, in_w = int(in_h), int(in_w)
    kernel_h, kernel_w = int(kernel_h), int(kernel_w)
    stride, pad_h, pad_w = int(stride), int(pad_h), int(pad_w)
    if kernel_h == 3 and kernel_w == 3 and stride == 2 and pad_h == 0 and pad_w == 0:
        return (in_h - 1) // stride + 1, (in_w - 1) // stride + 1
    out_h = (in_h + 2 * pad_h - kernel_h) // stride + 1
    out_w = (in_w + 2 * pad_w - kernel_w) // stride + 1
    return out_h, out_w


def op_gemm_packedB(MA, MB, MC, Div, M, K, N, clip=1):
    a = raw(MA)
    b = raw(MB)
    bias = raw(MC)
    cutbit = scalar(Div)
    M, K, N = int(M), int(K), int(N)
    Npad = round_up(N, 16)
    out = np.empty(M * N, dtype=np.int64)
    for m in range(M):
        for n in range(N):
            acc = int(bias[n]) if n < bias.size else 0
            abase = m * K
            for k in range(K):
                acc += int(a[abase + k]) * int(b[k * Npad + n])
            out[m * N + n] = clamp_i8(floor_shift(acc, cutbit))
    return out


def op_gemm(MA, MB, MC, Div, M, K, N, clip=1):
    a = raw(MA)
    b = raw(MB)
    bias = raw(MC)
    cutbit = scalar(Div)
    M, K, N = int(M), int(K), int(N)
    out = np.empty(M * N, dtype=np.int64)
    for m in range(M):
        for n in range(N):
            acc = int(bias[n]) if n < bias.size else 0
            for k in range(K):
                acc += int(a[m * K + k]) * int(b[n * K + k])
            out[m * N + n] = clamp_i8(floor_shift(acc, cutbit))
    return out


def op_fc(MA, M1, K1, MB, K2, N2, Div, DivN):
    a = raw(MA)
    b = raw(MB)
    cutbit = scalar(Div)
    M1, K1, N2 = int(M1), int(K1), int(N2)
    out = np.empty(M1 * N2, dtype=np.int64)
    for m in range(M1):
        for n in range(N2):
            acc = 0
            for k in range(K1):
                acc += int(a[m * K1 + k]) * int(b[k * N2 + n])
            out[m * N2 + n] = clamp_i8(floor_shift(acc, cutbit))
    return out


def op_fc_packedB(MA, M1, K1, MB, K2, N2, Div, DivN):
    a = raw(MA)
    b = raw(MB)
    cutbit = scalar(Div)
    M1, K1, N2 = int(M1), int(K1), int(N2)
    Npad = round_up(N2, 16) if N2 < 16 else N2
    out = np.empty(M1 * N2, dtype=np.int64)
    for m in range(M1):
        for n in range(N2):
            acc = 0
            for k in range(K1):
                acc += int(a[m * K1 + k]) * int(b[k * Npad + n])
            out[m * N2 + n] = clamp_i8(floor_shift(acc, cutbit))
    return out


def op_relu(input_arr, *dims):
    arr = raw(input_arr).copy()
    arr[arr < 0] = 0
    return arr.astype(np.int64)


def op_leaky_relu(input_arr, *dims):
    return op_relu(input_arr, *dims)


def op_concat2(a, aN, aC, aH, aW, b, bN, bC, bH, bW):
    ac = logical_count(aN, aC, aH, aW)
    bc = logical_count(bN, bC, bH, bW)
    return np.concatenate([raw(a)[:ac], raw(b)[:bc]]).astype(np.int64)


def op_flatten(input_arr, *args):
    return raw(input_arr).copy()


def op_reshape(input_arr, *args):
    return raw(input_arr).copy()


def op_expand(input_arr, *args):
    arr = raw(input_arr)
    if len(args) >= 6:
        batch = norm_dim(args[0])
        channels = norm_dim(args[1])
        in_w = norm_dim(args[3])
        shape_arg = args[4]
        shape_n = int(args[5])
    elif len(args) >= 5:
        batch = norm_dim(args[0])
        channels = norm_dim(args[1])
        in_w = norm_dim(args[2])
        shape_arg = args[3]
        shape_n = int(args[4])
    else:
        return arr.copy()
    shape = raw(shape_arg).astype(int).tolist()[:shape_n]
    out_w = in_w
    if shape:
        out_w = int(shape[-1])
        if out_w <= 0:
            out_w = int(np.uint8(shape[-1]))
    out_w = norm_dim(out_w)
    total_in = batch * channels * in_w
    src = arr[:total_in]
    out = np.empty(batch * channels * out_w, dtype=np.int64)
    for n in range(batch):
        for c in range(channels):
            in_base = (n * channels + c) * in_w
            out_base = (n * channels + c) * out_w
            for w in range(out_w):
                out[out_base + w] = int(src[in_base + (w % in_w)])
    return out


def op_floor(input_arr, *args):
    return raw(input_arr).copy()


def op_transpose(input_arr, D0, D1, D2, D3, D4, rank, P0, P1, P2, P3, P4):
    arr = raw(input_arr)
    dims = [norm_dim(D0), norm_dim(D1), norm_dim(D2), norm_dim(D3), norm_dim(D4)]
    rank = int(rank)
    perm = [int(P0), int(P1), int(P2), int(P3), int(P4)]
    if rank <= 0 or rank > 5:
        return arr.copy()
    active_dims = dims[:rank]
    active_perm = perm[:rank]
    if any(p < 0 or p >= rank for p in active_perm):
        return arr.copy()
    if active_perm == list(range(rank)):
        return arr[:prod(active_dims)].copy()
    return arr[:prod(active_dims)].reshape(active_dims).transpose(active_perm).reshape(-1).astype(np.int64)


def op_gather(input_arr, D0, D1, arg3, arg4, *rest):
    arr = raw(input_arr)
    outer = norm_dim(D0)
    axis_dim = norm_dim(D1)
    if len(rest) >= 2:
        inner = norm_dim(arg3) * norm_dim(arg4)
        indices = rest[0]
        indices_n = int(rest[1])
    elif isinstance(arg3, (list, tuple, np.ndarray)):
        inner = 1
        indices = arg3
        indices_n = int(arg4)
    elif isinstance(arg4, (list, tuple, np.ndarray)):
        inner = norm_dim(arg3)
        indices = arg4
        indices_n = 1
    else:
        return arr.copy()

    idx = raw(indices).astype(int).tolist()[:indices_n]
    out = np.zeros(outer * indices_n * inner, dtype=np.int64)
    for o in range(outer):
        input_base = o * axis_dim * inner
        out_base = o * indices_n * inner
        for i, gather_idx in enumerate(idx):
            if gather_idx < 0:
                gather_idx += axis_dim
            if 0 <= gather_idx < axis_dim:
                src = input_base + gather_idx * inner
                dst = out_base + i * inner
                out[dst:dst + inner] = arr[src:src + inner]
    return out


def broadcast_rhs(rhs: Any, total: int, N: int, C: int, H: int, W: int) -> np.ndarray:
    r = raw(rhs)
    if r.size == 0:
        return np.ones(total, dtype=np.int64)
    if r.size == 1:
        return np.full(total, int(r[0]), dtype=np.int64)
    if r.size == total:
        return r[:total]
    if r.size == C:
        out = np.empty(total, dtype=np.int64)
        spatial = H * W
        for n in range(N):
            for c in range(C):
                start = (n * C + c) * spatial
                out[start:start + spatial] = int(r[c])
        return out
    return np.asarray([int(r[i % r.size]) for i in range(total)], dtype=np.int64)


def op_mul_nchw(input_arr, N, C, H, W, rhs, rhs_n):
    N, C, H, W = norm_dim(N), norm_dim(C), norm_dim(H), norm_dim(W)
    total = N * C * H * W
    lhs = raw(input_arr)[:total]
    br = broadcast_rhs(rhs, total, N, C, H, W)
    return np.asarray([clamp_i8((int(x) * int(y)) >> 7) for x, y in zip(lhs, br)], dtype=np.int64)


def op_add_nchw(input_arr, N, C, H, W, rhs, rhs_n):
    N, C, H, W = norm_dim(N), norm_dim(C), norm_dim(H), norm_dim(W)
    total = N * C * H * W
    lhs = raw(input_arr)[:total]
    br = broadcast_rhs(rhs, total, N, C, H, W)
    return np.asarray([clamp_i8(int(x) + int(y)) for x, y in zip(lhs, br)], dtype=np.int64)


def op_clip_nchw(input_arr, N, C, H, W, min_arr, min_n, max_arr, max_n):
    total = logical_count(N, C, H, W)
    lo = scalar(min_arr, -128)
    hi = scalar(max_arr, 127)
    return np.asarray([min(max(int(v), lo), hi) for v in raw(input_arr)[:total]], dtype=np.int64)


def op_clip(input_arr, D0, D1, D2, min_arr, min_n, max_arr, max_n):
    total = logical_count(D0, D1, D2)
    lo = scalar(min_arr, -128)
    hi = scalar(max_arr, 127)
    return np.asarray([min(max(int(v), lo), hi) for v in raw(input_arr)[:total]], dtype=np.int64)


def op_div(input_arr, *args):
    lhs = raw(input_arr).copy()
    # Matches the common generated 4D ABI: input,N,C,H,W,scale,scale_n.
    if len(args) >= 6 and not isinstance(args[3], (list, tuple, np.ndarray)):
        total = logical_count(args[0], args[1], args[2], args[3])
        den = scalar(args[4], 1)
        return np.asarray([clamp_i8(c_div(v, den)) for v in lhs[:total]], dtype=np.int64)
    # Pointer/rhs ABI: input,D0,D1,D2,rhs,R0,R1,R2.
    if len(args) >= 7:
        total = logical_count(args[0], args[1], args[2])
        rhs = raw(args[3])
        if rhs.size == 0:
            rhs = np.asarray([1], dtype=np.int64)
        return np.asarray([clamp_i8(c_div(lhs[i], rhs[i % rhs.size])) for i in range(total)], dtype=np.int64)
    return lhs


def op_matmul(MA, M1, K1, H1, W1, MB, M2, K2, H2, W2):
    a = raw(MA)
    b = raw(MB)
    batch = min(norm_dim(M1) * norm_dim(K1), norm_dim(M2) * norm_dim(K2))
    rows = norm_dim(H1)
    inner_a = norm_dim(W1)
    inner_b = norm_dim(H2)
    cols = norm_dim(W2)
    inner = min(inner_a, inner_b)
    out = np.empty(batch * rows * cols, dtype=np.int64)
    for bb in range(batch):
        base_a = bb * rows * inner_a
        base_b = bb * inner_b * cols
        base_o = bb * rows * cols
        for r in range(rows):
            for c in range(cols):
                acc = 0
                for k in range(inner):
                    acc += int(a[base_a + r * inner_a + k]) * int(b[base_b + k * cols + c])
                out[base_o + r * cols + c] = clamp_i8(acc >> 7)
    return out


def op_global_average_pool(input_arr, batch, C, H, W=0):
    C, H, W = int(C), int(H), int(W)
    spatial = H if W <= 0 or W > 4096 else H * W
    arr = raw(input_arr)
    out = np.empty(C, dtype=np.int64)
    for c in range(C):
        vals = arr[c * spatial:(c + 1) * spatial]
        out[c] = clamp_i8(c_div(int(vals.sum()), spatial))
    return out


def op_maxpool(input_arr, C, H, W):
    C, H, W = int(C), int(H), int(W)
    arr = raw(input_arr)
    if C == 1 and H > 1 and W >= 2:
        out_w = W // 2
        out = []
        for ch in range(H):
            row = arr[ch * W:(ch + 1) * W]
            for i in range(out_w):
                out.append(max(int(row[2 * i]), int(row[2 * i + 1])))
        return np.asarray(out, dtype=np.int64)
    out_h, out_w = H // 2, W // 2
    out = np.empty(C * out_h * out_w, dtype=np.int64)
    for c in range(C):
        base = c * H * W
        for oh in range(out_h):
            for ow in range(out_w):
                vals = [arr[base + (2 * oh + kh) * W + (2 * ow + kw)] for kh in range(2) for kw in range(2)]
                out[(c * out_h + oh) * out_w + ow] = max(int(v) for v in vals)
    return out


def op_averagepool(input_arr, C, H, W):
    return op_maxpool(input_arr, C, H, W)


def unpack_dw2d_kernel_packed(kernel, channels, in_h, in_w, stride, padding):
    k = raw(kernel)
    # Generator uses tile_C = channels if <=32 else 32, falling back to 16 only
    # when scratch would overflow. Current packed models use these two choices.
    tile_c = channels if channels <= 32 else 32
    if k.size != channels * 9 * 16:
        # Last resort for unusual tile fallback.
        tile_c = 16
    out = np.zeros((channels, 9), dtype=np.int64)
    offset = 0
    for base in range(0, channels, tile_c):
        cur = min(tile_c, channels - base)
        for tap in range(9):
            for c in range(cur):
                out[base + c, tap] = int(k[offset])
                offset += 16
    return out.reshape(-1)


def conv2d_nchw(input_arr, kernel, bias, in_C, in_H, in_W, out_C, kernel_C, kernel_H, kernel_W, stride, pad_H, pad_W, cutbit):
    arr = raw(input_arr)
    ker = raw(kernel)
    bs = raw(bias) if bias is not None else np.zeros(out_C, dtype=np.int64)
    out_H, out_W = output_hw(in_H, in_W, kernel_H, kernel_W, stride, pad_H, pad_W)
    out = np.empty(out_C * out_H * out_W, dtype=np.int64)
    for oc in range(out_C):
        for oh in range(out_H):
            for ow in range(out_W):
                acc = int(bs[oc]) if oc < bs.size else 0
                for ic in range(kernel_C):
                    for kh in range(kernel_H):
                        ih = oh * stride + kh - pad_H
                        if ih < 0 or ih >= in_H:
                            continue
                        for kw in range(kernel_W):
                            iw = ow * stride + kw - pad_W
                            if iw < 0 or iw >= in_W:
                                continue
                            a = int(arr[(ic * in_H + ih) * in_W + iw])
                            b = int(ker[((oc * kernel_C + ic) * kernel_H + kh) * kernel_W + kw])
                            acc += a * b
                out[(oc * out_H + oh) * out_W + ow] = clamp_i8(floor_shift(acc, cutbit))
    return out


def conv2d_ic_k_oc(input_arr, kernel, bias, in_C, in_H, in_W, out_C, kernel_C, kernel_H, kernel_W, stride, pad_H, pad_W, cutbit):
    arr = raw(input_arr)
    ker = raw(kernel)
    bs = raw(bias) if bias is not None else np.zeros(out_C, dtype=np.int64)
    out_H, out_W = output_hw(in_H, in_W, kernel_H, kernel_W, stride, pad_H, pad_W)
    out_c_pad = round_up(out_C, 16)
    out = np.empty(out_C * out_H * out_W, dtype=np.int64)
    for oc in range(out_C):
        for oh in range(out_H):
            for ow in range(out_W):
                acc = int(bs[oc]) if oc < bs.size else 0
                for ic in range(kernel_C):
                    for kh in range(kernel_H):
                        ih = oh * stride + kh - pad_H
                        if ih < 0 or ih >= in_H:
                            continue
                        for kw in range(kernel_W):
                            iw = ow * stride + kw - pad_W
                            if iw < 0 or iw >= in_W:
                                continue
                            a = int(arr[(ic * in_H + ih) * in_W + iw])
                            k = ((ic * kernel_H + kh) * kernel_W + kw) * out_c_pad + oc
                            b = int(ker[k])
                            acc += a * b
                out[(oc * out_H + oh) * out_W + ow] = clamp_i8(floor_shift(acc, cutbit))
    return out


def depthwise2d_nchw(input_arr, kernel, bias, C, in_H, in_W, kernel_H, kernel_W, stride, pad_H, pad_W, cutbit, packed=False):
    arr = raw(input_arr)
    ker = unpack_dw2d_kernel_packed(kernel, C, in_H, in_W, stride, pad_H) if packed else raw(kernel)
    bs = raw(bias) if bias is not None else np.zeros(C, dtype=np.int64)
    out_H, out_W = output_hw(in_H, in_W, kernel_H, kernel_W, stride, pad_H, pad_W)
    out = np.empty(C * out_H * out_W, dtype=np.int64)
    for c in range(C):
        for oh in range(out_H):
            for ow in range(out_W):
                acc = int(bs[c]) if c < bs.size else 0
                for kh in range(kernel_H):
                    ih = oh * stride + kh - pad_H
                    if ih < 0 or ih >= in_H:
                        continue
                    for kw in range(kernel_W):
                        iw = ow * stride + kw - pad_W
                        if iw < 0 or iw >= in_W:
                            continue
                        a = int(arr[(c * in_H + ih) * in_W + iw])
                        b = int(ker[(c * kernel_H + kh) * kernel_W + kw])
                        acc += a * b
                out[(c * out_H + oh) * out_W + ow] = clamp_i8(floor_shift(acc, cutbit))
    return out


def conv1d_ncw(input_arr, kernel, bias, out_C, in_C, in_L, kernel_L, stride, padding, cutbit, depthwise=False):
    arr = raw(input_arr)
    ker = raw(kernel)
    bs = raw(bias) if bias is not None else np.zeros(out_C, dtype=np.int64)
    out_L = (int(in_L) + 2 * int(padding) - int(kernel_L)) // int(stride) + 1
    out = np.empty(out_C * out_L, dtype=np.int64)
    for oc in range(out_C):
        for ol in range(out_L):
            acc = int(bs[oc]) if oc < bs.size else 0
            if depthwise:
                for kk in range(kernel_L):
                    il = ol * stride + kk - padding
                    if 0 <= il < in_L:
                        acc += int(arr[oc * in_L + il]) * int(ker[oc * kernel_L + kk])
            else:
                for ic in range(in_C):
                    for kk in range(kernel_L):
                        il = ol * stride + kk - padding
                        if 0 <= il < in_L:
                            acc += int(arr[ic * in_L + il]) * int(ker[(oc * in_C + ic) * kernel_L + kk])
            out[oc * out_L + ol] = clamp_i8(floor_shift(acc, cutbit))
    return out


def pointwise_packedB(input_arr, kernel, bias, out_C, in_C, in_L, cutbit):
    inp = raw(input_arr)
    ker = raw(kernel)
    bs = raw(bias) if bias is not None else np.zeros(out_C, dtype=np.int64)
    k_pad = round_up(in_C, 16)
    tile_oc = 128 if k_pad <= 64 and out_C >= 128 else 64 if k_pad <= 64 and out_C >= 64 else 16
    out = np.empty(out_C * in_L, dtype=np.int64)
    packed_offset = 0
    for oc_base in range(0, out_C, tile_oc):
        tile_n = min(tile_oc, out_C - oc_base)
        tile_n_pad = round_up(tile_n, 16)
        for n in range(tile_n):
            oc = oc_base + n
            for ol in range(in_L):
                acc = int(bs[oc]) if oc < bs.size else 0
                for ic in range(in_C):
                    a = int(inp[ic * in_L + ol])
                    b = int(ker[packed_offset + ic * tile_n_pad + n])
                    acc += a * b
                out[oc * in_L + ol] = clamp_i8(floor_shift(acc, cutbit))
        packed_offset += k_pad * tile_n_pad
    return out


def op_conv(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, bias, bias_len, stride, pad_H, pad_W, scale, scale_n):
    cutbit = scalar(scale)
    if int(kernel_H) == 1 and int(kernel_W) == 1:
        return conv2d_nchw(input_arr, kernel, bias, int(in_C), int(in_H), int(in_W), int(out_C), int(kernel_C), 1, 1, int(stride), int(pad_H), int(pad_W), cutbit)
    if int(kernel_H) == 1 and int(kernel_W) > 1:
        return conv1d_ncw(input_arr, kernel, bias, int(out_C), int(kernel_C), int(in_H) * int(in_W), int(kernel_W), int(stride), int(pad_H), cutbit)
    if int(kernel_C) == 1 and int(out_C) == int(in_C):
        return depthwise2d_nchw(input_arr, kernel, bias, int(in_C), int(in_H), int(in_W), int(kernel_H), int(kernel_W), int(stride), int(pad_H), int(pad_W), cutbit)
    return conv2d_nchw(input_arr, kernel, bias, int(in_C), int(in_H), int(in_W), int(out_C), int(kernel_C), int(kernel_H), int(kernel_W), int(stride), int(pad_H), int(pad_W), cutbit)


def op_conv_nobias(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, stride, pad_H, pad_W, scale, scale_n):
    return op_conv(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, None, 0, stride, pad_H, pad_W, scale, scale_n)


def op_conv_2d_packedB(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, bias, bias_len, stride, pad_H, pad_W, scale, scale_n):
    return conv2d_ic_k_oc(input_arr, kernel, bias, int(in_C), int(in_H), int(in_W), int(out_C), int(kernel_C), int(kernel_H), int(kernel_W), int(stride), int(pad_H), int(pad_W), scalar(scale))


def op_conv_dw2d(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, bias, bias_len, stride, pad_H, pad_W, scale, scale_n):
    return depthwise2d_nchw(input_arr, kernel, bias, int(in_C), int(in_H), int(in_W), int(kernel_H), int(kernel_W), int(stride), int(pad_H), int(pad_W), scalar(scale), packed=False)


def op_conv_dw2d_packedw(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, bias, bias_len, stride, pad_H, pad_W, scale, scale_n):
    return depthwise2d_nchw(input_arr, kernel, bias, int(in_C), int(in_H), int(in_W), int(kernel_H), int(kernel_W), int(stride), int(pad_H), int(pad_W), scalar(scale), packed=True)


def op_conv_pw_packedB(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, bias, bias_len, stride, pad_H, pad_W, scale, scale_n):
    return pointwise_packedB(input_arr, kernel, bias, int(out_C), int(in_C), int(in_H) * int(in_W), scalar(scale))


def op_conv_pw_nobias_packedB(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, stride, pad_H, pad_W, scale, scale_n):
    return pointwise_packedB(input_arr, kernel, None, int(out_C), int(in_C), int(in_H) * int(in_W), scalar(scale))


def op_conv_1d(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, bias, bias_len, stride, pad_H, pad_W, scale, scale_n):
    return conv1d_ncw(input_arr, kernel, bias, int(out_C), int(kernel_C), int(in_H) * int(in_W), int(kernel_W), int(stride), int(pad_H), scalar(scale))


def op_conv_nobias_dw1d(input_arr, batch, in_C, in_H, in_W, kernel, out_C, kernel_C, kernel_H, kernel_W, stride, pad_H, pad_W, scale, scale_n):
    return conv1d_ncw(input_arr, kernel, None, int(out_C), int(out_C), int(in_H) * int(in_W), int(kernel_W), int(stride), int(pad_H), scalar(scale), depthwise=True)


SOFTMAX_LUT_32 = np.asarray([
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6,
    6, 6, 6, 7, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9,
    10, 10, 10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14,
    14, 15, 15, 15, 16, 16, 17, 17, 18, 18, 19, 20, 20,
    21, 21, 22, 23, 23, 24, 25, 26, 27, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 43, 45,
    46, 47, 49, 50, 52, 54, 55, 57, 59, 61, 63, 64, 67,
    69, 71, 73, 75, 78, 80, 83, 85, 88, 91, 94, 97, 100,
    103, 106, 109, 113, 116, 120, 124, 127
], dtype=np.int64)


def op_softmax(input_arr, M, N):
    arr = raw(input_arr)
    rows, cols = norm_dim(M), norm_dim(N)
    out = np.empty(rows * cols, dtype=np.int64)
    for r in range(rows):
        row = arr[r * cols:(r + 1) * cols]
        max_val = int(row.max()) if row.size else 0
        exps = []
        row_sum = 0
        for v in row:
            shifted = int(v) - max_val
            if shifted < -255:
                adjusted = -255
            elif shifted > 0:
                adjusted = 0
            else:
                adjusted = shifted
            exp_val = int(SOFTMAX_LUT_32[adjusted + 255])
            exps.append(exp_val)
            row_sum += exp_val
        if row_sum == 0:
            row_sum = 1
        for i, exp_val in enumerate(exps):
            out[r * cols + i] = (exp_val * 127 + (row_sum >> 1)) // row_sum
    return out


SIGMOID_LUT_256 = np.asarray([
    -128, -128, -128, -128, -128, -128, -128, -128,
    -127, -127, -127, -127, -127, -126, -126, -126,
    -125, -125, -124, -124, -123, -123, -122, -121,
    -121, -120, -119, -118, -117, -116, -115, -114,
    -113, -112, -110, -109, -107, -106, -104, -103,
    -101, -99, -97, -95, -93, -91, -89, -87,
    -84, -82, -79, -77, -74, -71, -69, -66,
    -63, -60, -57, -54, -51, -47, -44, -41,
    -38, -34, -31, -27, -24, -20, -17, -13,
    -10, -7, -3, 0, 3, 6, 10, 13,
    16, 19, 23, 26, 29, 32, 35, 38,
    41, 44, 47, 50, 52, 55, 58, 60,
    63, 65, 68, 70, 72, 74, 76, 78,
    80, 82, 84, 85, 87, 88, 90, 91,
    93, 94, 95, 96, 97, 98, 99, 100,
    101, 102, 103, 103, 104, 105, 105, 106,
    106, 107, 108, 108, 109, 109, 110, 110,
    111, 111, 112, 112, 113, 113, 113, 114,
    114, 114, 115, 115, 115, 116, 116, 116,
    116, 117, 117, 117, 117, 117, 118, 118,
    118, 118, 118, 118, 119, 119, 119, 119,
    119, 119, 119, 120, 120, 120, 120, 120,
    120, 120, 120, 120, 120, 121, 121, 121,
    121, 121, 121, 121, 121, 121, 121, 121,
    121, 122, 122, 122, 122, 122, 122, 122,
    122, 122, 122, 122, 122, 122, 122, 122,
    123, 123, 123, 123, 123, 123, 123, 123,
    123, 123, 123, 123, 123, 123, 123, 123,
    123, 123, 123, 124, 124, 124, 124, 124,
    124, 124, 124, 124, 124, 124, 124, 124,
    124, 124, 125, 125, 125, 125, 125, 125,
    125, 125, 125, 125, 125, 125, 125, 127,
], dtype=np.int64)


def op_sigmoid(input_arr, *dims):
    arr = raw(input_arr)
    if len(dims) >= 2:
        total = norm_dim(dims[0]) * norm_dim(dims[1])
    else:
        total = arr.size
    out = np.empty(total, dtype=np.int64)
    for i, v in enumerate(arr[:total]):
        idx = max(0, min(255, int(v) + 128))
        out[i] = int(SIGMOID_LUT_256[idx])
    return out


class GeneratedIntegerReference:
    def __init__(self, nn2_dir: Path, out_dir: Path):
        self.nn2_dir = nn2_dir
        self.out_dir = out_dir
        self.tensors: dict[str, np.ndarray] = {}
        self.input_cache: dict[tuple[str, tuple[int, ...]], np.ndarray] = {}
        self.env: dict[str, Any] = self._make_env()

    def _make_env(self) -> dict[str, Any]:
        env: dict[str, Any] = {
            "np": np,
            "Kui_Gemm_PackedB": op_gemm_packedB,
            "Kui_Gemm": op_gemm,
            "Kui_Gemm_Aligned": op_gemm,
            "Kui_FC": op_fc,
            "Kui_FC_PackedB": op_fc_packedB,
            "Kui_Relu": op_relu,
            "Kui_LeakyRelu": op_leaky_relu,
            "Kui_Concat2": op_concat2,
            "Kui_Flatten": op_flatten,
            "Kui_Reshape": op_reshape,
            "Kui_Expand": op_expand,
            "Kui_Floor": op_floor,
            "Kui_Transpose": op_transpose,
            "Kui_Gather": op_gather,
            "Kui_Mul_NCHW": op_mul_nchw,
            "Kui_Add_NCHW": op_add_nchw,
            "Kui_Clip_NCHW": op_clip_nchw,
            "Kui_Clip": op_clip,
            "Kui_Div": op_div,
            "Kui_MatMul": op_matmul,
            "Kui_GlobalAveragePool": op_global_average_pool,
            "Kui_MaxPool": op_maxpool,
            "Kui_AveragePool": op_averagepool,
            "Kui_Conv": op_conv,
            "Kui_Conv_2D": op_conv,
            "Kui_Conv_2D_PackedB": op_conv_2d_packedB,
            "Kui_Conv_IM2COL": op_conv,
            "Kui_Conv_NoFree": op_conv,
            "Kui_Conv_NoBias": op_conv_nobias,
            "Kui_Conv_NoBias_NoFree": op_conv_nobias,
            "Kui_Conv_DW2D": op_conv_dw2d,
            "Kui_Conv_NoFree_PackedW": op_conv_dw2d_packedw,
            "Kui_Conv_DW2D_PackedW": op_conv_dw2d_packedw,
            "Kui_Conv_NoBias_NoFree_PackedW": lambda *args: op_conv_dw2d_packedw(*args[:10], None, 0, *args[10:]),
            "Kui_Conv_PW1D_PackedB": op_conv_pw_packedB,
            "Kui_Conv_PW2D_PackedB": op_conv_pw_packedB,
            "Kui_Conv_PW1D": op_conv,
            "Kui_Conv_PW2D": op_conv,
            "Kui_Conv_NoBias_PW1D_PackedB": op_conv_pw_nobias_packedB,
            "Kui_Conv_NoBias_PW2D_PackedB": op_conv_pw_nobias_packedB,
            "Kui_Conv_1D": op_conv_1d,
            "Kui_Conv_NoBias_DW1D": op_conv_nobias_dw1d,
            "Kui_Softmax": op_softmax,
            "Kui_Sigmoid": op_sigmoid,
        }
        return env

    def load_slices(self) -> list[Path]:
        def key(path: Path) -> int:
            m = re.search(r"slice(\d+)\.py$", path.name)
            return int(m.group(1)) if m else 0
        files = sorted(self.nn2_dir.glob("slice*.py"), key=key)
        if not files:
            raise RuntimeError(f"no slice*.py under {self.nn2_dir}")
        for path in files:
            code = path.read_text(encoding="utf-8")
            exec(compile(code, str(path), "exec"), self.env)
        return files

    def tensor_for_input(self, spec: dict[str, Any]) -> np.ndarray:
        name = spec["name"]
        shape = [int(x) for x in spec.get("shape", [])]
        if name in self.tensors:
            return self.tensors[name]
        key = (name, tuple(shape))
        if key not in self.input_cache:
            self.input_cache[key] = generated_input(shape)
        self.tensors[name] = self.input_cache[key]
        return self.tensors[name]

    def run(self, exit_slices: list[str]) -> list[int]:
        files = self.load_slices()
        trace: list[str] = ["slice	inputs	outputs	elements"]
        exit_set = set(exit_slices)
        final_by_slice: dict[str, list[int]] = {}

        for path in files:
            m = re.search(r"slice(\d+)\.py$", path.name)
            if not m:
                continue
            slice_name = f"slice{m.group(1)}"
            graph_io_path = self.nn2_dir / f"main_{slice_name}_graph_io.json"
            if not graph_io_path.exists():
                continue
            info = read_json(graph_io_path)
            fn = self.env.get(info.get("function", f"main_{slice_name}"))
            if fn is None:
                raise RuntimeError(f"missing function for {slice_name}")
            inputs = [self.tensor_for_input(spec) for spec in info.get("inputs", [])]
            result = fn(*inputs)
            outputs = info.get("outputs", [])
            if len(outputs) == 1:
                result_list = [result]
            elif isinstance(result, tuple):
                result_list = list(result)
            elif isinstance(result, list) and not (len(result) == 2 and isinstance(result[0], str)):
                result_list = list(result)
            else:
                raise RuntimeError(f"{slice_name} returned one value for {len(outputs)} outputs")
            if len(result_list) != len(outputs):
                raise RuntimeError(f"{slice_name} output count mismatch: got {len(result_list)}, expected {len(outputs)}")
            elem_counts: list[str] = []
            slice_values: list[int] = []
            for spec, value in zip(outputs, result_list):
                arr = raw(value).copy()
                expected = prod(int(x) for x in spec.get("shape", []))
                if expected > 0:
                    if arr.size < expected:
                        raise RuntimeError(f"{slice_name}:{spec['name']} produced {arr.size}, expected {expected}")
                    arr = arr[:expected]
                self.tensors[spec["name"]] = arr
                elem_counts.append(str(arr.size))
                slice_values.extend(int(v) for v in arr.reshape(-1).tolist())
            trace.append(
                f"{slice_name}	{','.join(i['name'] for i in info.get('inputs', []))}	"
                f"{','.join(o['name'] for o in outputs)}	{','.join(elem_counts)}"
            )
            if slice_name in exit_set:
                final_by_slice[slice_name] = slice_values

        (self.out_dir / "integer_trace.tsv").write_text("\n".join(trace) + "\n", encoding="utf-8")
        missing = [slice_name for slice_name in exit_slices if slice_name not in final_by_slice]
        if missing:
            raise RuntimeError(f"returned slice(s) {missing} were not executed from {self.nn2_dir}")
        final_values: list[int] = []
        for slice_name in exit_slices:
            final_values.extend(final_by_slice[slice_name])
        save_values(self.out_dir / "integer_golden.tsv", final_values)
        return final_values


def integer_golden(nn2_dir: Path, returned_slice: str | list[str], out_dir: Path) -> list[int]:
    ref = GeneratedIntegerReference(nn2_dir, out_dir)
    if isinstance(returned_slice, str):
        exit_slices = [part for part in returned_slice.split(",") if part]
    else:
        exit_slices = returned_slice
    return ref.run(exit_slices)


# -----------------------------------------------------------------------------
# Build/sim and comparison
# -----------------------------------------------------------------------------

def build_and_run_current(case: str, out_root: Path, probe_slice: str | None = None,
                          probe_after_slice: str | None = None,
                          probe_after_check: bool = False,
                          pointer_dump: bool = False) -> RunResult:
    case_name = f"{case}_abs_golden"
    case_log = out_root / case
    case_log.mkdir(parents=True, exist_ok=True)
    clean_generated_case(case_name)

    rc = run_cmd(
        ["bash", "compile_batch.sh", model_path(case), case_name, case_name, "fix"],
        MLIR_DIR,
        case_log / "01_compile_batch.log",
    )
    if rc != 0:
        return RunResult(case, f"compile_fail:{rc}", [], note=tail_note(case_log / "01_compile_batch.log"), log_dir=case_log)

    nn_case_dir = NN_DIR / "tests" / case_name
    nn2_dir = nn_case_dir / "nn2"
    try:
        if probe_slice:
            exit_slices = [probe_slice]
            lengths = output_lengths_from_slice_json(nn2_dir, probe_slice)
        else:
            exit_slices, lengths = output_lengths(nn2_dir)
        returned = ",".join(exit_slices)
        placement_slices = ([probe_after_slice] * len(lengths)) if probe_after_slice else None
        total = instrument_main_graph_cpp(
            nn_case_dir / "main_graph.cpp",
            exit_slices,
            lengths,
            early_return=bool(probe_slice),
            pointer_dump=pointer_dump,
            placement_slices=placement_slices,
            placement_at_section_end=bool(probe_after_slice and not probe_after_check),
        )
        if pointer_dump:
            keep_main_output_alive_for_pointer_dump(nn_case_dir / "main.cpp")
    except Exception as exc:
        return RunResult(case, "instrument_fail", [], note=str(exc), nn2_dir=nn2_dir, log_dir=case_log)

    rc = run_cmd(
        ["bash", "my_testcase.sh", "lkssfull", case_name],
        NN_DIR,
        case_log / "02_my_testcase.log",
    )
    if rc != 0:
        return RunResult(case, f"build_fail:{rc}", [], note=tail_note(case_log / "02_my_testcase.log"), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    try:
        dump_symbol = DUMP_PTR_SYMBOL if pointer_dump else DUMP_SYMBOL
        addr = symbol_address(ELF_PATH, dump_symbol)
    except Exception as exc:
        return RunResult(case, "symbol_fail", [], note=str(exc), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    sim_case_dir = SIM_DIR / "firmware" / case_name
    if not sim_case_dir.exists():
        return RunResult(case, "firmware_missing", [], note=str(sim_case_dir), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    sim_log_case = SIM_LOG_DIR / case_name
    if sim_log_case.exists():
        shutil.rmtree(sim_log_case)
    dump_file = case_log / "sram_output.tsv"
    sim_env = {
        "KUILOONG_SRAM_DUMP_BYTES": str(total),
        "KUILOONG_SRAM_DUMP_FILE": str(dump_file),
    }
    if pointer_dump:
        sim_env["KUILOONG_SRAM_DUMP_PTR_ADDR"] = f"0x{addr:08x}"
    else:
        sim_env["KUILOONG_SRAM_DUMP_ADDR"] = f"0x{addr:08x}"
    rc = run_cmd(
        ["bash", "scripts/sim/run_pp.sh", "case", case_name],
        ROOT,
        case_log / "03_run_pp_stdout.log",
        env=sim_env,
    )
    copy_sim_logs(case_name, case_log / "sim_log")
    if rc != 0:
        return RunResult(case, f"sim_fail:{rc}", [], note=tail_note(case_log / "03_run_pp_stdout.log"), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)
    if not dump_file.exists():
        return RunResult(case, "dump_missing", [], note=str(dump_file), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    values = parse_sram_dump(dump_file)
    status = "PASS" if len(values) == total else f"dump_size:{len(values)}"
    save_values(case_log / "sim_values.tsv", values)
    return RunResult(case, status, values, total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)


def compare_values(sim: list[int], ref: list[int], diff_path: Path) -> tuple[str, int, int, list[tuple[int, int, int]]]:
    if len(sim) != len(ref):
        return "FAIL:length", max(len(sim), len(ref)), -1, []
    diffs = [(i, s, r) for i, (s, r) in enumerate(zip(sim, ref)) if s != r]
    if diffs:
        with diff_path.open("w", encoding="utf-8") as f:
            f.write("index\tsim\tgolden\n")
            for i, s, r in diffs:
                f.write(f"{i}\t{s}\t{r}\n")
    return ("PASS" if not diffs else "FAIL:mismatch", len(sim), len(diffs), diffs[:20])


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare current firmware final output against generated-code integer golden")
    parser.add_argument("cases", nargs="*", default=DEFAULT_CASES, help="model case names")
    parser.add_argument("--out", default=None, help="log/output root")
    parser.add_argument("--keep-going", action="store_true", help="continue after failures")
    parser.add_argument("--probe-slice", default=None, help="dump and compare a specific generated slice output")
    parser.add_argument("--probe-after-slice", default=None, help="place a probe-slice dump after another generated slice section")
    parser.add_argument("--probe-after-check", action="store_true", help="with --probe-after-slice, place the dump immediately after that slice output check")
    parser.add_argument("--pointer-dump", action="store_true", help="dump bytes from the output pointer instead of copying into a global buffer")
    args = parser.parse_args()

    if args.probe_after_slice and not args.probe_slice:
        parser.error("--probe-after-slice requires --probe-slice")
    if args.probe_after_check and not args.probe_after_slice:
        parser.error("--probe-after-check requires --probe-after-slice")
    if args.pointer_dump and not args.probe_slice:
        parser.error("--pointer-dump requires --probe-slice")

    out_root = Path(args.out) if args.out else ROOT / "batch_logs" / f"absolute_correctness_{time.strftime('%Y%m%d_%H%M%S')}"
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    summary_path = out_root / "summary.tsv"
    rows: list[str] = ["model\tsim_status\tcompare\telements\tmismatches\treturned_slice\tnote"]
    results: list[dict[str, object]] = []

    for case in args.cases:
        print(f"[CASE] {case}", flush=True)
        run = build_and_run_current(case, out_root, args.probe_slice, args.probe_after_slice, args.probe_after_check, args.pointer_dump)
        compare = "SKIP"
        elements: int | str = "-"
        mismatches: int | str = "-"
        note = run.note
        diff_sample: list[tuple[int, int, int]] = []

        if run.status == "PASS":
            try:
                if run.nn2_dir is None:
                    raise RuntimeError("missing generated nn2_dir")
                ref = integer_golden(run.nn2_dir, run.returned_slice, out_root / case)
                compare, elements, mismatches, diff_sample = compare_values(run.values, ref, out_root / case / "diff.tsv")
                if compare != "PASS":
                    note = json.dumps(diff_sample, ensure_ascii=False)
            except Exception as exc:
                compare = "REF_FAIL"
                note = str(exc)

        rows.append(f"{case}\t{run.status}\t{compare}\t{elements}\t{mismatches}\t{run.returned_slice}\t{note}")
        summary_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        results.append({
            "model": case,
            "sim_status": run.status,
            "compare": compare,
            "elements": elements,
            "mismatches": mismatches,
            "returned_slice": run.returned_slice,
            "note": note,
            "nn2_dir": str(run.nn2_dir) if run.nn2_dir else "",
        })
        (out_root / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(rows[-1], flush=True)

        if not args.keep_going and (run.status != "PASS" or compare != "PASS"):
            print(f"[STOP] {case} did not pass. Use --keep-going to continue.", flush=True)
            return 1

    print(f"[DONE] {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
