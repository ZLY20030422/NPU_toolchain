#!/usr/bin/env python3
"""Run baseline-vs-packed firmware simulations and compare final int8 outputs.

This script avoids UART for output capture. It instruments generated main.cpp to
copy the returned final output(s) into a global SRAM buffer, finds that buffer's
ELF address, asks main_config_pp.py to dump it at simulator exit, then compares
bytes element by element.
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
from typing import Iterable

ROOT = Path(__file__).resolve().parents[2]
MLIR_DIR = ROOT / "kuiloong-mlir"
NN_DIR = ROOT / "kuiloong-NN" / "test" / "software" / "lkssfull"
SIM_DIR = ROOT / "kuiloong-sim"
SIM_LOG_DIR = SIM_DIR / "log"
ELF_PATH = NN_DIR / "build" / "firmware.elf"
DUMP_SYMBOL = "kuiloong_golden_output_dump"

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
    variant: str
    status: str
    values: list[int]
    note: str = ""
    total_bytes: int = 0
    log_dir: Path | None = None


def run_cmd(
    cmd: list[str],
    cwd: Path,
    log_file: Path,
    env: dict[str, str] | None = None,
) -> int:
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


def model_path(case: str) -> str:
    return f"model/{case}/"


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def prod(nums: Iterable[int]) -> int:
    out = 1
    for n in nums:
        out *= int(n)
    return out


def output_lengths_from_slice_json(case_dir: Path, final_slices: list[str]) -> list[int]:
    lengths: list[int] = []
    for slice_name in final_slices:
        graph_io = case_dir / f"main_{slice_name}_graph_io.json"
        data = read_json(graph_io)
        for output in data.get("outputs", []):
            lengths.append(prod(output.get("shape", [])))
    return lengths


def final_slices_from_main_graph(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    matches = re.findall(r"// ----- (slice\d+) -----[^\n]*\[EXIT\]", text)
    if matches:
        return matches
    # Fallback for current generator: return sliceXX_output(s) near function end.
    match = re.search(r"return\s+(slice\d+)_output", text)
    if match:
        return [match.group(1)]
    raise RuntimeError(f"could not find exit slice in {path}")


def output_lengths(case_dir: Path) -> list[int]:
    final_slices = final_slices_from_main_graph(case_dir / "main_graph.cpp")
    return output_lengths_from_slice_json(case_dir, final_slices)


def instrument_main_cpp(path: Path, lengths: list[int]) -> int:
    text = path.read_text(encoding="utf-8")
    total = sum(lengths)
    if total <= 0:
        raise RuntimeError("final output length is zero")

    if DUMP_SYMBOL not in text:
        insert_after = '#include "dma/dma.hpp"\n'
        helper = f'''

extern "C" volatile int8_t {DUMP_SYMBOL}[{total}];
extern "C" volatile uint32_t kuiloong_golden_output_dump_bytes;
volatile int8_t {DUMP_SYMBOL}[{total}];
volatile uint32_t kuiloong_golden_output_dump_bytes = {total}U;

static void kuiloong_copy_output_for_golden(uint32_t offset, const int8_t* src, uint32_t count)
{{
    if (src == nullptr) {{
        return;
    }}
    for (uint32_t i = 0; i < count; ++i) {{
        {DUMP_SYMBOL}[offset + i] = src[i];
    }}
}}
'''
        if insert_after not in text:
            raise RuntimeError(f"include anchor not found in {path}")
        text = text.replace(insert_after, insert_after + helper, 1)

    if "int8_t *final_output = main_graph" in text:
        count = lengths[0]
        marker = "\t// 输出结果验证\n\tACENN_DEBUG(\"Final output received!\");\n\t// TODO: 验证输出结果\n"
        replacement = (
            "\t// 输出结果验证\n"
            "\tACENN_DEBUG(\"Final output received!\");\n"
            f"\tkuiloong_copy_output_for_golden(0U, final_output, {count}U);\n"
        )
        if marker not in text:
            raise RuntimeError("single-output verification marker not found")
        text = text.replace(marker, replacement, 1)
    elif "int8_t **final_outputs = main_graph" in text:
        lines = ["\t// 输出结果验证\n", "\tACENN_DEBUG(\"Final outputs received!\");\n"]
        offset = 0
        for i, count in enumerate(lengths):
            lines.append(f"\tkuiloong_copy_output_for_golden({offset}U, final_outputs[{i}], {count}U);\n")
            offset += count
        marker = "\t// 输出结果验证\n\tACENN_DEBUG(\"Final outputs received!\");\n\t// TODO: 验证输出结果\n"
        if marker not in text:
            raise RuntimeError("multi-output verification marker not found")
        text = text.replace(marker, "".join(lines), 1)
    else:
        raise RuntimeError("could not identify main_graph final output variable")

    path.write_text(text, encoding="utf-8")
    return total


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
            if not line or line.startswith("addr") or line.startswith("bytes") or line.startswith("index"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                values.append(int(parts[1]))
    return values


def copy_sim_logs(case: str, dst: Path) -> None:
    src = SIM_LOG_DIR / case
    if src.exists():
        dst.mkdir(parents=True, exist_ok=True)
        for item in src.iterdir():
            target = dst / item.name
            if item.is_dir():
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)


def build_and_run(case: str, variant: str, out_root: Path, disable_pack: bool) -> RunResult:
    case_name = f"{case}_golden_sram_{variant}"
    case_log = out_root / case / variant
    case_log.mkdir(parents=True, exist_ok=True)

    compile_env = {"KUILOONG_DISABLE_CONV_PACK": "1"} if disable_pack else {}
    rc = run_cmd(
        ["bash", "compile_batch.sh", model_path(case), case_name, case_name, "fix"],
        MLIR_DIR,
        case_log / "01_compile_batch.log",
        env=compile_env,
    )
    if rc != 0:
        return RunResult(case, variant, f"compile_fail:{rc}", [], note=tail_note(case_log / "01_compile_batch.log"), log_dir=case_log)

    nn_case_dir = NN_DIR / "tests" / case_name
    try:
        lengths = output_lengths(nn_case_dir / "nn2")
        total = instrument_main_cpp(nn_case_dir / "main.cpp", lengths)
    except Exception as exc:
        return RunResult(case, variant, "instrument_fail", [], note=str(exc), log_dir=case_log)

    rc = run_cmd(
        ["bash", "my_testcase.sh", "lkssfull", case_name],
        NN_DIR,
        case_log / "02_my_testcase.log",
    )
    if rc != 0:
        return RunResult(case, variant, f"build_fail:{rc}", [], note=tail_note(case_log / "02_my_testcase.log"), total_bytes=total, log_dir=case_log)

    try:
        addr = symbol_address(ELF_PATH, DUMP_SYMBOL)
    except Exception as exc:
        return RunResult(case, variant, "symbol_fail", [], note=str(exc), total_bytes=total, log_dir=case_log)

    sim_case_dir = SIM_DIR / "firmware" / case_name
    if not sim_case_dir.exists():
        return RunResult(case, variant, "firmware_missing", [], note=str(sim_case_dir), total_bytes=total, log_dir=case_log)

    sim_log_case = SIM_LOG_DIR / case_name
    if sim_log_case.exists():
        shutil.rmtree(sim_log_case)
    dump_file = case_log / "sram_output.tsv"
    sim_env = {
        "KUILOONG_SRAM_DUMP_ADDR": f"0x{addr:08x}",
        "KUILOONG_SRAM_DUMP_BYTES": str(total),
        "KUILOONG_SRAM_DUMP_FILE": str(dump_file),
    }
    rc = run_cmd(
        ["bash", "scripts/sim/run_pp.sh", "case", case_name],
        ROOT,
        case_log / "03_run_pp_stdout.log",
        env=sim_env,
    )
    copy_sim_logs(case_name, case_log / "sim_log")
    if rc != 0:
        return RunResult(case, variant, f"sim_fail:{rc}", [], note=tail_note(case_log / "03_run_pp_stdout.log"), total_bytes=total, log_dir=case_log)
    if not dump_file.exists():
        return RunResult(case, variant, "dump_missing", [], note=str(dump_file), total_bytes=total, log_dir=case_log)

    values = parse_sram_dump(dump_file)
    status = "PASS" if len(values) == total else f"dump_size:{len(values)}"
    return RunResult(case, variant, status, values, total_bytes=total, log_dir=case_log)


def tail_note(path: Path, lines: int = 8) -> str:
    if not path.exists():
        return ""
    data = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return " | ".join(data[-lines:])


def compare_values(base: list[int], pack: list[int]) -> tuple[str, int, list[tuple[int, int, int]]]:
    if len(base) != len(pack):
        return "FAIL:length", max(len(base), len(pack)), []
    diffs = [(i, a, b) for i, (a, b) in enumerate(zip(base, pack)) if a != b]
    return ("PASS" if not diffs else "FAIL:mismatch", len(base), diffs[:20])


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare baseline and packed final outputs via SRAM dump")
    parser.add_argument("cases", nargs="*", default=DEFAULT_CASES, help="model case names")
    parser.add_argument("--out", default=None, help="log/output root")
    parser.add_argument("--keep-going", action="store_true", help="continue after failures")
    args = parser.parse_args()

    out_root = Path(args.out) if args.out else ROOT / "batch_logs" / f"golden_sram_compare_{time.strftime('%Y%m%d_%H%M%S')}"
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    summary_path = out_root / "summary.tsv"
    rows: list[str] = ["model\tbase_status\tpack_status\tcompare\telements\tmismatches\tnote"]

    for case in args.cases:
        print(f"[CASE] {case}", flush=True)
        base = build_and_run(case, "base", out_root, disable_pack=True)
        pack = build_and_run(case, "pack", out_root, disable_pack=False)
        if base.status == "PASS" and pack.status == "PASS":
            compare, elements, diffs = compare_values(base.values, pack.values)
            mismatches = len([1 for a, b in zip(base.values, pack.values) if a != b]) if len(base.values) == len(pack.values) else "-"
            note = json.dumps(diffs, ensure_ascii=False)
        else:
            compare = "SKIP"
            elements = "-"
            mismatches = "-"
            note = base.note or pack.note
        rows.append(f"{case}\t{base.status}\t{pack.status}\t{compare}\t{elements}\t{mismatches}\t{note}")
        summary_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(rows[-1], flush=True)
        if not args.keep_going and (base.status != "PASS" or pack.status != "PASS" or compare != "PASS"):
            print(f"[STOP] {case} did not pass. Use --keep-going to continue.", flush=True)
            return 1

    print(f"[DONE] {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
