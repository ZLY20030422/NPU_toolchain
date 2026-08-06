#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
RISC-V Instruction Mix Analyzer (category dictionary based, robust)

Inputs:
  1) --log   : trace log file, one mnemonic per line (e.g. addi)
  2) --table : instruction list CSV, one column with header 'name' (e.g. instr_list.csv)

Outputs:
  - stats csv (default: instr_mix_stats.csv)
  - bar chart png (default: mix.png)
  - pie chart png (default: mix_pie.png)  (when --pie is set)

Usage examples:
  # Manual categorization using CATEGORIES (recommended once categories are complete)
  python analysis_instr.py --log gcc_tracename.log --table instr_list.csv --out mix_bar.png --pie mix_pie.png --mode manual

  # Auto categorization fallback (pattern-based)
  python analysis_instr.py --log gcc_tracename.log --table instr_list.csv --out mix_bar.png --pie mix_pie.png --mode auto

  # Print top unknown instructions
  python analysis_instr.py --log gcc_tracename.log --table instr_list.csv --out mix_bar.png --pie mix_pie.png --unknown_top 50

Notes:
  - This script ALWAYS writes output files (stats + bar, optional pie),
    even if everything becomes Unknown.
  - This script never silently exits: it prints summary + output paths.
"""

import argparse
import csv
import os
import re
from collections import Counter, OrderedDict

import matplotlib.pyplot as plt


# ============================================================
# Manual categories: based on your macro instruction set.
# Put mnemonics in lowercase.
# ============================================================
CATEGORIES = OrderedDict({
    # ---------------- Base Integer ----------------
    "Branch": [
        "beq", "bne", "blt", "bge", "bltu", "bgeu",
        "c_beqz", "c_bnez",
    ],
    "Jump": [
        "jal", "jalr",
        "c_j", "c_jal", "c_jr", "c_jalr",
    ],
    "Load": [
        "lb", "lh", "lw", "ld", "lbu", "lhu", "lwu",
        "flh", "flw", "fld", "flq",
        "c_lw", "c_ld", "c_lq", "c_lwsp", "c_ldsp", "c_lqsp",
        "c_fld", "c_fldsp", "c_flw", "c_flwsp",
    ],
    "Store": [
        "sb", "sh", "sw", "sd",
        "fsh", "fsw", "fsd", "fsq",
        "c_sw", "c_sd", "c_sq", "c_swsp", "c_sdsp", "c_sqsp",
        "c_fsd", "c_fsdsp", "c_fsw", "c_fswsp",
    ],
    "U-type": [
        "lui", "auipc", "c_lui",
    ],
    "ALU-Imm": [
        "addi", "slti", "sltiu", "xori", "ori", "andi",
        "slli", "srli", "srai",
        "slli_rv32", "srli_rv32", "srai_rv32", "rori_rv32",
        "c_addi", "c_addi16sp", "c_addi4spn", "c_srli", "c_srai", "c_slli", "c_andi",
        "c_srli_rv32", "c_srai_rv32", "c_slli_rv32",
        "c_li", "c_mv",
        "c_nop",
    ],
    "ALU-Reg": [
        "add", "sub", "sll", "slt", "sltu", "xor", "srl", "sra", "or", "and",
        "c_add", "c_sub", "c_xor", "c_or", "c_and",
    ],
    "Word-Imm": [
        "addiw", "slliw", "srliw", "sraiw",
        "c_addiw",
    ],
    "Word-Reg": [
        "addw", "subw", "sllw", "srlw", "sraw",
        "c_addw", "c_subw",
    ],

    # ---------------- Fence / Barrier ----------------
    "Fence": [
        "fence", "fence_i", "fence_tso", "pause",
    ],

    # ---------------- M Extension: Mul/Div/Rem ----------------
    "MulDiv": [
        "mul", "mulh", "mulhsu", "mulhu",
        "div", "divu", "rem", "remu",
    ],
    "MulDivW": [
        "mulw", "divw", "divuw", "remw", "remuw",
    ],

    # ---------------- Bitmanip / Zbb/Zbs/Zbp style ----------------
    "Bitmanip": [
        # logic
        "andn", "orn", "xnor",

        # rotate / shift-ones
        "slo", "sro", "rol", "ror",
        "sloi", "sroi", "rori",

        # single-bit operations
        "sbclr", "sbset", "sbinv", "sbext",
        "sbclri", "sbseti", "sbinvi", "sbexti",

        # gorc/grev
        "gorc", "grev", "gorci", "grevi",

        # clz/ctz/pcnt
        "cl0", "ct0", "pcnt",
        "cl0w", "ct0w", "pcntw",

        # sext/zext
        "sext_b", "sext_h",
        "zext_h", "zext_h_rv32",

        # shXadd
        "sh1add", "sh2add", "sh3add",
        "sh1addu_w", "sh2addu_w", "sh3addu_w",

        # carry-less mul
        "clmul", "clmulr", "clmulh",
        "clmulw", "clmulrw", "clmulhw",

        # min/max
        "min", "minu", "max", "maxu",

        # shuffle / unshuffle
        "shfl", "unshfl",
        "shfli", "unshfli",
        "shflw", "unshflw",

        # bit extract/deposit + pack
        "bext", "bdep",
        "bextw", "bdepw",
        "pack", "packu", "packh", "bfp",
        "packw", "packuw", "bfpw",

        # rev / orc
        "rev", "rev8",
        "rev_rv32", "rev8_rv32",
        "orc_b",

        # matrix ops
        "bmatflip", "bmator", "bmatxor",

        # W variants in your set
        "addiwu", "slliu_w", "addwu", "subwu", "addu_w",
        "slow", "srow", "rolw", "rorw",
        "sbclrw", "sbsetw", "sbinvw", "sbextw",
        "gorcw", "grevw",
        "sloiw", "sroiw", "roriw",
        "sbclriw", "sbsetiw", "sbinviw",
        "gorciw", "greviw",
    ],

    # ---------------- CRC / crypto-like ----------------
    "CRC": [
        "crc32_b", "crc32_h", "crc32_w", "crc32_d",
        "crc32c_b", "crc32c_h", "crc32c_w", "crc32c_d",
    ],

    # ---------------- A Extension: Atomic ----------------
    "Atomic": [
        "lr_w", "sc_w", "lr_d", "sc_d",
        "amoswap_w", "amoadd_w", "amoxor_w", "amoor_w", "amoand_w",
        "amomin_w", "amomax_w", "amominu_w", "amomaxu_w",
        "amoswap_d", "amoadd_d", "amoxor_d", "amoor_d", "amoand_d",
        "amomin_d", "amomax_d", "amominu_d", "amomaxu_d",
    ],

    # ---------------- CSR ----------------
    "CSR": [
        # traps / return
        "ecall", "ebreak", "uret", "sret", "mret", "mnret", "dret",
        "wfi", "cease",
        "scall", "sbreak",

        # fences / address translation
        "sfence_vma", "hfence_vvma", "hfence_gvma",

        # cache ops
        "cflush_d_l1", "cdiscard_d_l1",

        # CSR access
        "csrrw", "csrrs", "csrrc", "csrrwi", "csrrsi", "csrrci",

        # FCSR/FRM/FFLAGS style CSR helpers
        "frflags", "fsflags", "fsflagsi",
        "frrm", "fsrm", "fsrmi",
        "fscsr", "frcsr",

        # counters
        "rdcycle", "rdtime", "rdinstret",
        "rdcycleh", "rdtimeh", "rdinstreth",
    ],

    # ---------------- Floating-point (F/D/Q/H + fused) ----------------
    "Floating": [
        # basic ops (single)
        "fadd_s", "fsub_s", "fmul_s", "fdiv_s",
        "fsgnj_s", "fsgnjn_s", "fsgnjx_s",
        "fmin_s", "fmax_s", "fsqrt_s",
        "fle_s", "flt_s", "feq_s",

        # basic ops (double)
        "fadd_d", "fsub_d", "fmul_d", "fdiv_d",
        "fsgnj_d", "fsgnjn_d", "fsgnjx_d",
        "fmin_d", "fmax_d", "fsqrt_d",
        "fle_d", "flt_d", "feq_d",

        # basic ops (quad)
        "fadd_q", "fsub_q", "fmul_q", "fdiv_q",
        "fsgnj_q", "fsgnjn_q", "fsgnjx_q",
        "fmin_q", "fmax_q", "fsqrt_q",
        "fle_q", "flt_q", "feq_q",

        # basic ops (half)
        "fadd_h", "fsub_h", "fmul_h", "fdiv_h",
        "fsgnj_h", "fsgnjn_h", "fsgnjx_h",
        "fmin_h", "fmax_h", "fsqrt_h",
        "fle_h", "flt_h", "feq_h",

        # conversions
        "fcvt_s_d", "fcvt_d_s",
        "fcvt_s_q", "fcvt_q_s",
        "fcvt_d_q", "fcvt_q_d",
        "fcvt_h_s", "fcvt_s_h",
        "fcvt_h_d", "fcvt_d_h",
        "fcvt_h_q", "fcvt_q_h",

        "fcvt_w_s", "fcvt_wu_s", "fcvt_l_s", "fcvt_lu_s",
        "fcvt_w_d", "fcvt_wu_d", "fcvt_l_d", "fcvt_lu_d",
        "fcvt_w_q", "fcvt_wu_q", "fcvt_l_q", "fcvt_lu_q",
        "fcvt_w_h", "fcvt_wu_h",
        "fcvt_l_h", "fcvt_lu_h",

        "fcvt_s_w", "fcvt_s_wu", "fcvt_s_l", "fcvt_s_lu",
        "fcvt_d_w", "fcvt_d_wu", "fcvt_d_l", "fcvt_d_lu",
        "fcvt_q_w", "fcvt_q_wu", "fcvt_q_l", "fcvt_q_lu",
        "fcvt_h_w", "fcvt_h_wu",
        "fcvt_h_l", "fcvt_h_lu",

        # move / class
        "fmv_x_w", "fmv_w_x", "fmv_x_s", "fmv_s_x",
        "fmv_x_d", "fmv_d_x",
        "fmv_x_q", "fmv_q_x",
        "fmv_x_h", "fmv_h_x",
        "fclass_s", "fclass_d", "fclass_q", "fclass_h",

        # fused
        "fmadd_s", "fmsub_s", "fnmsub_s", "fnmadd_s",
        "fmadd_d", "fmsub_d", "fnmsub_d", "fnmadd_d",
        "fmadd_q", "fmsub_q", "fnmsub_q", "fnmadd_q",
        "fmadd_h", "fmsub_h", "fnmsub_h", "fnmadd_h",

        "fsl", "fsr", "fsri",
        "fslw", "fsrw", "fsriw",
    ],

    # # ---------------- Compressed ----------------
    # "Compressed": [
    #     # you have many c_* in your set, list the major ones
    #     "c_addi4spn", "c_fld", "c_lw", "c_flw", "c_fsd", "c_sw", "c_fsw",
    #     "c_addi", "c_jal", "c_li", "c_lui", "c_srli", "c_srai", "c_andi",
    #     "c_sub", "c_xor", "c_or", "c_and", "c_subw", "c_addw",
    #     "c_j", "c_beqz", "c_bnez",
    #     "c_slli", "c_fldsp", "c_lwsp", "c_flwsp", "c_mv", "c_add",
    #     "c_fsdsp", "c_swsp", "c_fswsp", "c_nop", "c_addi16sp",
    #     "c_jr", "c_jalr", "c_ebreak",
    #     # RV64/128
    #     "c_ld", "c_sd", "c_addiw", "c_ldsp", "c_sdsp",
    #     "c_lq", "c_sq", "c_lqsp", "c_sqsp",
    # ],

    # ---------------- Vector ----------------
    "Vector": [
        "vorcsr", "vandcsr", "vsetcsr", "vgetcsr",
        "vadd", "vsub", "vmin", "vmax", "vredmin", "vredmax",
        "vand", "vor", "vxor",
        "vslideup", "vslidedown", "vmv",
        "vssrl", "vssra", "vnclip",
        "vwredsum", "vredsum", "vcompress",
        "vmac", "vmadd",
        "vmul", "vmulhsu", "vmulh",
        "cmix", "cmov",
    ],

    # ---------------- Matrix ----------------
    "Matrix": [
        "msetins1", "mgetins1lsb", "mgetins1msb",
        "msetins2", "mgetins2lsb", "mgetins2msb",
        "msetins3", "mgetins3lsb", "mgetins3msb",
        "msetins4", "mgetins4lsb", "mgetins4msb",
    ],

    # ---------------- Custom / misc custom blocks ----------------
    "Others": [

    ],
})


# ---------------- Helpers ----------------
def normalize(s: str) -> str:
    """Normalize an instruction mnemonic."""
    s = s.strip().lower()
    if not s:
        return ""
    m = re.match(r"[a-zA-Z.][a-zA-Z0-9._]*", s)
    return m.group(0).lower() if m else ""


def read_table_csv(path: str) -> set:
    """Read instruction list table CSV: must include column 'name'."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Table CSV not found: {path}")

    instrs = set()
    with open(path, "r", encoding="utf-8", errors="ignore", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV has no header: {path}")

        # find the actual key that equals 'name' (case-insensitive)
        name_key = None
        for h in reader.fieldnames:
            if h.strip().lower() == "name":
                name_key = h
                break
        if name_key is None:
            raise ValueError(f"CSV must contain a header column named 'name'. Got: {reader.fieldnames}")

        for row in reader:
            ins = normalize(str(row.get(name_key, "")))
            if ins:
                instrs.add(ins)

    if not instrs:
        raise ValueError(f"No instruction names found in table: {path}")
    return instrs


def read_log(path: str) -> list:
    """Read log file: one mnemonic per line."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Log not found: {path}")

    out = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            ins = normalize(line)
            if ins:
                out.append(ins)

    if not out:
        raise ValueError(f"No instructions found in log: {path}")
    return out


def build_category_map(categories: OrderedDict) -> dict:
    """
    Build mnemonic -> category map from CATEGORIES (manual).

    Conflict policy:
      1) If an instruction appears in multiple categories and one of them is "Compressed",
         it will be assigned to "Compressed".
      2) Otherwise, keep the first category, and print a warning.
    """
    mapping = {}
    conflicts = []

    for cat, lst in categories.items():
        for ins in lst:
            ins = normalize(ins)
            if not ins:
                continue

            if ins not in mapping:
                mapping[ins] = cat
            else:
                prev = mapping[ins]
                if prev == cat:
                    continue

                # Rule 1: prefer Compressed
                if prev == "Compressed" and cat != "Compressed":
                    # keep prev
                    conflicts.append((ins, prev, cat, "keep Compressed"))
                    continue
                if cat == "Compressed" and prev != "Compressed":
                    mapping[ins] = "Compressed"
                    conflicts.append((ins, prev, cat, "override to Compressed"))
                    continue

                # Rule 2: keep first category
                conflicts.append((ins, prev, cat, "keep first"))
                continue

    if conflicts:
        print("====== [WARN] Duplicate mnemonics in CATEGORIES ======")
        for ins, prev, new, action in conflicts[:50]:
            print(f"[WARN] {ins}: {prev} vs {new} -> {action}")
        if len(conflicts) > 50:
            print(f"[WARN] ... {len(conflicts) - 50} more conflicts omitted")

    return mapping


def analyze_manual(log_instrs: list[str], table_instrs: set[str]):
    """
    Manual analyze:
      - Use CATEGORIES mapping first.
      - If not in mapping but appears in table -> Unknown
      - If not in table -> UnknownTable (still Unknown category in plot)
    """
    counts = Counter(log_instrs)
    total = sum(counts.values())

    cat_map = build_category_map(CATEGORIES)

    category_counts = Counter()
    unknown_instr_counts = Counter()
    unknown_table_counts = Counter()

    for ins, cnt in counts.items():
        if ins in cat_map:
            category_counts[cat_map[ins]] += cnt
        else:
            # not found in manual categories
            unknown_instr_counts[ins] += cnt
            if ins not in table_instrs:
                unknown_table_counts[ins] += cnt

    return category_counts, unknown_instr_counts, unknown_table_counts, total


def auto_category(ins: str) -> str:
    """Fallback auto categorization (coarse but robust)."""
    ins = normalize(ins)
    if not ins:
        return "Unknown"

    if ins.startswith("c_"):
        return "Compressed"
    if ins.startswith("v") or ins in {"cmix", "cmov"}:
        return "Vector"
    if ins.startswith("amo") or ins.startswith("lr_") or ins.startswith("sc_"):
        return "Atomic"
    if ins.startswith("f") and not ins.startswith("fence") or ins in {"fsl", "fsr", "fsri"}:
        return "Floating"
    if ins.startswith("msetins") or ins.startswith("mgetins"):
        return "Matrix"
    if ins.startswith("csr") or ins.startswith("rd") or ins in {"ecall", "ebreak", "mret", "sret", "uret", "wfi", "cease", "sfence_vma", "hfence_vvma", "hfence_gvma"}:
        return "CSR"
    if ins.startswith("fence"):
        return "Fence"
    if ins in {"beq", "bne", "blt", "bge", "bltu", "bgeu"}:
        return "Branch"
    if ins in {"jal", "jalr"}:
        return "Jump"
    if ins in {"lb", "lh", "lw", "ld", "lbu", "lhu", "lwu"}:
        return "Load"
    if ins in {"sb", "sh", "sw", "sd"}:
        return "Store"
    # "lui", "auipc" 算在 Integer 里吧
    # if ins in {"lui", "auipc"}:
    #     return "U-type"
    return "Integer/Other"


def analyze(log_instrs: list, table_instrs: set, mode: str):
    """Return category_counts, unknown_instr_counts, total."""
    counts = Counter(log_instrs)
    total = sum(counts.values())

    category_counts = Counter()
    unknown_instr_counts = Counter()

    if mode == "manual":
        cat_map = build_category_map(CATEGORIES)
        for ins, cnt in counts.items():
            if ins in cat_map:
                category_counts[cat_map[ins]] += cnt
            else:
                unknown_instr_counts[ins] += cnt

    elif mode == "auto":
        # only count instructions that appear in the table as known,
        # others are unknown
        for ins, cnt in counts.items():
            if ins not in table_instrs:
                unknown_instr_counts[ins] += cnt
            else:
                category_counts[auto_category(ins)] += cnt
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return category_counts, unknown_instr_counts, total


def write_stats_csv(path: str, category_counts: Counter, unknown_instr_counts: Counter, total: int):
    rows = []
    for cat, cnt in sorted(category_counts.items(), key=lambda x: x[1], reverse=True):
        rows.append([cat, cnt, cnt / total * 100])

    unknown_total = sum(unknown_instr_counts.values())
    if unknown_total > 0:
        rows.append(["Unknown", unknown_total, unknown_total / total * 100])

    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "count", "percent_of_total"])
        for r in rows:
            w.writerow(r)


def plot_bar(path: str,
             category_counts: Counter,
             unknown_instr_counts: Counter,
             total: int,
             title: str,
             show_counts: bool = True):
    plot_counts = Counter(category_counts)
    unknown_total = sum(unknown_instr_counts.values())
    if unknown_total > 0:
        plot_counts["Unknown"] += unknown_total

    if sum(plot_counts.values()) == 0:
        plot_counts["Unknown"] = total

    items = sorted(plot_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in items]
    counts = [v for _, v in items]
    percents = [v / total * 100 for v in counts]

    x = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(x, percents)

    ax.set_ylabel("Percentage (%)")
    ax.set_title(title)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")

    # 给顶部留空间，避免文字被裁掉
    ymax = max(percents) if percents else 0
    ax.set_ylim(0, ymax * 1.15 + 1)

    # 逐个柱子标注
    for bar, pct, cnt in zip(bars, percents, counts):
        text = f"{pct:.1f}%"
        if show_counts:
            text += f"\n({cnt})"   # 两行显示：百分比 + 计数
        ax.annotate(
            text,
            xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 3),                 # 向上偏移 3pt
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_pie(path: str, category_counts: Counter, unknown_instr_counts: Counter, total: int, title: str):
    plot_counts = Counter(category_counts)
    unknown_total = sum(unknown_instr_counts.values())
    if unknown_total > 0:
        plot_counts["Unknown"] += unknown_total

    if sum(plot_counts.values()) == 0:
        plot_counts["Unknown"] = total

    items = sorted(plot_counts.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in items]
    values = [v for _, v in items]

    plt.figure(figsize=(7, 7))
    plt.pie(values, labels=labels, autopct="%1.1f%%", startangle=90)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True, help="Trace log: one instruction mnemonic per line")
    parser.add_argument("--table", required=True, help="Instruction list table CSV with header 'name'")
    parser.add_argument("--mode", choices=["manual", "auto"], default="manual",
                        help="manual: use CATEGORIES dict; auto: pattern based fallback")
    parser.add_argument("--out", default="mix_bar.png", help="Output bar chart filename (default: mix_bar.png)")

    # ✅ 改这里：--pie 支持可选参数
    #   - 不写 --pie ：不输出饼图
    #   - 写 --pie ：输出默认文件名 <barname>_pie.png
    #   - 写 --pie mix_pie.png ：输出指定文件名
    parser.add_argument("--pie", nargs="?", const="__AUTO__", default=None,
                        help="Output pie chart. Optional filename. "
                             "Example: --pie OR --pie mix_pie.png")

    parser.add_argument("--out_csv", default="instr_mix_stats.csv", help="Output stats csv (default: instr_mix_stats.csv)")
    parser.add_argument("--unknown_top", type=int, default=30, help="Print top N unknown mnemonics")
    args = parser.parse_args()

    table_instrs = read_table_csv(args.table)
    log_instrs = read_log(args.log)

    if args.mode == "manual":
        category_counts, unknown_instr_counts, unknown_table_counts, total = analyze_manual(log_instrs, table_instrs)
    else:
        category_counts, unknown_instr_counts, total = analyze(log_instrs, table_instrs, args.mode)
        unknown_table_counts = Counter()  # auto 模式下不区分 UnknownTable

    # Always write outputs
    write_stats_csv(args.out_csv, category_counts, unknown_instr_counts, total)
    plot_bar(args.out, category_counts, unknown_instr_counts, total,
             title=f"RISC-V Instruction Mix ({args.mode})")

    pie_path = None
    if args.pie is not None:
        if args.pie == "__AUTO__":
            pie_path = os.path.splitext(args.out)[0] + "_pie.png"
        else:
            pie_path = args.pie

        plot_pie(pie_path, category_counts, unknown_instr_counts, total,
                 title=f"RISC-V Instruction Mix ({args.mode})")

    # Print summary
    unknown_total = sum(unknown_instr_counts.values())
    categorized_total = total - unknown_total

    print("========== Summary ==========")
    print(f"Mode:              {args.mode}")
    print(f"Total in log:      {total}")
    print(f"Categorized:       {categorized_total} ({categorized_total / total * 100:.2f}%)")
    print(f"Unknown:           {unknown_total} ({unknown_total / total * 100:.2f}%)")
    print()
    print(f"[Saved] Stats CSV  -> {args.out_csv}")
    print(f"[Saved] Bar chart  -> {args.out}")
    if pie_path:
        print(f"[Saved] Pie chart  -> {pie_path}")

    if unknown_total > 0:
        print()
        print("====== Top Unknown Instructions ======")
        for ins, cnt in unknown_instr_counts.most_common(args.unknown_top):
            print(f"{ins:20s} {cnt:10d}")


if __name__ == "__main__":
    main()
