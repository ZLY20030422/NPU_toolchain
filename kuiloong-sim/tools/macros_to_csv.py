#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Example:
#   python macros_to_csv.py --in Instructions.hpp --out instr_list.csv
#   python macros_to_csv.py --in Instructions.hpp --out instr_list.csv --no_header

import re
import csv
import argparse


def extract_macro_names(text: str):
    """
    Extract macro names from lines like:
      #define ADD(instr_raw) ...
      #define FENCE_I(instr_raw) ...
    Returns a list of unique names in original order.
    """
    pattern = re.compile(r"^\s*#define\s+([A-Z0-9_]+)\s*\(", re.MULTILINE)
    names = pattern.findall(text)

    # Unique while preserving order
    seen = set()
    uniq = []
    for n in names:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


def extract_macro_names_no_dedup(text: str):
    """
    Same as extract_macro_names but keeps duplicates (in original order).
    """
    pattern = re.compile(r"^\s*#define\s+([A-Z0-9_]+)\s*\(", re.MULTILINE)
    return [m.group(1) for m in pattern.finditer(text)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="infile", required=True,
                        help="Input file containing macros (e.g. .h/.hpp/.txt)")
    parser.add_argument("--out", dest="outfile", default="instr_list.csv",
                        help="Output CSV (default: instr_list.csv)")
    parser.add_argument("--no_dedup", action="store_true",
                        help="Do not deduplicate (keep duplicates)")
    parser.add_argument("--no_header", action="store_true",
                        help="Do not write CSV header (default writes header: name)")
    args = parser.parse_args()

    with open(args.infile, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    if args.no_dedup:
        names = extract_macro_names_no_dedup(text)
    else:
        names = extract_macro_names(text)

    lowered = [n.lower() for n in names]

    # Write CSV: header + one name per row
    with open(args.outfile, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        if not args.no_header:
            writer.writerow(["name"])  # ✅ important: column header for pandas

        for ins in lowered:
            writer.writerow([ins])

    print(f"[OK] Extracted {len(lowered)} instruction names -> {args.outfile}")
    if not args.no_header:
        print("[OK] CSV header written: name")


if __name__ == "__main__":
    main()
