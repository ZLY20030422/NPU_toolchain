#!/usr/bin/env python3
#
# This is free and unencumbered software released into the public domain.
#
# Anyone is free to copy, modify, publish, use, compile, sell, or
# distribute this software, either in source code form or as a compiled
# binary, for any purpose, commercial or non-commercial, and by any
# means.

from sys import argv
from make_hex_pipeline import make_hex_lines, read_bin

binfile = argv[1]
nwords = int(argv[2])
base = int(argv[3], base=16) if len(argv) > 3 else int("0x00004000", base=16)
bindata = read_bin(binfile)

for line in make_hex_lines(bindata, nwords, base):
    print(line)
