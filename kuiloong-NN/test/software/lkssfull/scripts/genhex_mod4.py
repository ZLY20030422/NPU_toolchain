#!/usr/bin/env python3
#
# This is free and unencumbered software released into the public domain.
#
# Anyone is free to copy, modify, publish, use, compile, sell, or
# distribute this software, either in source code form or as a compiled
# binary, for any purpose, commercial or non-commercial, and by any
# means.

from sys import argv
from pathlib import Path
from make_hex_pipeline import split_mod4

filename = argv[1]

if __name__ == "__main__":
    split_mod4(Path(filename))
