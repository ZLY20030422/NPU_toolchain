#!/usr/bin/env python3
#
# This is free and unencumbered software released into the public domain.
#
# Anyone is free to copy, modify, publish, use, compile, sell, or
# distribute this software, either in source code form or as a compiled
# binary, for any purpose, commercial or non-commercial, and by any
# means.

from sys import argv

binfile = argv[1]
nwords = int(argv[2])
base = int(argv[3], base=16) if len(argv) > 3 else int("0x00004000", base=16)
# print(base)

with open(binfile, "rb") as f:
    bindata = f.read()

# print(len(bindata))

# assert len(bindata) < 4*nwords
# assert len(bindata) % 4 == 0

for i in range(nwords):
    offset = 4 * i + base
    if offset < len(bindata):
        # objcopy does not pad the final section to a 32-bit boundary. Keep
        # the remaining 1-3 bytes and zero-pad only the absent high bytes.
        w = bindata[offset:offset + 4]
        w += bytes(4 - len(w))
        print("%02x%02x%02x%02x" % (w[3], w[2], w[1], w[0]))
    else:
        print("00000000")
