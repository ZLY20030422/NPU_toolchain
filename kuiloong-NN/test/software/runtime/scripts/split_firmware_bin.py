# extract_bins.py
def extract(path, out, offset, length):
    with open(path, 'rb') as f, open(out, 'wb') as g:
        f.seek(offset)
        g.write(f.read(length))

if __name__ == "__main__":
    extract("build/firmware.bin", "build/ins.bin", 0x00000000, 16*1024)
    extract("build/firmware.bin", "build/memory.bin", 0x20010000, 16*1024)
