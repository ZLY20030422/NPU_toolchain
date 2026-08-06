# extract_bins.py
def extract(path, out, offset, length):
    with open(path, 'rb') as f, open(out, 'wb') as g:
        f.seek(offset)
        g.write(f.read(length))

def merge_bins(part1_path, part2_path, out_path):
    with open(part1_path, 'rb') as f1, open(part2_path, 'rb') as f2, open(out_path, 'wb') as out:
        data1 = f1.read()
        data2 = f2.read()

        # 写入第一部分
        out.write(data1)

        # 写入第二部分
        out.write(data2)

    print(f"✅ 已合并 {part1_path} 和 {part2_path} 为 {out_path}")


if __name__ == "__main__":
    extract("build/firmware.bin", "build/ins.bin", 0x00000000, 16*1024)
    extract("build/firmware.bin", "build/memory.bin", 0x00004000, 240*1024)
    merge_bins("build/ins.bin", "build/memory.bin", "build/npu_firmware.bin")
