# 循环输入 a、b，计算 (a+b) * 5.2 * 1.2 / 1000000
# 输入 q 或 exit 退出
while True:
    try:
        a = input("a: ").strip()
        if a.lower() in ("q", "exit"):
            break
        b = input("b: ").strip()
        if b.lower() in ("q", "exit"):
            break
        result = (float(a) + float(b)) * 5.2 * 1.2 / 1000000
        print(f"(a+b) * 5.2 * 1.2 / 1000000 = {result}\n")
    except (ValueError, EOFError, KeyboardInterrupt):
        break
