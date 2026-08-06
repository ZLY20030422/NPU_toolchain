#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import csv
import matplotlib.pyplot as plt

TEMPLATE_CSV = """t,delta
0,0
1,3000000
2,6000000
3,-2000000
4,10000000
5,-5000000
6,2500000
7,-3500000
8,1200000
9,-2200000
"""

PALETTES = {
    "ocean": {"areas": ["#7FC8F8", "#68B6EF", "#2A7FDB"], "line": "#1B365D"},
    "warm":  {"areas": ["#FFDD99", "#FFB677", "#FF6F61"], "line": "#7A271A"},
    "retro": {"areas": ["#A8D5BA", "#F9E2AE", "#F7A399"], "line": "#4A4A4A"},
    "mono":  {"areas": ["#D0D0D0", "#A0A0A0", "#707070"], "line": "#202020"},
}


def ensure_csv(csv_path):
    """
    若 csv_path 为空或文件不存在，则在 ./tmp/ 下创建模板 CSV 并返回其路径。
    """
    if not csv_path:
        csv_path = os.path.join(".", "tmp", "memory_events.csv")
    # 确保目录存在
    csv_dir = os.path.dirname(csv_path) or "."
    os.makedirs(csv_dir, exist_ok=True)
    # 若文件不存在，创建模板
    if not os.path.exists(csv_path):
        with open(csv_path, "w", newline="") as f:
            f.write(TEMPLATE_CSV)
        print(f"[info] CSV 不存在，已创建模板：{csv_path}")
    return csv_path

def read_events(csv_path):
    """
    读取 CSV（t, delta），返回排序后的 (ts, deltas) 列表
    """
    ts, deltas = [], []
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f)
        if "t" not in r.fieldnames or "delta" not in r.fieldnames:
            raise ValueError("CSV 必须包含列名: t, delta")
        for row in r:
            ts.append(float(row["t"]))
            deltas.append(float(row["delta"]))
    # 按 t 排序
    paired = sorted(zip(ts, deltas), key=lambda x: x[0])
    if not paired:
        raise ValueError("事件序列为空：请在 CSV 中填写 t,delta 数据")
    ts_sorted, deltas_sorted = zip(*paired)
    return list(ts_sorted), list(deltas_sorted)

def compute_series(base_global, basepool, ts, deltas):
    """
    计算 heap 累积与 total
    """
    # heap 累积
    heap = []
    cur = 0.0
    heap.append(cur)
    for d in deltas:
        cur += d * 2
        if cur < 0:
            cur = 0.0
        heap.append(cur)
    cur = 0.0
    heap.append(cur)

    base_g = [float(base_global)] * (len(ts)+2)
    base_p = [float(basepool)] * (len(ts)+2)
    total = [bg + bp + h for bg, bp, h in zip(base_g, base_p, heap)]

    ts.append(ts[-1]+1)
    ts.append(ts[-1]+1)
    return base_g, base_p, heap, total, ts


def plot_and_save(ts, base_g, base_p, heap, total, title, out_png, palette_name="ocean"):

    pal = PALETTES.get(palette_name, PALETTES["ocean"])
    area_colors = pal["areas"]
    line_color = pal["line"]

    # 单点补偿，避免 stackplot 异常
    if len(ts) == 1:
        ts = [ts[0], ts[0] + 1e-9]
        base_g = [base_g[0], base_g[0]]
        base_p = [base_p[0], base_p[0]]
        heap   = [heap[0], heap[0]]
        total  = [total[0], total[0]]

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(ts, base_g, base_p, heap,
                 labels=["Global (static)", "Basepool", "Heap (malloc/free)"],
                 colors=area_colors)
    ax.plot(ts, total, linewidth=1.5, label="Total", color=line_color)

    ax.set_xlabel("Time / Step")
    ax.set_ylabel("Bytes")
    ax.set_title(title)

    # 调整图例位置
    ax.legend(loc="upper left", bbox_to_anchor=(0.85, 1.35), frameon=False)

    # 仅隐藏上/右边框；底/左用箭头替代
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.spines["left"].set_visible(False)

    # 保留刻度
    ax.tick_params(axis="both", length=4)

    # 在轴的边界画箭头（使用 axes fraction 坐标系，不随数据范围变化）
    arrowprops = dict(arrowstyle='-|>',
                      linewidth=1.2,
                      shrinkA=0, shrinkB=0,
                      mutation_scale=12)

    # X 轴箭头（从稍左到稍右，避免被裁剪）
    ax.annotate("", xy=(1.02, 0.0), xytext=(0.0, 0.0),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=arrowprops, clip_on=False)

    # Y 轴箭头（从稍下到稍上）
    ax.annotate("", xy=(0.0, 1.02), xytext=(0.0, 0.0),
                xycoords="axes fraction", textcoords="axes fraction",
                arrowprops=arrowprops, clip_on=False)

    fig.tight_layout(pad=0.6)
    out_dir = os.path.dirname(out_png)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight", pad_inches=0.3,
                facecolor="white", edgecolor="none")
    plt.close(fig)
    return out_png




def main():
    ap = argparse.ArgumentParser(description="Plot memory usage: Global + Basepool + Heap(malloc/free)")
    ap.add_argument("--base-global", type=float, required=True, help="全局静态数据大小（字节）")
    ap.add_argument("--basepool", type=float, required=True, help="basepool 大小（字节）")
    ap.add_argument("--csv", type=str, default=None, help="事件 CSV 路径（若缺省或文件不存在，将自动在 ./tmp/ 创建模板）")
    ap.add_argument("--title", type=str, default="Memory usage", help="图标题")
    ap.add_argument("--out", type=str, default=None, help="输出 PNG 路径（默认：./tmp/memory_usage.png）")
    ap.add_argument("--palette", type=str, default="ocean", choices=list(PALETTES.keys()), help="配色方案：ocean / warm / retro / mono")
    args = ap.parse_args()

    # 输入输出
    csv_path = ensure_csv(args.csv)
    out_png = args.out or os.path.join(".", "tmp", "memory_usage.png")

    # 读取内存事件csv
    ts, deltas = read_events(csv_path)
    base_g, base_p, heap, total, ts = compute_series(args.base_global, args.basepool, ts, deltas)

    # 画图+保存
    out_path = plot_and_save(ts, base_g, base_p, heap, total, args.title, out_png, args.palette)
    print(f"Saved: {out_path}\nCSV: {csv_path}")

if __name__ == "__main__":
    main()
