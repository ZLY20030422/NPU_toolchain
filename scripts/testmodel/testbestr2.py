#!/usr/bin/env python3
"""
testbestr2.py — 端到端测试流程（mlir 编译 → NN 编译 → 仿真运行）

用法:
    python3 scripts/testmodel/testbestr2.py                      # 列出可选 case
    python3 scripts/testmodel/testbestr2.py 11_appbestr2DW       # 从第 1 步开始
    python3 scripts/testmodel/testbestr2.py 11_appbestr2DW 2     # 从第 2 步开始（跳过 mlir）
    python3 scripts/testmodel/testbestr2.py 11_appbestr2DW 3     # 只跑仿真
"""

import subprocess
import sys
import os

# ─── 可选 case 列表 ────────────────────────────────────────────────────────────
# 键:          case 名，同时作为 compile_batch.sh 的 case 参数
# mlir_model:  compile_batch.sh 的模型路径
# mlir_output: compile_batch.sh 的输出名
# nn_case:     my_testcase.sh 的 case 参数（默认同键名）
# sim_cases:   run_pp.sh 的 case 参数列表（默认 [键名]，空列表跳过仿真）
# sim_note:    仿真步骤附加说明（可选）
CASES = {
    "11_appbestr2": {
        "mlir_model":  "model/app_bestr2_32KB_GRUfixed/",
        "mlir_output": "app_bestr2",
    },
    "11_appbestr2DW": {
        "mlir_model":  "model/app_best_DWPW_slice_output_32KB/",
        "mlir_output": "app_bestr2DW",
    },
    "12_appmaterial": {
        "mlir_model":  "model/app_material_slice_output_32KB/",
        "mlir_output": "app_material",
    },
    "13_mlperfad01": {
        "mlir_model":  "model/mlperf_ad01_slice_output_32KB/",
        "mlir_output": "mlperf_ad01",
        "sim_cases":   [],  # 无对应仿真 case
    },
    "13_mlperfad01_14": {
        "mlir_model":  "model/mlperf_ad01_slice_output_32KB_14/",
        "mlir_output": "mlperf_ad01_14",
    },
    "13_mlperfad01_new": {
        "mlir_model":  "model/mlperf_ad01_slice_output_32KB_new/",
        "mlir_output": "mlperf_ad01_14",
        "nn_case":     "13_mlperfad01_14_new",   # NN 编译 case 名与 compile 不同
    },
    "14_mlperfvww": {
        "mlir_model":  "model/mlperf_vww_slice_output_32KB/",
        "mlir_output": "mlperf_vww",
    },
    "15_mlperfresnet": {
        "mlir_model":  "model/mlperf_resnet_slice_output_32KB/",
        "mlir_output": "mlperf_resnet",
    },
    "16_mlperfkws": {
        "mlir_model":  "model/mlperf_kws_slice_output_32KB/",
        "mlir_output": "mlperf_kws",
        "sim_cases":   ["16_mlperfkws", "16_mlperfkws_64"],
        "sim_note":    "16_mlperfkws_64 需要 64KB 堆栈，16/16 全局内存布局",
    },
    "17_mlperfstrww": {
        "mlir_model":  "model/mlperf_str_trans_slice_output_32KB/",
        "mlir_output": "mlperf_str",
    },
}
# ─────────────────────────────────────────────────────────────────────────────

NN_HARD_NAME = "lkssfull_nn"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def run_step(step_name: str, cmd: str, cwd: str) -> None:
    """运行一个 shell 步骤；失败则打印错误并终止整个流程。"""
    abs_cwd = os.path.join(ROOT, cwd)
    print(f"\n{'='*60}")
    print(f"[{step_name}]")
    print(f"  目录: {abs_cwd}")
    print(f"  命令: {cmd}")
    print(f"{'='*60}")

    ret = subprocess.run(cmd, shell=True, cwd=abs_cwd)
    if ret.returncode != 0:
        print(f"\n✗ [{step_name}] 失败 (exit {ret.returncode})，流程终止。", file=sys.stderr)
        sys.exit(ret.returncode)

    print(f"✓ [{step_name}] 完成")


def list_cases() -> None:
    print("可选 case：")
    for name, cfg in CASES.items():
        note = f"  # {cfg['sim_note']}" if "sim_note" in cfg else ""
        print(f"  {name}{note}")


def build_steps(case_name: str, cfg: dict) -> list:
    nn_case   = cfg.get("nn_case", case_name)
    sim_cases = cfg.get("sim_cases", [case_name])
    sim_note  = cfg.get("sim_note", "")

    steps = [
        {
            "name": "mlir 编译",
            "cmd":  f"bash compile_batch.sh {cfg['mlir_model']} {cfg['mlir_output']} {case_name}",
            "cwd":  "kuiloong-mlir",
        },
        {
            "name": "NN 编译",
            "cmd":  f"bash my_testcase.sh {NN_HARD_NAME} {nn_case}",
            "cwd":  "kuiloong-NN/test/software/lkssfull",
        },
    ]

    if sim_cases:
        if sim_note:
            print(f"\n[提示] {sim_note}")
        for sc in sim_cases:
            steps.append({
                "name": f"sim 运行 ({sc})",
                "cmd":  f"bash scripts/sim/run_pp.sh case {sc}",
                "cwd":  ".",
            })
    else:
        steps.append({
            "name": "sim 运行",
            "cmd":  "echo '（该 case 无仿真步骤，跳过）'",
            "cwd":  ".",
        })

    return steps


def main():
    args = sys.argv[1:]

    if not args:
        list_cases()
        print("\n用法: python3 scripts/testmodel/testbestr2.py <case名> [起始步骤]")
        sys.exit(0)

    case_name = args[0]
    if case_name not in CASES:
        print(f"错误: 未知 case '{case_name}'", file=sys.stderr)
        list_cases()
        sys.exit(1)

    start = 1
    if len(args) > 1:
        try:
            start = int(args[1])
        except ValueError:
            print(f"错误: 起始步骤必须是整数，收到 '{args[1]}'", file=sys.stderr)
            sys.exit(1)

    cfg   = CASES[case_name]
    steps = build_steps(case_name, cfg)
    total = len(steps)

    if not 1 <= start <= total:
        print(f"错误: 起始步骤须在 1~{total} 之间，收到 {start}", file=sys.stderr)
        sys.exit(1)

    print(f"[{case_name}] 从第 {start} 步开始，共 {total} 步")

    for step in steps[start - 1:]:
        run_step(step_name=step["name"], cmd=step["cmd"], cwd=step["cwd"])

    print(f"\n✓ 全部步骤完成 [{case_name}]")


if __name__ == "__main__":
    main()
