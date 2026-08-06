import argparse
from src.quant import process

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Quant_Pipeline")

    parser.add_argument("--model", required=True,                       help="请输入原始浮点onnx")
    parser.add_argument("--workspace", default="./workspace",           help="工作目录")
    parser.add_argument("--input_scale", type=int, required=True,       help="输入缩放系数")
    parser.add_argument("--bias_mode", choices=["add_first", "clip_first"], default="add_first",
                                                                        help="选择 [bias加] 和 [截位] 的先后顺序")
    parser.add_argument("--act_bits", type=int, default=8,              help="指定激活的位宽")

    # ---------- 起始节点裁剪 ----------
    parser.add_argument("--starter_enable", action="store_true",        help="启用起始节点裁剪功能（需要提供起始节点名）")
    parser.add_argument("--start_node", default="",                     help="起始节点名")

    # ---------- 切片相关参数 ----------
    parser.add_argument("--slicer_enable", action="store_true",         help="启用自动切片功能（需要提供内存限制）")

    parser.add_argument("--peak_mem_elf", type=float, default=1.0,      help="ELF区域的内存限制 (MB)")
    parser.add_argument("--peak_mem_heap", type=float, default=1.0,     help="HEAP区域的内存限制 (MB)")
    parser.add_argument("--peak_mem_weight", type=float, default=0.03125,   help="Weight区域的内存限制 (MB)")

    # ---------- 硬件侧关键算子形状补齐 ----------
    parser.add_argument("--padder_enable", action="store_true",         help="启用针对硬件侧的关键算子形状补齐功能")

    # ---------- 输入形状 ----------
    parser.add_argument("--overwrite_input_shape", action="store_true", help="给定该参数时，将覆盖原模型的输入形状")
    parser.add_argument("--input_shape", default=None,                  help="目标输入形状，例如 '1,3,224,224'")

    parser.add_argument("--verbose", action="store_true",               help="打印详细调试信息")

    args = parser.parse_args()


    # ---------- 参数校验 ----------
    if args.overwrite_input_shape and args.input_shape is None:
        raise ValueError("错误：启用了 --overwrite_input_shape，但未给定 --input_shape。")

    if args.input_shape is not None and not args.overwrite_input_shape:
        raise ValueError("错误：指定了 --input_shape，但未启用 --overwrite_input_shape。")

    if args.slicer_enable and not (args.peak_mem_elf and args.peak_mem_heap):
        raise ValueError("错误：指定了 --slicer_enable，但未提供 --peak_mem_elf 或 --peak_mem_heap。")

    if args.starter_enable and not args.start_node:
        raise ValueError("错误：指定了 --starter_enable，但未指定 --start_node。")

    print("Processing Quant Pipeline!")
    process(args)
