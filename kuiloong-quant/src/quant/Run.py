import argparse
import os
import subprocess
import shutil
import sys
import onnx


def choose_python_executable():
    from shutil import which

    if os.name == "nt":  # Windows
        candidates = ["python", "python3"]
    else:  # Unix-like
        candidates = ["python3", "python"]

    for name in candidates:
        path = which(name)
        if path:
            return name

    return sys.executable


PY_BIN = choose_python_executable()


# ---------- 工具 ----------
def run(cmd):
    if isinstance(cmd, (list, tuple)):
        print(">>>", " ".join(map(str, cmd)))
    else:
        print(">>>", cmd)
    subprocess.check_call(cmd)

def detect_hw_io(onnx_path, input_suffix="_processed", output_suffix="_dequant_output"):
    model = onnx.load(onnx_path)
    graph = model.graph

    initializer_names = set(init.name for init in graph.initializer)
    graph_input_names = set(inp.name for inp in graph.input)

    tensor_producer = {}       
    node_optype = {}           
    for node in graph.node:
        prod_name = node.name if node.name else None
        node_id = prod_name if prod_name else (node.output[0] if node.output else None)
        if node_id:
            node_optype[node_id] = node.op_type
        for out in node.output:
            tensor_producer[out] = node_id

    true_inputs = set()
    true_outputs = set()

    for node in graph.node:
        if node.op_type == "Constant":
            continue
        for inp in node.input:
            if inp and inp.endswith(input_suffix):
                if node.name:
                    true_inputs.add(node.name)
                elif node.output and len(node.output) > 0 and node.output[0]:
                    true_inputs.add(node.output[0])
                else:
                    true_inputs.add(inp)

    for node in graph.node:
        if node.op_type != "Div":
            continue
        matching_outputs = [out for out in node.output if out and out.endswith(output_suffix)]
        if not matching_outputs:
            continue

        valid = False
        for m_out in matching_outputs:
            if m_out in initializer_names or m_out in graph_input_names:
                continue
            valid = True
            break
        if not valid:
            continue

        for div_in in node.input:
            producer = tensor_producer.get(div_in)
            if not producer:
                continue
            p_op = node_optype.get(producer)
            if p_op == "Constant":
                continue
            true_outputs.add(producer)

    ins = sorted(true_inputs)
    outs = sorted(true_outputs)
    return ins, outs

def process(args):
    # ---------- 目录 ----------
    ws = args.workspace
    os.makedirs(ws, exist_ok=True)
    onnx_out_dir = os.path.join(ws, "onnx_output")
    os.makedirs(onnx_out_dir, exist_ok=True)
    temp_onnx_dir = os.path.join(ws, "temp_onnx")
    os.makedirs(temp_onnx_dir, exist_ok=True)

    extracted_onnx          = os.path.join(temp_onnx_dir, "general_1_extracted.onnx")
    simed_onnx              = os.path.join(temp_onnx_dir, "general_2_simed.onnx")
    pre_split_onnx          = os.path.join(temp_onnx_dir, "general_3_pre_split.onnx")
    renamed_onnx            = os.path.join(temp_onnx_dir, "general_4_renamed.onnx")
    quant_onnx              = os.path.join(temp_onnx_dir, "hw_1_quant.onnx")
    inferred_onnx           = os.path.join(temp_onnx_dir, "hw_2_inferred.onnx")
    padded_onnx             = os.path.join(temp_onnx_dir, "hw_3_padded.onnx")
    final_onnx              = os.path.join(ws, "hw_final.onnx")
    quant_for_result_onnx   = os.path.join(temp_onnx_dir, "sw_quant.onnx")
    final_for_result_onnx   = os.path.join(ws, "sw_final.onnx")
    slice_dir               = os.path.join(ws, "slices")

    input_shape = ""
    overwrite_input_shape_flag = 0

    if args.overwrite_input_shape:
        overwrite_input_shape_flag = 1
    input_shape = args.input_shape


    # ---------- 流程开始 ----------

    # 通用阶段.1 剪去多头输入的额外部分（可选）
    # 根据用户意愿决定是否对输入文件做起始节点裁剪
    if args.starter_enable:
        cmd_start_ext = [
            PY_BIN, "./src/quant/onnx_start_node_selector.py",
            "--input", args.model,
            "--start", args.start_node,
            "--output", extracted_onnx
        ]
        if args.verbose:
            cmd_start_ext.append("--verbose")
        run(cmd_start_ext)
        pre_simed_onnx = extracted_onnx
    else:
        pre_simed_onnx = args.model

    # 通用阶段.2 对动态结构进行优化，分为给定输入形状和忽略两种情况
    if overwrite_input_shape_flag:
        run([
            sys.executable,
            "-m", "onnxsim",
            pre_simed_onnx,
            simed_onnx,
            "--overwrite-input-shape",
            input_shape
        ]) 
    else:
        run([
            sys.executable,
            "-m", "onnxsim",
            pre_simed_onnx,
            simed_onnx
        ]) 

    # 通用阶段.3 若有内存限制的情况，则进行预切分
    if args.slicer_enable:
        cmd_pre_slice = [
            PY_BIN, "./src/quant/onnx_pre_splitter.py",
            "-i", simed_onnx,
            "-o", pre_split_onnx,
            "--peak_mem_elf", str(args.peak_mem_elf),
            "--peak_mem_heap", str(args.peak_mem_heap),
            "--peak_mem_weight", str(args.peak_mem_weight)
        ]
        if args.verbose:
            cmd_pre_slice.append("--verbose")
        run(cmd_pre_slice)
        rename_input_onnx = pre_split_onnx
    else:
        rename_input_onnx = simed_onnx

    # 通用阶段.4 onnx重命名, softmax后续节点预处理
    run([PY_BIN, "./src/quant/onnx_renamer.py",
         "--input", rename_input_onnx,
          "--output", renamed_onnx])


    # ---------- 硬件端处理 ----------
    # 硬件侧Onnx文件生成.1. 量化
    cmd_hw_quant = [
        PY_BIN, "./src/quant/onnx_quantizer.py",
        "--input", renamed_onnx,
        "--output", ws,
        "--input_scale", str(args.input_scale),
        "--bias_mode", args.bias_mode,
        "--act_bits", str(args.act_bits),
    ]
    if args.verbose:
        cmd_hw_quant.append("--verbose")
    run(cmd_hw_quant)
    base_raw = os.path.splitext(os.path.basename(renamed_onnx))[0]
    quant_name = f"{base_raw}_I{args.input_scale}.onnx"
    shutil.move(os.path.join(ws, quant_name), quant_onnx)

    # 硬件侧 Onnx文件生成.2. 流程形状推断
    run([
        sys.executable, "-m", "onnxruntime.tools.symbolic_shape_infer",
        "--input", quant_onnx,
        "--output", inferred_onnx,
        "--auto_merge"
    ])

    # （可选）硬件侧 Onnx文件生成.3. 关键算子形状补齐
    if args.padder_enable:

        cmd_padder = [
            PY_BIN, "./src/quant/onnx_padder.py",
            "--input", inferred_onnx,
            "--output", padded_onnx
        ]
        if args.verbose:
            cmd_padder.append("--verbose")    
        run(cmd_padder)

        # 形状补齐后，再次进行流程形状推断
        run([
            sys.executable, "-m", "onnxruntime.tools.symbolic_shape_infer",
            "--input", padded_onnx,
            "--output", final_onnx,
            "--auto_merge"
        ])
        slice_input_onnx = final_onnx
    else:
        # 使用推断后的结果来做切片 或 复制到输出目录
        shutil.copy2(inferred_onnx, final_onnx)
        slice_input_onnx = final_onnx


    # 检测硬件实际推理所需要的 input 与 output，并调用 onnx_multi_slicer 以生成 trimmed ONNX
    try:
        multi_in, multi_out = detect_hw_io(slice_input_onnx)
        if multi_in or multi_out:
            if args.verbose:
                print("Detected hardware inputs:", multi_in)
                print("Detected hardware outputs:", multi_out)

            def names_exist_in_model(onnx_path, names):
                model = onnx.load(onnx_path)
                graph = model.graph
                node_names = set([n.name for n in graph.node if n.name])
                tensor_names = set()
                for n in graph.node:
                    for t in n.output:
                        tensor_names.add(t)
                    for t in n.input:
                        tensor_names.add(t)
                graph_inputs = set(inp.name for inp in graph.input)
                graph_outputs = set(out.name for out in graph.output)
                all_names = node_names | tensor_names | graph_inputs | graph_outputs
                existing = [n for n in names if n in all_names]
                missing = [n for n in names if n not in all_names]
                return existing, missing

            multi_in_arg = ",".join(multi_in) if multi_in else ""
            multi_out_arg = ",".join(multi_out) if multi_out else ""

            exists_in, missing_in = names_exist_in_model(slice_input_onnx, multi_in)
            exists_out, missing_out = names_exist_in_model(slice_input_onnx, multi_out)

            if missing_in or missing_out:
                print("Warning: some requested names are NOT present in the model. Existing inputs:", exists_in, "missing inputs:", missing_in)
                print("Existing outputs:", exists_out, "missing outputs:", missing_out)

            trimmed_onnx = os.path.join(temp_onnx_dir, os.path.splitext(os.path.basename(slice_input_onnx))[0] + "_trimmed.onnx")

            cmd_multi = [PY_BIN, "./src/quant/onnx_multi_slicer.py",
                        "-i", slice_input_onnx,
                        "-o", trimmed_onnx]
            if multi_in_arg:
                cmd_multi.extend(["--multi_inputs", multi_in_arg])
            if multi_out_arg:
                cmd_multi.extend(["--multi_outputs", multi_out_arg])

            run(cmd_multi)

            # 如果成功生成 trimmed 文件，就用它作为后续的 slice_input_onnx
            if os.path.exists(trimmed_onnx):
                slice_input_onnx = trimmed_onnx
            else:
                print("Warning: expected trimmed onnx not found after onnx_multi_slicer; continuing with original slice_input_onnx.")
        else:
            print("No hardware-style '_processed' inputs or '_dequant_output' div outputs detected. Skipping multi-slicer.")
    except Exception as e:
        print("Warning: detect_hw_io or onnx_multi_slicer invocation failed:", e)
        print("Continuing with original slice_input_onnx.")

    # （可选）硬件侧 Onnx文件生成.4. 切片
    if args.slicer_enable:
        os.makedirs(slice_dir, exist_ok=True)
        cmd_slice = [
            PY_BIN, "./src/quant/onnx_slice_analyzer.py",
            "-i", slice_input_onnx,
            "-o", slice_dir,
            "--peak_mem_elf", str(args.peak_mem_elf),
            "--peak_mem_heap", str(args.peak_mem_heap),
            "--peak_mem_weight", str(args.peak_mem_weight)
        ]
        if args.verbose:
            cmd_slice.append("--verbose")  
        run(cmd_slice)

        os.makedirs(onnx_out_dir, exist_ok=True)

        for fname in os.listdir(slice_dir):
            src = os.path.join(slice_dir, fname)
            dst = os.path.join(onnx_out_dir, fname)

            if os.path.isfile(src):
                shutil.copy2(src, dst)

    else:
        # 若没有启用 slicer：直接把 slice_input_onnx 复制到 onnx_out_dir
        os.makedirs(onnx_out_dir, exist_ok=True)
        dstname = os.path.join(onnx_out_dir, os.path.basename(slice_input_onnx))
        shutil.copy2(slice_input_onnx, dstname)

    # 硬件侧 Onnx文件生成.5.对所有slice进行int转换
    cmd_int_convert = [
        PY_BIN, "./src/quant/onnx_int8_convertor.py",
        "--onnx_out_dir", onnx_out_dir
    ]
    if args.verbose:
        cmd_int_convert.append("--verbose")      
    run(cmd_int_convert)


    # 结果比对侧/软件侧 Onnx生成.1. (软件量化) ----------
    # 软件量化应使用经过裁剪、优化和重命名后的文件（renamed_onnx），并指定--software指令
    cmd_sw_quant = [
        PY_BIN, "./src/quant/onnx_quantizer.py",
        "--input", renamed_onnx,
        "--output", ws,
        "--input_scale", str(args.input_scale),
        "--bias_mode", args.bias_mode,
        "--act_bits", str(args.act_bits),
        "--software"
    ]
    if args.verbose:
        cmd_sw_quant.append("--verbose")      
    run(cmd_sw_quant)
    quant_name = f"{base_raw}_I{args.input_scale}.onnx"
    shutil.move(os.path.join(ws, quant_name), quant_for_result_onnx)

    # 结果比对侧/软件侧 Onnx生成.2. 流程形状推断与优化 ----------
    run([
        sys.executable, "-m", "onnxruntime.tools.symbolic_shape_infer",
        "--input", quant_for_result_onnx,
        "--output", final_for_result_onnx,
        "--auto_merge"
    ])
    run([
        sys.executable, "-m", "onnxsim",
        final_for_result_onnx,
        final_for_result_onnx
    ])

    print("Converter finished.")


if __name__ == "__main__":
    # ---------- CLI ----------
    parser = argparse.ArgumentParser(description="Quant_Pipeline")
    parser.add_argument("--model", required=True, help="请输入原始浮点onnx")
    parser.add_argument("--workspace", default="./workspace", help="工作目录")
    parser.add_argument("--input_scale", type=int, required=True, help="输入缩放系数")
    parser.add_argument("--bias_mode", choices=["add_first", "clip_first"], default="add_first",
                        help="选择bias加和截位的顺序")
    parser.add_argument("--act_bits", type=int, default=8, help="指定激活的位宽")

    # 是否指定开始节点（可选）
    parser.add_argument("--starter_enable", action="store_true",
                        help="如果提供，则在量化后对 quant.onnx 执行 start-node 裁剪（需要 --start_node）")
    parser.add_argument("--start_node", default="", help="起始节点名（从它开始剪到所有输出），与 --starter_enable 配合使用")

    # 是否做onnx切片
    parser.add_argument("--slicer_enable", action="store_true",
                        help="启用 onnx_slicer 切片步骤（必须提供 --peak_mem_elf和--peak_mem_heap）")
    parser.add_argument("--peak_mem_elf",       type=float, default=1.0, help="ELF memory limit per chunk in MB")
    parser.add_argument("--peak_mem_heap",      type=float, default=1.0, help="HEAP memory limit per chunk in MB")
    parser.add_argument("--peak_mem_weight",    type=float, default=0.03125, help="Weight memory limit per chunk in MB")

    # 是否做onnx在硬件侧的形状补齐
    parser.add_argument("--padder_enable", action="store_true",
                        help="给定该参数时，启用针对硬件的关键算子形状补齐。默认不做补齐")

    # 是否覆盖并指定模型的输入形状
    parser.add_argument("--overwrite_input_shape", action="store_true", help="是否要指定输入形状")
    parser.add_argument("--input_shape", default=None, help="指定推理的输入形状")

    parser.add_argument("--verbose", action="store_true", help="打印详细调试信息")
    args = parser.parse_args()

    # 参数校验
    if args.overwrite_input_shape and args.input_shape is None:
        raise ValueError("错误：启用了 --overwrite_input_shape，但未给定 --input_shape。")
    if args.input_shape is not None and not args.overwrite_input_shape:
        raise ValueError("错误：指定了 --input_shape，但未启用 --overwrite_input_shape。")
    if args.slicer_enable and not (args.peak_mem_elf and args.peak_mem_heap):
        raise ValueError("错误：指定了 --slicer_enable，但未提供 --peak_mem_elf或--peak_mem_heap。请提供对应的内存峰值限制。")
    if args.starter_enable and not args.start_node:
        raise ValueError("错误：指定了 --starter_enable，但未指定 --start_node。请指定起始节点。")

    process(args)
