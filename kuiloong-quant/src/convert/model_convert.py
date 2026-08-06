import sys
import os
import subprocess
import torch

def convert_run(args):
    # 保存原始输出流
    original_stdout = sys.stdout
    original_stderr = sys.stderr

    if args.workspace == "":
        args.workspace = "output"


    print(f"Using workspace: {args.workspace}")
    # 检查输入模型类型
    input_ext = os.path.splitext(args.model)[1].lower()
    input_name = os.path.basename(args.model).rsplit('.', 1)[0]
    onnx_model_path = args.model  # 默认使用原始输入路径

    # -----------------------
    # TensorFlow (.tflite) -> ONNX
    # -----------------------
    if input_ext == '.tflite':
        # 生成ONNX文件名
        # temp_onnx = args.workspace + "/model/" + input_name + '_temp.onnx'
        onnx_model_path = args.workspace + "/model/" + input_name + '.onnx'

        # 执行TFLite到ONNX的转换
        print(f"Converting TFLite model to ONNX: {args.model} -> {onnx_model_path}")
        # tflite to onnx
        subprocess.run(
            [
                "python3",
                # "python",
                "-m",
                "tf2onnx.convert",
                "--tflite", args.model,
                "--output", onnx_model_path,
                "--inputs-as-nchw"
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )

        print("Conversion completed successfully.")
    # -----------------------
    # PyTorch (.pt / .pth) -> ONNX
    # -----------------------
    elif input_ext in ['.pt', '.pth']:
        # onnx文件名
        onnx_model_path = args.workspace + "/model/" + input_name + '.onnx'

        print(f"Converting PyTorch model to ONNX: {args.model} -> {onnx_model_path}")

        # 加载模型
        model = torch.load(args.model, map_location="cpu")
        print("Loaded type:", type(model))
        model.eval()

        # 🔥 注意：这里需要你给 dummy input（根据模型实际输入维度修改）
        dummy_input = torch.randn(1, 3, 224, 224)

        # 导出 ONNX
        torch.onnx.export(
            model,
            dummy_input,
            onnx_model_path,
            opset_version=13,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output']
        )

        print("PyTorch conversion completed successfully.")

