import argparse
from src.convert import convert_run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="完整流水线")
    parser.add_argument("--model", required=True, help="原始 float onnx")
    parser.add_argument("--workspace", default="./workspace", help="工作目录")

    args = parser.parse_args()



    print("Starting model translate...")
    convert_run(args)
