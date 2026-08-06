#!/usr/bin/env python3
"""
模型下载脚本
用于下载常用的深度学习模型
"""

import os
import sys
import urllib.request
import argparse
import ssl

def download_file(url, save_path):
    """下载文件"""
    print(f"正在下载: {url}")
    print(f"保存到: {save_path}")
    
    try:
        # 创建目录
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 创建 SSL 上下文（忽略证书验证）
        ssl_context = ssl._create_unverified_context()
        
        # 下载文件
        with urllib.request.urlopen(url, context=ssl_context) as response:
            with open(save_path, 'wb') as out_file:
                out_file.write(response.read())
        
        print(f"下载完成: {save_path}")
        return True
    except Exception as e:
        print(f"下载失败: {e}")
        return False

def download_mobilenetv2():
    """下载 MobileNetV2 ONNX 模型"""
    # MobileNetV2 ONNX 模型 URL (从 ONNX Model Zoo)
    url = "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx"
    
    # 保存路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "../../models")
    save_path = os.path.join(models_dir, "mobilenetv2.onnx")
    
    return download_file(url, save_path)

def download_mobilenetv2_int8():
    """下载 MobileNetV2 INT8 量化模型"""
    url = "https://github.com/onnx/models/raw/main/validated/vision/classification/mobilenet/model/mobilenetv2-12-int8.onnx"
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, "../../models")
    save_path = os.path.join(models_dir, "mobilenetv2_int8.onnx")
    
    return download_file(url, save_path)

def main():
    parser = argparse.ArgumentParser(description='下载深度学习模型')
    parser.add_argument('--model', type=str, default='mobilenetv2',
                        choices=['mobilenetv2', 'mobilenetv2-int8'],
                        help='要下载的模型名称')
    
    args = parser.parse_args()
    
    if args.model == 'mobilenetv2':
        success = download_mobilenetv2()
    elif args.model == 'mobilenetv2-int8':
        success = download_mobilenetv2_int8()
    else:
        print(f"未知的模型: {args.model}")
        return 1
    
    return 0 if success else 1

if __name__ == "__main__":
    sys.exit(main())
