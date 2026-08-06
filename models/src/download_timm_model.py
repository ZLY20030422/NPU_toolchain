#!/usr/bin/env python3
"""
Download pretrained timm models and export them to ONNX.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Iterable, List


DEFAULT_MODELS = [
    "resnet18",
    "mobilenetv3_small_100",
    "efficientnet_b0",
]


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def _default_out_dir() -> str:
    return os.path.join(_repo_root(), "models")


def _sanitize_name(model_name: str) -> str:
    return model_name.replace("/", "_")


def _parse_models_arg(models_arg: str | None) -> List[str]:
    if not models_arg:
        return []
    return [m.strip() for m in models_arg.split(",") if m.strip()]


def _load_models_file(path: str) -> List[str]:
    models: List[str] = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            item = line.strip()
            if item and not item.startswith("#"):
                models.append(item)
    return models


def _export_onnx(model_name: str, out_dir: str, opset: int = 13) -> str:
    import torch
    import timm
    from timm.data import resolve_model_data_config

    model = timm.create_model(model_name, pretrained=True)
    model.eval()

    data_cfg = resolve_model_data_config(model=model)
    input_size = data_cfg["input_size"]  # (C, H, W)
    dummy = torch.randn(1, *input_size)

    safe_name = _sanitize_name(model_name)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{safe_name}.onnx")

    torch.onnx.export(
        model,
        dummy,
        out_path,
        opset_version=opset,
        input_names=["input"],
        output_names=["output"],
    )
    return out_path


def _iter_models(models: List[str], models_file: str | None) -> Iterable[str]:
    if models:
        yield from models
        return
    if models_file:
        yield from _load_models_file(models_file)
        return
    yield from DEFAULT_MODELS


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download pretrained timm models and export to ONNX."
    )
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated timm model names (e.g. resnet18,mobilenetv3_small_100).",
    )
    parser.add_argument(
        "--models-file",
        default=None,
        help="File with timm model names, one per line (lines starting with # are ignored).",
    )
    parser.add_argument(
        "--out-dir",
        default=_default_out_dir(),
        help="Fixed output directory for ONNX files.",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=13,
        help="ONNX opset version.",
    )
    args = parser.parse_args()

    models = _parse_models_arg(args.models)
    success = True
    for name in _iter_models(models, args.models_file):
        try:
            out_path = _export_onnx(name, args.out_dir, opset=args.opset)
            print(f"[OK] {name} -> {out_path}")
        except Exception as exc:
            success = False
            print(f"[FAIL] {name}: {exc}")

    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
