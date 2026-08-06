#!/usr/bin/env python3
"""Compare firmware final int8 output against a software sw_final.onnx golden.

This is the absolute-correctness path used by the quant flow:

  simulator final int8 output
  ==
  quantized tensor from the matching sw_final.onnx, before final dequant Div

The script intentionally does not fall back to generated-code Python stubs. If a
case has no matching sw_final.onnx, it reports NO_SW_FINAL so the result cannot
be mistaken for a real golden comparison.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

import absolute_correctness as ac


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CASES = ac.DEFAULT_CASES


@dataclass
class OutputSpec:
    name: str
    shape: list[int]
    kind: str = "direct"
    source_name: str | None = None
    lut_name: str | None = None


def parse_case_path(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--sw-final expects CASE=PATH, got: {item}")
        case, raw_path = item.split("=", 1)
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        out[case] = path
    return out


def candidate_sw_final_paths(case: str) -> list[Path]:
    return [
        ROOT / "kuiloong-quant" / "output" / case / "sw_final.onnx",
        ROOT / "kuiloong-quant" / "output" / f"mlperf_sameflow_{case}" / "sw_final.onnx",
        ROOT / "batch_logs" / "absolute_ref_try" / case / "sw_final.onnx",
    ]


def resolve_sw_final(case: str, explicit: dict[str, Path], model_dir: Path | None = None) -> Path | None:
    if case in explicit:
        return explicit[case]
    if model_dir is not None:
        candidates = []
        if model_dir.name == "onnx_output":
            candidates.append(model_dir.parent / "sw_final.onnx")
        candidates.append(model_dir / "sw_final.onnx")
        for path in candidates:
            if path.is_file():
                return path
    for path in candidate_sw_final_paths(case):
        if path.is_file():
            return path
    return None


def parse_model_dirs(items: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"--model-dir expects CASE=PATH, got: {item}")
        case, raw_path = item.split("=", 1)
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        out[case] = path
    return out


def prod(values: list[int]) -> int:
    out = 1
    for value in values:
        out *= int(value)
    return out


def tensor_shape(value_info: Any) -> list[int]:
    dims: list[int] = []
    for dim in value_info.type.tensor_type.shape.dim:
        dims.append(int(dim.dim_value) if dim.dim_value else 1)
    return dims


def tensor_dtype(value_info: Any) -> int:
    return int(value_info.type.tensor_type.elem_type)


def generated_i8_input(shape: list[int]) -> np.ndarray:
    total = prod(shape)
    return np.arange(total, dtype=np.uint8).view(np.int8).reshape(shape)


def initializer_map(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    return {
        init.name: numpy_helper.to_array(init)
        for init in model.graph.initializer
    }


def input_scale_for_model(model: onnx.ModelProto) -> float:
    inits = initializer_map(model)
    if "input_quant_scale" in inits:
        value = np.asarray(inits["input_quant_scale"]).reshape(-1)
        if value.size:
            return float(value[0])
    return 1.0


def producer_map(model: onnx.ModelProto) -> dict[str, onnx.NodeProto]:
    producers: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for output in node.output:
            producers[output] = node
    return producers


def _runtime_softmax_source(
    producers: dict[str, onnx.NodeProto],
    inits: dict[str, np.ndarray],
    output_name: str,
) -> tuple[str, str] | None:
    """Return (logits_name, lut_name) if output_name is software LUT softmax."""
    cast_to_float = producers.get(output_name)
    if cast_to_float is None or cast_to_float.op_type != "Cast" or not cast_to_float.input:
        return None

    gather = producers.get(cast_to_float.input[0])
    if gather is None or gather.op_type != "Gather" or len(gather.input) < 2:
        return None
    lut_name = gather.input[0]
    if lut_name not in inits:
        return None

    cast_index = producers.get(gather.input[1])
    if cast_index is None or cast_index.op_type != "Cast" or not cast_index.input:
        return None

    add255 = producers.get(cast_index.input[0])
    if add255 is None or add255.op_type != "Add" or not add255.input:
        return None

    clip = producers.get(add255.input[0])
    if clip is None or clip.op_type != "Clip" or not clip.input:
        return None

    sub = producers.get(clip.input[0])
    if sub is None or sub.op_type != "Sub" or len(sub.input) < 2:
        return None

    return sub.input[0], lut_name


def output_specs(model: onnx.ModelProto) -> list[OutputSpec]:
    producers = producer_map(model)
    inits = initializer_map(model)
    selected: list[OutputSpec] = []
    for graph_output in model.graph.output:
        name = graph_output.name
        shape = tensor_shape(graph_output)
        node = producers.get(name)
        if (
            node is not None
            and node.op_type == "Div"
            and len(node.input) >= 1
            and name.endswith("_dequant_output")
        ):
            quant_name = node.input[0]
        else:
            quant_name = name

        softmax_source = _runtime_softmax_source(producers, inits, quant_name)
        if softmax_source is not None:
            source_name, lut_name = softmax_source
            selected.append(OutputSpec(
                name=quant_name,
                shape=shape,
                kind="runtime_softmax",
                source_name=source_name,
                lut_name=lut_name,
            ))
        else:
            selected.append(OutputSpec(name=quant_name, shape=shape))
    return selected


def add_internal_outputs(model: onnx.ModelProto, outputs: list[OutputSpec]) -> onnx.ModelProto:
    patched = copy.deepcopy(model)
    existing = {out.name for out in patched.graph.output}
    for spec in outputs:
        name = spec.source_name if spec.kind == "runtime_softmax" else spec.name
        if name is None:
            continue
        if name not in existing:
            patched.graph.output.extend([
                helper.make_tensor_value_info(name, TensorProto.FLOAT, spec.shape)
            ])
            existing.add(name)
    return patched


def make_onnx_inputs(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    inits = {init.name for init in model.graph.initializer}
    scale = input_scale_for_model(model)
    feeds: dict[str, np.ndarray] = {}
    for graph_input in model.graph.input:
        if graph_input.name in inits:
            continue
        shape = tensor_shape(graph_input)
        dtype = tensor_dtype(graph_input)
        q = generated_i8_input(shape)
        if dtype == TensorProto.INT8:
            feeds[graph_input.name] = q
        elif dtype == TensorProto.UINT8:
            feeds[graph_input.name] = q.astype(np.uint8)
        else:
            feeds[graph_input.name] = q.astype(np.float32) / np.float32(scale)
    return feeds


def runtime_softmax_q127(logits: np.ndarray, shape: list[int], lut: np.ndarray) -> list[int]:
    arr = np.rint(np.asarray(logits).reshape(-1)).astype(np.int64)
    lut_arr = np.asarray(lut).reshape(-1).astype(np.int64)
    if lut_arr.size != 256:
        raise ValueError(f"softmax LUT must have 256 entries, got {lut_arr.size}")

    cols = int(shape[-1]) if shape else int(arr.size)
    rows = int(arr.size // cols) if cols > 0 else 0
    values: list[int] = []
    for row_idx in range(rows):
        row = arr[row_idx * cols:(row_idx + 1) * cols]
        row_max = int(row.max()) if row.size else 0
        exps: list[int] = []
        row_sum = 0
        for value in row:
            shifted = int(value) - row_max
            if shifted < -255:
                adjusted = -255
            elif shifted > 0:
                adjusted = 0
            else:
                adjusted = shifted
            exp_val = int(lut_arr[adjusted + 255])
            exps.append(exp_val)
            row_sum += exp_val
        if row_sum == 0:
            row_sum = 1
        for exp_val in exps:
            values.append(int((exp_val * 127 + (row_sum >> 1)) // row_sum))
    return values


def sw_onnx_golden(sw_final: Path, out_dir: Path) -> list[int]:
    model = onnx.load(str(sw_final))
    selected = output_specs(model)
    patched = add_internal_outputs(model, selected)
    tmp_model = out_dir / "sw_final_with_quant_outputs.onnx"
    onnx.save(patched, str(tmp_model))

    sess = ort.InferenceSession(str(tmp_model), providers=["CPUExecutionProvider"])
    feeds = make_onnx_inputs(model)
    output_names = [
        spec.source_name if spec.kind == "runtime_softmax" else spec.name
        for spec in selected
    ]
    output_names = [name for name in output_names if name is not None]
    arrays = sess.run(output_names, feeds)
    arrays_by_name = {name: arr for name, arr in zip(output_names, arrays)}
    inits = initializer_map(model)

    values: list[int] = []
    for spec in selected:
        if spec.kind == "runtime_softmax":
            if spec.source_name is None or spec.lut_name is None:
                raise ValueError(f"incomplete runtime softmax spec for {spec.name}")
            values.extend(runtime_softmax_q127(
                arrays_by_name[spec.source_name],
                spec.shape,
                inits[spec.lut_name],
            ))
        else:
            arr = arrays_by_name[spec.name]
            rounded = np.rint(np.asarray(arr).reshape(-1))
            clipped = np.clip(rounded, -128, 127).astype(np.int16)
            values.extend(int(x) for x in clipped.tolist())

    ac.save_values(out_dir / "sw_onnx_golden.tsv", values)
    meta = {
        "sw_final": str(sw_final),
        "outputs": [
            {
                "name": spec.name,
                "kind": spec.kind,
                "source_name": spec.source_name,
                "lut_name": spec.lut_name,
                "shape": spec.shape,
            }
            for spec in selected
        ],
        "onnx_fetches": output_names,
        "input_feeds": {
            name: {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
            }
            for name, value in feeds.items()
        },
        "input_quant_scale": input_scale_for_model(model),
    }
    (out_dir / "sw_onnx_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return values


def exit_slices_from_main_graph(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    matches = re.findall(r"// ----- (slice\d+) ----- \[EXIT\]", text)
    if matches:
        return matches
    match = re.search(r"return\s+(slice\d+)_output\s*;", text)
    if match:
        return [match.group(1)]
    raise RuntimeError(f"could not find exit slices in {path}")


def output_lengths_for_exit_slices(nn2_dir: Path, exit_slices: list[str]) -> list[int]:
    lengths: list[int] = []
    for slice_name in exit_slices:
        graph_io = nn2_dir / f"main_{slice_name}_graph_io.json"
        data = ac.read_json(graph_io)
        outputs = data.get("outputs", [])
        if not outputs:
            raise RuntimeError(f"no outputs found in {graph_io}")
        for output in outputs:
            lengths.append(ac.prod(output.get("shape", [])))
    return lengths


def instrument_main_graph_cpp(path: Path, exit_slices: list[str], lengths: list[int]) -> int:
    text = path.read_text(encoding="utf-8")
    total = sum(lengths)
    if total <= 0:
        raise RuntimeError("final output length is zero")

    if ac.DUMP_SYMBOL not in text:
        insert_after = '#include "dma/memcpy.hpp"\n'
        helper = (
            f'\n\nextern "C" volatile int8_t {ac.DUMP_SYMBOL}[{total}];\n'
            f'extern "C" volatile uint32_t kuiloong_absolute_output_dump_bytes;\n'
            f'volatile int8_t {ac.DUMP_SYMBOL}[{total}];\n'
            f'volatile uint32_t kuiloong_absolute_output_dump_bytes = {total}U;\n\n'
            'static void kuiloong_copy_output_for_sw_onnx(uint32_t offset, const int8_t* src, uint32_t count)\n'
            '{\n'
            '    if (src == nullptr) {\n'
            '        return;\n'
            '    }\n'
            '    for (uint32_t i = 0; i < count; ++i) {\n'
            f'        {ac.DUMP_SYMBOL}[offset + i] = src[i];\n'
            '    }\n'
            '}\n'
        )
        if insert_after not in text:
            raise RuntimeError(f"include anchor not found in {path}")
        text = text.replace(insert_after, insert_after + helper, 1)

    offset = 0
    length_index = 0
    for slice_name in exit_slices:
        if length_index >= len(lengths):
            raise RuntimeError("exit slice / output length mismatch")
        count = lengths[length_index]
        length_index += 1
        check_block = (
            f'\tif (!KUILOONG_CHECK_I8_OUTPUT({slice_name}_output, "{slice_name}")) {{\n'
            f'\t\treturn nullptr;\n'
            f'\t}}\n'
        )
        copy_line = f'\tkuiloong_copy_output_for_sw_onnx({offset}U, {slice_name}_output, {count}U);\n'
        if copy_line in text:
            offset += count
            continue
        if check_block in text:
            text = text.replace(check_block, check_block + copy_line, 1)
        else:
            return_line = f"\treturn {slice_name}_output;\n"
            if return_line in text:
                text = text.replace(return_line, copy_line + return_line, 1)
            else:
                exit_re = re.compile(
                    rf"(\n\t// ----- {re.escape(slice_name)} -----[^\n]*\[EXIT\][\s\S]*?)(?=\n\t// ----- slice\d+ -----|\n\t// ===== 返回最终结果 =====|\n\}})",
                    re.MULTILINE,
                )
                match = exit_re.search(text)
                if match is None:
                    raise RuntimeError(f"output check block not found for {slice_name} in {path}")
                insert_at = match.end(1)
                text = text[:insert_at] + copy_line + text[insert_at:]
        offset += count

    if length_index != len(lengths):
        raise RuntimeError("unused output lengths after instrumentation")
    path.write_text(text, encoding="utf-8")
    return total


def build_and_run_model_path(case: str, model_arg: str, out_root: Path) -> ac.RunResult:
    case_name = f"{case}_sw_onnx_abs"
    case_log = out_root / case
    case_log.mkdir(parents=True, exist_ok=True)
    ac.clean_generated_case(case_name)

    rc = ac.run_cmd(
        ["bash", "compile_batch.sh", model_arg, case_name, case_name, "fix"],
        ac.MLIR_DIR,
        case_log / "01_compile_batch.log",
    )
    if rc != 0:
        return ac.RunResult(case, f"compile_fail:{rc}", [], note=ac.tail_note(case_log / "01_compile_batch.log"), log_dir=case_log)

    nn_case_dir = ac.NN_DIR / "tests" / case_name
    nn2_dir = nn_case_dir / "nn2"
    try:
        exit_slices = exit_slices_from_main_graph(nn_case_dir / "main_graph.cpp")
        lengths = output_lengths_for_exit_slices(nn2_dir, exit_slices)
        total = instrument_main_graph_cpp(nn_case_dir / "main_graph.cpp", exit_slices, lengths)
        returned = ",".join(exit_slices)
    except Exception as exc:
        return ac.RunResult(case, "instrument_fail", [], note=str(exc), nn2_dir=nn2_dir, log_dir=case_log)

    rc = ac.run_cmd(
        ["bash", "my_testcase.sh", "lkssfull", case_name],
        ac.NN_DIR,
        case_log / "02_my_testcase.log",
    )
    if rc != 0:
        return ac.RunResult(case, f"build_fail:{rc}", [], note=ac.tail_note(case_log / "02_my_testcase.log"), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    try:
        addr = ac.symbol_address(ac.ELF_PATH, ac.DUMP_SYMBOL)
    except Exception as exc:
        return ac.RunResult(case, "symbol_fail", [], note=str(exc), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    sim_case_dir = ac.SIM_DIR / "firmware" / case_name
    if not sim_case_dir.exists():
        return ac.RunResult(case, "firmware_missing", [], note=str(sim_case_dir), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    sim_log_case = ac.SIM_LOG_DIR / case_name
    if sim_log_case.exists():
        import shutil
        shutil.rmtree(sim_log_case)
    dump_file = case_log / "sram_output.tsv"
    sim_env = {
        "KUILOONG_SRAM_DUMP_ADDR": f"0x{addr:08x}",
        "KUILOONG_SRAM_DUMP_BYTES": str(total),
        "KUILOONG_SRAM_DUMP_FILE": str(dump_file),
    }
    rc = ac.run_cmd(
        ["bash", "scripts/sim/run_pp.sh", "case", case_name],
        ROOT,
        case_log / "03_run_pp_stdout.log",
        env=sim_env,
    )
    ac.copy_sim_logs(case_name, case_log / "sim_log")
    if rc != 0:
        return ac.RunResult(case, f"sim_fail:{rc}", [], note=ac.tail_note(case_log / "03_run_pp_stdout.log"), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)
    if not dump_file.exists():
        return ac.RunResult(case, "dump_missing", [], note=str(dump_file), total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)

    values = ac.parse_sram_dump(dump_file)
    status = "PASS" if len(values) == total else f"dump_size:{len(values)}"
    ac.save_values(case_log / "sim_values.tsv", values)
    return ac.RunResult(case, status, values, total_bytes=total, returned_slice=returned, nn2_dir=nn2_dir, log_dir=case_log)


def build_and_run_model_dir(case: str, model_dir: Path, out_root: Path) -> ac.RunResult:
    return build_and_run_model_path(case, str(model_dir), out_root)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare current firmware output against matching sw_final.onnx golden",
    )
    parser.add_argument("cases", nargs="*", default=DEFAULT_CASES)
    parser.add_argument("--out", default=None)
    parser.add_argument("--sw-final", action="append", default=[], metavar="CASE=PATH")
    parser.add_argument("--model-dir", action="append", default=[], metavar="CASE=PATH")
    parser.add_argument("--keep-going", action="store_true")
    args = parser.parse_args()

    explicit = parse_case_path(args.sw_final)
    model_dirs = parse_model_dirs(args.model_dir)
    out_root = Path(args.out) if args.out else ROOT / "batch_logs" / f"sw_onnx_correctness_{time.strftime('%Y%m%d_%H%M%S')}"
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    rows = ["model\tsim_status\tcompare\telements\tmismatches\treturned_slice\tsw_final\tnote"]
    results: list[dict[str, object]] = []

    for case in args.cases:
        case_dir = out_root / case
        case_dir.mkdir(parents=True, exist_ok=True)
        model_dir = model_dirs.get(case)
        sw_final = resolve_sw_final(case, explicit, model_dir)

        run = (
            build_and_run_model_dir(case, model_dir, out_root)
            if model_dir is not None
            else build_and_run_model_path(case, f"model/{case}/", out_root)
        )
        compare = "SKIP"
        elements: int | str = "-"
        mismatches: int | str = "-"
        note = run.note
        diff_sample: list[tuple[int, int, int]] = []

        if run.status == "PASS":
            if sw_final is None:
                compare = "NO_SW_FINAL"
                note = "no matching sw_final.onnx found; pass --sw-final CASE=PATH or regenerate the quant workspace"
            elif not sw_final.is_file():
                compare = "NO_SW_FINAL"
                note = f"sw_final not found: {sw_final}"
            else:
                try:
                    ref = sw_onnx_golden(sw_final, case_dir)
                    compare, elements, mismatches, diff_sample = ac.compare_values(
                        run.values,
                        ref,
                        case_dir / "diff.tsv",
                    )
                    if compare != "PASS":
                        note = f"first diffs: {diff_sample[:5]}"
                except Exception as exc:
                    compare = "REF_FAIL"
                    note = str(exc)

        rows.append(
            f"{case}\t{run.status}\t{compare}\t{elements}\t{mismatches}\t"
            f"{run.returned_slice}\t{sw_final or '-'}\t{note}"
        )
        results.append({
            "model": case,
            "sim_status": run.status,
            "compare": compare,
            "elements": elements,
            "mismatches": mismatches,
            "returned_slice": run.returned_slice,
            "sw_final": str(sw_final) if sw_final else "",
            "note": note,
            "diff_sample": diff_sample,
        })

        (out_root / "summary.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        (out_root / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if not args.keep_going and (run.status != "PASS" or compare != "PASS"):
            break

    print(out_root / "summary.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
