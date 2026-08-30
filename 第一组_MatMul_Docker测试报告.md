# 第一组 MatMul Docker 测试报告

## 测试结论

成员 1 的三组矩阵乘法已在 Docker 内完成仿真，全部逐元素校验通过：

| M×K×N | 输出尺寸 | REF_CYCLES | SAU_CYCLES | mismatch | 结果 |
|---|---:|---:|---:|---:|---|
| 16×16×16 | 16×16 | 12,210 | 52,982 | 0 | PASS |
| 32×64×32 | 32×32 | 80,018 | 85,730 | 0 | PASS |
| 64×256×256 | 64×256 | 3,090,450 | 475,912 | 0 | PASS |

最终固件日志为 `OPERATOR_TASK_FINAL PASS`。整段 Python 仿真器统计为：

```text
VEU running time:  0
SAU running time:  24207
CPU running time:  5613296
Total running time:  5637503
```

`REF_CYCLES` 是片上稀疏参考结果生成路径的拍数，用于正确性校验，不等同于优化 CPU
矩阵乘法 kernel 的性能。

## 测试入口和实现路径

- 分支：`codex/member1-matmul`
- 测试入口：`kuiloong-NN/test/software/app/operator_tasks/member1_matmul.cpp`
- 公共校验逻辑：`kuiloong-NN/test/software/app/operator_tasks/operator_test_common.hpp`
- 被测算子：`kuiloong-NN/acenn/matrix/gemm.hpp`
- 实际调用：`Gemm_i8_unpadded_packedB(a, b, NULL, M, K, N, 0)`
- 固件构建入口：`kuiloong-NN/test/software/app/Makefile`
- Python 仿真入口：`kuiloong-sim/main_config.py --case gcc_backend`

## 本次 Docker 执行流程

本次使用本机镜像 `npu_toolchain:latest`，并从零重建 SWIG 仿真器模块，避免旧 `.so`
或旧固件影响结果。容器内执行的核心命令如下：

```bash
source /tools/env.sh
make -C kuiloong-sim build
make -C kuiloong-NN/test/software/app clean
make -C kuiloong-NN/test/software/app sim \
  TASK_SOURCE=operator_tasks/member1_matmul.cpp
mkdir -p kuiloong-sim/firmware/gcc_backend kuiloong-sim/log
cp kuiloong-NN/test/software/app/build/{firmware.txt,instruction.hex,memory.hex} \
  kuiloong-sim/firmware/gcc_backend/
cd kuiloong-sim
python3 -B main_config.py --case gcc_backend
```

## 报错排查结论

1. 本次开始时真实复现到 Docker Engine 未启动，报错为找不到
   `dockerDesktopLinuxEngine` 管道。启动 Docker Desktop 并确认 `docker version` 能返回
   Server 版本后恢复。
2. 构建日志中的 `attempt to open <path> failed` 是链接器依次搜索候选路径的详细信息；只要
   后续同一依赖出现 `succeeded` 且 make 退出码为 0，就不是构建失败。本次 `libm.a`、
   `libc.a`、`libgcc.a` 最终均找到。
3. SWIG 构建出现的 `string constant to char*` 和 UART `%c` 格式提示属于现有源码 warning，
   不阻止三个 MatMul 用例编译或仿真。
4. 不再调用旧 `matmul.hpp` 的 8 路微块实现。仓库当前 SAU 配置为 16×16，成员 1 分支使用
   维护中的 16 路分块 GEMM 路径，避免旧实现持续 busy。
5. 每次运行前必须执行 `make clean`、重新复制三份固件文件，并以
   `OPERATOR_TASK_FINAL PASS` 和 `mismatches=0` 作为最终依据。

## 原始日志

- `test_results/member1/simulator_build.log`：SWIG 仿真器模块构建日志
- `test_results/member1/app_clean.log`：固件清理日志
- `test_results/member1/app_build.log`：RISC-V 固件编译、链接与 hex 生成日志
- `test_results/member1/simulator_stdout.log`：Python 仿真器控制台输出
- `test_results/member1/gcc_backend.log`：固件 UART 输出及三组逐元素验收结果

