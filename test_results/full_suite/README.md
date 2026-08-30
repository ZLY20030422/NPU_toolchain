# 全量 Docker 验收日志说明

本目录记录 `final/full-operator-suite` 使用统一入口 `full_operator_suite.cpp` 的一次从零验收。
`gcc_backend.log` 中共有 11 行算子结果，11 行均为 `PASS mismatches=0`，并且只有一个
`OPERATOR_TASK_FINAL PASS`。

| 文件 | 内容 |
|---|---|
| `docker_version.log` | Docker Desktop、Engine、containerd 与 runc 版本 |
| `environment.log` | 容器 Linux、Python 与 RISC-V GCC 版本 |
| `simulator_clean.log` | 仿真器 clean 日志 |
| `simulator_build.log` | SWIG CPU/Device/UART 从零重建日志 |
| `app_clean.log` | 固件 make clean 日志 |
| `app_build.log` | 固件编译、链接和 hex 生成日志 |
| `simulator_stdout.log` | Python 仿真器总周期与退出原因 |
| `gcc_backend.log` | UART 算子结果、mismatch 和最终 PASS |

本次构建产物：

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `firmware.txt` | 163,195 | `CA14DAF1216C77F3945C2CE6FFAC9EC9C50449CE7AAD65ED5E962089F697F185` |
| `instruction.hex` | 589,824 | `9BD453C04F26320C099C173A2AA5F00331EE48123F36F632C6EF65BFFEDD2007` |
| `memory.hex` | 589,824 | `67A768CD332ED4F8D0AF50966F91C432B9FF42780EC159CA9165BA204E5122F3` |

构建产物由 Makefile 可重复生成且被 `.gitignore` 排除；哈希用于确认本次报告所对应的具体固件。

