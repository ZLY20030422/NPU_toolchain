# 完整算子实现与 Docker 验收报告

## 1. 项目目标与最终结论

本版本不再按五人拆分算子。最终要求是：五位成员中的每一位都从同一份完整、已验证基线出发，
独立提交全部 3 组 MatMul 与全部 8 组 Conv2D。历史分工分支和说明仍保留用于追溯，但不再是
最终交付逻辑。

- 完整基线分支：`final/full-operator-suite`
- 统一测试入口：`kuiloong-NN/test/software/app/operator_tasks/full_operator_suite.cpp`
- 公共参考计算、计时与逐元素校验：
  `kuiloong-NN/test/software/app/operator_tasks/operator_test_common.hpp`
- 2026-08-30 Docker 从零重建并完成一次全量指令级仿真；
- 11/11 个用例均为 `PASS`，全部 `mismatches=0`；
- UART 最终结果为 `OPERATOR_TASK_FINAL PASS`。

## 2. 完整任务清单

| 类别 | 输入/矩阵规模 | padding | stride | 期望输出 |
|---|---|---:|---:|---|
| MatMul | M=16, K=16, N=16 | - | - | 16×16 |
| MatMul | M=32, K=64, N=32 | - | - | 32×32 |
| MatMul | M=64, K=256, N=256 | - | - | 64×256 |
| Conv2D 对齐 | C=16, H=16, W=16 | 0 | 1 | 14×14 |
| Conv2D 对齐 | C=16, H=16, W=16 | 0 | 2 | 7×7 |
| Conv2D 对齐 | C=16, H=16, W=16 | 1 | 1 | 16×16 |
| Conv2D 对齐 | C=16, H=16, W=16 | 1 | 2 | 8×8 |
| Conv2D 非对齐 | C=16, H=16, W=10 | 0 | 1 | 14×8 |
| Conv2D 非对齐 | C=16, H=16, W=10 | 0 | 2 | 7×4 |
| Conv2D 非对齐 | C=16, H=16, W=10 | 1 | 1 | 16×10 |
| Conv2D 非对齐 | C=16, H=16, W=10 | 1 | 2 | 8×5 |

卷积均为 3×3、输入通道 16、输出通道 16；输入和权重为 INT8，bias 为 INT16，输出为 INT8。

## 3. 工具链架构与数据通路

```text
full_operator_suite.cpp
        |
        v
operator_test_common.hpp：确定性输入 + CPU 参考结果 + rdcycle + 比对
        |
        v
kuiloong-NN / ACENN：GEMM、Conv2D、padding、运行时与裸机链接
        |
        v
RISC-V 固件：firmware.txt + instruction.hex + memory.hex
        |
        v
kuiloong-sim：RISC-V CPU + SRAM + UART + VEU + SAU
        |
        v
gcc_backend.log：11 行结果 + OPERATOR_TASK_FINAL PASS
```

本任务使用手写 C++ 算子测试，因此不经过 `kuiloong-quant` 和 `kuiloong-mlir` 的模型前端；
它直接使用 `kuiloong-NN` 的 ACENN 接口生成 RISC-V 固件，再由 `kuiloong-sim` 执行。
完整架构、地址映射和指令位域另见 `项目架构_指令配置与完整Docker验收.md`。

## 4. RISC-V、VEU、SAU、DMA 与 msetins 配置

- 固件目标：`rv32imc_xcvnn_zicsr`，ABI 为 `ilp32`。
- RISC-V CPU 执行测试控制、参考计算、内存管理、计时和 UART 输出。
- VEU 宽度为 16，负责 padding、行重排等向量数据准备；本次配置保留 VEU 周期统计。
- SAU 为 16×16 阵列，GEMM 选择与此阵列宽度相符的 tiled 路径。
- 数据 SRAM 总线宽度为 128 bit，即每拍 16 个 INT8 元素。
- `msetins1` 配置模式、stride、位宽、转置和 cutbit；`msetins2` 配置 A/B/D 几何；
  `msetins3` 配置 A/B SRAM 地址；`msetins4` 配置启动、D/bias 地址、work/flow 模式与
  flow 次数。软件以 `mgetins4lsb` bit31 轮询 SAU busy。
- DMA 实现在 `kuiloong-NN/acenn/dma/dma.cpp`，提供 4 个通道、同步/异步传输和完成中断；
  本次手写算子固件的被测数据位于 SRAM 并由 ACENN/VEU/SAU 路径搬运，不直接调用外部
  slice 装载 DMA。该点可避免把“仓库具备 DMA”误写成“本测试依赖 DMA”。

## 5. MatMul 实现思路

矩阵语义为 `A[M,K] × B[K,N] -> D[M,N]`。测试使用确定性的 INT8 A 和稀疏 0/1 B，先在
RISC-V 端生成参考结果，再调用：

```cpp
Gemm_i8_unpadded_packedB(a, b, NULL, M, K, N, 0)
```

实现位于 `kuiloong-NN/acenn/matrix/gemm.hpp`。M、K、N 均按 16×16 SAU tile 分块，K 维
按 16 形成 flow 并累加。三组规定尺寸均为 16 的倍数。旧 `matmul.hpp` 的固定 8-lane 微块
路径与当前 16-lane SAU 配置组合时会持续 busy，因此完整基线统一采用当前可工作的 GEMM 路径。

## 6. Conv2D 实现思路、stride 与 padding

实现位于 `kuiloong-NN/acenn/matrix/conv2d.hpp`，权重布局为
`[input_channel][kernel_y][kernel_x][output_channel]`。每个输出通道只设置一个确定性非零
tap，参考路径按照 NCHW 逐输出计算，可检查通道、空间地址、padding 和 stride，同时避免
INT8 饱和掩盖地址错误。

输出尺寸统一使用标准公式：

```text
out = floor((input + 2 × padding - kernel) / stride) + 1
```

其中 kernel=3。已删除旧的 padding=0、stride=2 强制 8×8 特例，所以 W/H=16 时输出为
7×7。卷积高度按最多 8 行输出分 tile，输入 tile 高度为
`(tile_output_H - 1) × stride + 3`。

## 7. 对齐与非对齐处理

- W=16：每个 INT8 逻辑行正好占一个 128-bit 数据字，BUS 有效载荷为 16/16。
- W=10：逻辑行扩展为 16-byte 物理 pitch，尾部 6 byte 必须逐行补零，不能把下一行数据
  拼到当前行尾，BUS 有效载荷为 10/16（62.5%）。
- padding=1：除了物理行尾补零，还需在卷积逻辑边界生成一像素零 halo；两种零的语义不同。
- SAU 输出可能带物理 pitch，`PaddingCompactOutputPitch` 将其压紧为逻辑输出后再逐元素比较。

相关实现位于 `kuiloong-NN/acenn/matrix/padding.hpp`。针对非 16 倍数宽度，当前代码走显式
逐行清零的安全路径，修复了 W=10 场景的行尾污染。

## 8. Docker 环境和从零运行命令

实测宿主为 Docker Desktop 4.86.0，Docker Engine 29.7.2，Linux/amd64；容器镜像为
`npu_toolchain:latest`。容器内为 Linux 6.18.33.2 WSL2 内核、Python 3.10.9、
RISC-V GCC 14.1.0。

核心命令如下；一次固件构建和一次 Python 仿真即覆盖全部 11 个用例：

```bash
source /tools/env.sh
make -C kuiloong-sim clean
make -C kuiloong-sim build
make -C kuiloong-NN/test/software/app clean
make -C kuiloong-NN/test/software/app sim \
  TASK_SOURCE=operator_tasks/full_operator_suite.cpp
mkdir -p kuiloong-sim/firmware/gcc_backend kuiloong-sim/log
cp kuiloong-NN/test/software/app/build/{firmware.txt,instruction.hex,memory.hex} \
  kuiloong-sim/firmware/gcc_backend/
cd kuiloong-sim
python3 -B main_config.py --case gcc_backend
```

仿真器配置中 `trace_enabled=false`、`interactive=false`，因此默认不生成逐指令 trace，也不会
等待交互式 trap；UART 结果、逐算子周期和总周期仍完整保留。

## 9. 11 个用例实测结果

以下全部来自统一固件的同一次 Docker 指令级仿真，而不是五个历史分支结果的简单拼表。

| # | 算子 | 输入/规模 | p | s | 输出 | REF_CYCLES | SAU_CYCLES | mismatches | 结果 |
|---:|---|---|---:|---:|---|---:|---:|---:|---|
| 1 | MatMul | 16×16×16 | - | - | 16×16 | 12,210 | 52,982 | 0 | PASS |
| 2 | MatMul | 32×64×32 | - | - | 32×32 | 80,018 | 85,730 | 0 | PASS |
| 3 | MatMul | 64×256×256 | - | - | 64×256 | 3,090,450 | 475,912 | 0 | PASS |
| 4 | Conv2D | C16/H16/W16 | 0 | 1 | 14×14 | 149,746 | 90,578 | 0 | PASS |
| 5 | Conv2D | C16/H16/W16 | 0 | 2 | 7×7 | 39,090 | 56,742 | 0 | PASS |
| 6 | Conv2D | C16/H16/W16 | 1 | 1 | 16×16 | 190,706 | 42,758 | 0 | PASS |
| 7 | Conv2D | C16/H16/W16 | 1 | 2 | 8×8 | 49,254 | 64,748 | 0 | PASS |
| 8 | Conv2D | C16/H16/W10 | 0 | 1 | 14×8 | 87,922 | 221,356 | 0 | PASS |
| 9 | Conv2D | C16/H16/W10 | 0 | 2 | 7×4 | 23,634 | 213,742 | 0 | PASS |
| 10 | Conv2D | C16/H16/W10 | 1 | 1 | 16×10 | 120,986 | 242,722 | 0 | PASS |
| 11 | Conv2D | C16/H16/W10 | 1 | 2 | 8×5 | 31,878 | 236,180 | 0 | PASS |

统一结论：

```text
OPERATOR_TASK_FINAL PASS
```

整段仿真器统计为 VEU=7,776、SAU=48,687、CPU=8,589,170、Total=8,645,633 cycles。
`REF_CYCLES` 是 RISC-V 端参考结果生成路径的 `rdcycle` 差值；`SAU_CYCLES` 是从调用算子
到 SAU idle 的差值，包含必要的软件调度/数据准备。因此这两列用于本固件内复现和对比，
不应被解释为宿主机时间，也不应单独当作通用 CPU kernel 性能。

## 10. 已修复问题和排错方法

1. 非对齐 W=10 行尾未可靠清零：改为每逻辑行单独生成 16-byte pitch 并显式补零；
2. stride=2、padding=0 输出尺寸错误：恢复标准公式，16×16 输入得到 7×7；
3. 旧 8-lane MatMul 路径持续 busy：切换至匹配当前 16×16 SAU 的 tiled GEMM；
4. 仿真速度过慢：逐指令 trace 和交互 trap 默认关闭，CSR 回归日志降噪；
5. 仅判断返回指针不足以验收：所有用例均生成参考结果并逐元素统计 mismatch；
6. 链接日志中的 `attempt to open ... failed` 如果后续同一库出现 `succeeded`，只是搜索过程；
7. 排错必须同时检查：输出尺寸、首批 mismatch、最终 mismatch 数、UART 最终标记和进程退出码。

## 11. 文件与日志路径

### 11.1 最终代码

- 全量入口：`kuiloong-NN/test/software/app/operator_tasks/full_operator_suite.cpp`
- 公共测试逻辑：`kuiloong-NN/test/software/app/operator_tasks/operator_test_common.hpp`
- GEMM：`kuiloong-NN/acenn/matrix/gemm.hpp`
- Conv2D：`kuiloong-NN/acenn/matrix/conv2d.hpp`
- 非对齐/padding：`kuiloong-NN/acenn/matrix/padding.hpp`
- 指令封装：`kuiloong-NN/acenn/common/xcvnn.hpp`
- DMA：`kuiloong-NN/acenn/dma/dma.cpp`
- 仿真配置：`kuiloong-sim/config/config.py`

### 11.2 Docker 全量日志

- `test_results/full_suite/docker_version.log`
- `test_results/full_suite/environment.log`
- `test_results/full_suite/simulator_clean.log`
- `test_results/full_suite/simulator_build.log`
- `test_results/full_suite/app_clean.log`
- `test_results/full_suite/app_build.log`
- `test_results/full_suite/simulator_stdout.log`
- `test_results/full_suite/gcc_backend.log`
- `test_results/full_suite/README.md`

固件构建产物在 `kuiloong-NN/test/software/app/build/` 下生成。它们属于可重复生成的 ignored
构建产物，不直接提交；本次文件的尺寸和 SHA-256 已记录在 `test_results/full_suite/README.md`。

### 11.3 算子说明文档

- 本文：`完整算子实现与Docker验收报告.md`（最终依据）；
- `项目架构_指令配置与完整Docker验收.md`（详细架构/指令背景）；
- `成员1_MatMul算子说明.md`、`第一组_MatMul_Docker测试报告.md`；
- `成员2_对齐卷积P0说明.md`；
- `成员3_对齐卷积P1说明.md`；
- `成员4_非对齐卷积P0说明.md`；
- `成员5_非对齐卷积P1说明.md`；
- `五人算子分工总表.md`（旧分工方案，仅保留历史记录）。
- `五人算子分工与验收总表.docx`（用户维护的旧方案文档；本次未修改、未覆盖）。

## 12. 五人如何独立提交

从本报告对应的已验证提交建立下列五个分支：

- `final/member1-full`
- `final/member2-full`
- `final/member3-full`
- `final/member4-full`
- `final/member5-full`

五个分支均指向完全相同的已验证完整基线，每个分支都包含全部 11 用例、统一入口、完整实现、
说明文档和 Docker 日志。成员提交前应在自己的 full 分支上填写真实姓名或增加个人总结，但不得
删除任何用例或退回旧的局部入口。若需向 `ZLY20030422/NPU_toolchain` 推送，使用拥有写权限的
GitHub 账号，或先 fork 后提 PR；不要在聊天、文档或 Git remote URL 中提供密码、Token 或私钥。
