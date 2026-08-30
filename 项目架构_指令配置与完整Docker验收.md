# Kuiloong 项目架构、指令配置与完整 Docker 验收

> **状态说明：本文中的工具链架构和指令说明继续有效；按成员拆分的表格属于旧方案。**
> 最终要求为五位成员各自提交完整 11 用例，统一入口、最新全量实测周期和最终分支以
> `完整算子实现与Docker验收报告.md` 为准。

## 1. 交付结论

图片要求的算子范围已经全部实现并在 Docker 中完成真实固件仿真：

- MatMul：`16×16×16`、`32×64×32`、`64×256×256`；
- 对齐 Conv2D：输入 `C=16,H=16,W=16`，覆盖 p0s1、p0s2、p1s1、p1s2；
- 非对齐 Conv2D：输入 `C=16,H=16,W=10`，覆盖 p0s1、p0s2、p1s1、p1s2；
- 11 个用例全部 `PASS`，每组均为 `mismatches=0`；
- 每个成员分支都包含独立算子入口、根目录实现说明和 Docker 原始日志。

这里的 p0s1 表示 `padding=0,stride=1`，其余组合类推。卷积核均为 3×3，输入/权重/
输出均为 INT8，bias 为 INT16。

## 2. 工具链总体架构

仓库的端到端关系如下：

```text
模型或手写算子测试
        |
        v
kuiloong-quant                 模型转换、量化、切片
        |
        | ONNX slice + TOML
        v
kuiloong-mlir                  KuiLoong DSL/MLIR -> LLVM IR -> RISC-V .o
        |
        | .o + main.cpp/main_graph.cpp + linker script
        v
kuiloong-NN / ACENN            算子实现、运行时、链接和固件生成
        |
        | firmware.txt + instruction.hex + memory.hex
        v
kuiloong-sim                   RISC-V CPU + SRAM + UART + VEU + SAU 仿真
        |
        v
gcc_backend.log + CPU/VEU/SAU/Total 周期 + PASS/FAIL
```

本次是手写算子测试，因此不需要执行模型的 quant 和 MLIR 前端；测试直接从
`kuiloong-NN/test/software/app` 进入 ACENN 编译与固件生成，再交给 `kuiloong-sim`。

### 2.1 四个核心子项目

| 模块 | 作用 | 本任务中的关系 |
|---|---|---|
| `kuiloong-quant` | 模型转换、INT8 量化和按内存约束切片 | 本次手写算子不经过该阶段 |
| `kuiloong-mlir` | ONNX slice 到 DSL、MLIR、LLVM IR 和 RISC-V 目标文件 | 本次由手写 C++ 测试替代模型前端 |
| `kuiloong-NN` | ACENN 算子库、裸机运行时、链接和固件生成 | MatMul/Conv2D 的实际实现与测试入口 |
| `kuiloong-sim` | CPU、SRAM、UART、VEU、SAU 的系统级 Python 仿真 | 执行生成固件并统计结果/周期 |

## 3. 仿真器与数据通路

### 3.1 地址和设备

当前 `SimulatorConfig` 使用：

| 项目 | 配置 |
|---|---|
| 指令 SRAM 基地址 | `0x00000000` |
| 数据 SRAM 基地址 | `0x20000000` |
| UART 基地址 | `0x40000000` |
| VEU CSR 区域 | `0x100` 段 |
| SAU CSR 区域 | `0x200` 段 |
| VEU 宽度 | 16 |
| SAU 阵列宽度 | 16×16 |
| 数据 SRAM 字宽 | 128 bit，即 16 byte |

RISC-V CPU 从指令 SRAM 取指。普通 load/store 通过外设总线访问数据 SRAM或 UART；VEU/SAU
自定义指令转成 CSR 总线事务。Python 主循环读取 CSR、驱动对应计算单元从 SRAM burst 取数、
执行 flow、写回 SRAM，随后 CPU 继续运行。固件中的 `printf_` 经 UART 输出到
`kuiloong-sim/log/gcc_backend.log`。

### 3.2 仿真循环

```text
instruction.hex -> RISC-V Spirit CPU
                         |
        +----------------+----------------+
        |                                 |
  普通内存/UART访问                  自定义 CSR 指令
        |                                 |
  SRAM / gcc_backend.log          0x100 VEU / 0x200 SAU
                                          |
                                  burst读取 A/B/bias
                                          |
                                  16×16 flow 计算
                                          |
                                  饱和/截位/转置/累加
                                          |
                                      写回 SRAM
```

本次回归关闭逐指令 trace 和交互式 trap，但 UART 结果和周期统计保持开启。这样不会改变算子
结果，同时避免每条指令反复打开 trace 文件造成的大量额外时间。

## 4. SAU 指令配置

软件通过 `kuiloong-NN/acenn/common/xcvnn.hpp` 中的内建指令封装发射
`msetins1`、`msetins2`、`msetins3`、`msetins4`，并通过 `mgetins4lsb` 的 bit31 判断
SAU busy 状态。

### 4.1 四组指令字的用途

| 指令 | 低位参数 | 高位参数 | 主要内容 |
|---|---|---|---|
| `msetins1` | `ins1` | `ins2` | 算子模式、stride、位宽、转置、cutbit |
| `msetins2` | `ins3` | `ins4` | A/B/D 的 x、channel、输出行等几何信息 |
| `msetins3` | `ins5` | `ins6` | B 地址和 A 地址（SRAM 低 20 bit） |
| `msetins4` | `ins7` | `ins8` | 启动、D 地址、bias 地址、work/flow 模式和 flow 次数 |

当前算子代码的关键位域如下：

```text
ins1: register_mode[1:0], conv_kernel[3:2], stride_mode[4], shift_mode[5]
ins2: transpose_mode[1:0], cutbit[6:2], last_ins_flag[7]

ins3: B_x[6:0], A_x[14:8], D_x[22:16]
ins4: B_ch[7:0], A_ch[15:8], D_ch[23:16]

ins5: B_address[19:0]
ins6: A_address[19:0]

ins7: start[0], id[8:1], D_address[28:9]
ins8: bias_address[19:0], work_mode[21:20],
      flow_mode[23:22], flow_loop_times[29:24]
```

### 4.2 本次 MatMul 配置

MatMul 使用 `transpose_mode=1`、`conv_kernel=0`、`stride_mode=0`、`shift_mode=0`、
`register_mode=0`、`flow_mode=0`。每个 SAU tile 为 16×16；K 维按 16 切成 flow，
`flow_loop_times=ceil(K/16)`，flow 间累加，最后加 bias、按 cutbit 右移并饱和到 INT8。

### 4.3 本次标准卷积配置

3×3 Conv 使用 `transpose_mode=0`、`conv_kernel=3`、`register_mode=0`、
`stride_mode=stride-1`。stride=1 时每个输入通道块按 16 个通道推进；stride=2 时按 8 个
通道推进并调整 A 的行/列地址步长。中间通道块使用累加模式，尾块使用带 bias 的完成模式。

## 5. MatMul 实现和数据通路

### 5.1 接口和布局

测试计算 `A[M,K] × B[K,N] -> D[M,N]`，调用：

```cpp
Gemm_i8_unpadded_packedB(a, b, NULL, M, K, N, 0)
```

当前分支使用 ACENN 的 16×16 tiled GEMM。A、B、D 均按逻辑行主序理解；B 的 packed ABI
是 `[Kpad,Npad]`。本次三个尺寸本身均为 16 的倍数，因此不需要额外 K/N 尾块补齐，但仍
走同一通用 tile 路径。

### 5.2 执行过程

1. 按 16 行切分 A，按 16 列切分 B；
2. 为当前 tile 配置 A/B/D 地址和 `flow_loop_times=K/16`；
3. 发射 `msetins1~4`，SAU 逐 flow 读取 A/B 并在阵列内累加；
4. 等待 `mgetins4lsb` busy 位清零；
5. 将 16×16 tile 拷贝到逻辑输出；
6. 与稀疏参考实现逐元素比较。

未使用旧 `matmul.hpp` 固定 8 路微块路径，因为它与当前 16×16 SAU 配置组合时可能持续
busy。当前 `gemm.hpp` 路径和硬件宽度一致。

## 6. Conv2D 实现和数据通路

### 6.1 数据布局

- 输入：NCHW 单 batch，测试接口传入 `C,H,W`；
- 权重：`[input_channel][kernel_y][kernel_x][output_channel]`；
- 输出：按输出通道优先的 `O×OH×OW` 紧凑布局；
- 输出尺寸：`floor((input + 2*padding - 3)/stride) + 1`。

每个输出通道仅设置一个非零权重，能检查通道选择、空间地址、padding 和 stride，同时避免
INT8 饱和掩盖布局错误。

### 6.2 高度 tile 和 halo

`Conv2dTo` 默认每次处理最多 8 行输出：

```text
tile_input_H = (tile_output_H - 1) * stride + 3
```

`PaddingTile` 将当前高度 tile 搬到 SAU 输入缓冲区；padding=1 时四周生成逻辑零 halo。
SAU 完成当前 tile 后写入带物理 pitch 的输出缓冲区，最后由
`PaddingCompactOutputPitch` 恢复逻辑输出。

### 6.3 对齐与非对齐

对齐测试 `W=16`，一个 INT8 输入行正好占满 128-bit 数据字，总线有效载荷为 16/16。

非对齐测试按图片的 `CWH=16×10×16` 解释为 NCHW 的 `C=16,H=16,W=10`。每个逻辑行只有
10 byte，物理 pitch 扩展到 16 byte，尾部 6 byte 必须独立补零，不能让下一逻辑行的数据
跨行进入卷积窗口；其有效载荷为 10/16=62.5%。

实现过程中实际修复了两处问题：

1. 删除 p0s2 被特殊计算为 8×8 的旧分支，恢复标准 3×3 公式，16×16 输入输出 7×7；
2. 对 W 不是 16 倍数的输入增加逐行显式清零，修复非对齐行尾污染。

## 7. 历史分支 Docker 验收结果（拆分运行）

| 人员 | 任务 | 配置 | 输出 | REF_CYCLES | SAU_CYCLES | 结果 |
|---|---|---|---|---:|---:|---|
| 成员1 | MatMul | 16×16×16 | 16×16 | 12,210 | 52,982 | PASS |
| 成员1 | MatMul | 32×64×32 | 32×32 | 80,018 | 85,730 | PASS |
| 成员1 | MatMul | 64×256×256 | 64×256 | 3,090,450 | 475,912 | PASS |
| 成员2 | 对齐 Conv | p0s1 | 14×14 | 129,974 | 90,578 | PASS |
| 成员2 | 对齐 Conv | p0s2 | 7×7 | 33,878 | 56,742 | PASS |
| 成员3 | 对齐 Conv | p1s1 | 16×16 | 182,682 | 42,760 | PASS |
| 成员3 | 对齐 Conv | p1s2 | 8×8 | 47,278 | 64,750 | PASS |
| 成员4 | 非对齐 Conv | p0s1 | 14×8 | 83,828 | 221,356 | PASS |
| 成员4 | 非对齐 Conv | p0s2 | 7×4 | 22,452 | 213,742 | PASS |
| 成员5 | 非对齐 Conv | p1s1 | 16×10 | 125,672 | 242,724 | PASS |
| 成员5 | 非对齐 Conv | p1s2 | 8×5 | 32,976 | 236,182 | PASS |

所有行均为 `mismatches=0`。`REF_CYCLES` 是为了生成黄金结果而执行的参考路径周期，不是
优化 CPU kernel 性能，因此主要用于复现和正确性对照。不同输出尺寸之间也不应只用总周期
直接判断算子效率。

## 8. 历史五人局部分支和文件路径

| 人员 | 分支 | 算子入口 | 根目录说明 |
|---|---|---|---|
| 成员1 | `codex/member1-matmul` | `kuiloong-NN/test/software/app/operator_tasks/member1_matmul.cpp` | `成员1_MatMul算子说明.md`、`第一组_MatMul_Docker测试报告.md` |
| 成员2 | `codex/member2-conv-aligned-p0` | `kuiloong-NN/test/software/app/operator_tasks/member2_conv_aligned_p0.cpp` | `成员2_对齐卷积P0说明.md` |
| 成员3 | `codex/member3-conv-aligned-p1` | `kuiloong-NN/test/software/app/operator_tasks/member3_conv_aligned_p1.cpp` | `成员3_对齐卷积P1说明.md` |
| 成员4 | `codex/member4-conv-unaligned-p0` | `kuiloong-NN/test/software/app/operator_tasks/member4_conv_unaligned_p0.cpp` | `成员4_非对齐卷积P0说明.md` |
| 成员5 | `codex/member5-conv-unaligned-p1` | `kuiloong-NN/test/software/app/operator_tasks/member5_conv_unaligned_p1.cpp` | `成员5_非对齐卷积P1说明.md`、`五人算子分工总表.md` |

各分支原始日志位于 `test_results/memberN/`，包含：

- `simulator_build.log`：SWIG 仿真器模块构建；
- `app_clean.log`：固件清理；
- `app_build.log`：交叉编译、链接和 hex 生成；
- `simulator_stdout.log`：仿真器总周期；
- `gcc_backend.log`：算子结果、逐元素验收和最终 PASS。

## 9. Docker 复现命令模板

在仓库根目录挂载到容器 `/workdir/gitee_toolchain` 后执行：

```bash
source /tools/env.sh
make -C kuiloong-sim build
make -C kuiloong-NN/test/software/app clean
make -C kuiloong-NN/test/software/app sim \
  TASK_SOURCE=operator_tasks/<成员算子文件>.cpp
mkdir -p kuiloong-sim/firmware/gcc_backend kuiloong-sim/log
cp kuiloong-NN/test/software/app/build/{firmware.txt,instruction.hex,memory.hex} \
  kuiloong-sim/firmware/gcc_backend/
cd kuiloong-sim
python3 -B main_config.py --case gcc_backend
```

验收必须同时满足：Docker/make 退出码为 0、每个结果行显示 PASS、`mismatches=0`，并以
`OPERATOR_TASK_FINAL PASS` 结束。

## 10. 常见错误判定

1. `dockerDesktopLinuxEngine` 管道不存在：Docker Desktop Linux Engine 未启动；
2. `attempt to open ... failed` 后又出现 `succeeded`：链接器搜索过程，不是最终失败；
3. SWIG 的 `string constant to char*` 或 UART `%c`：现有源码 warning，不阻止本次测试；
4. 仿真器持续 busy：检查 SAU 宽度是否为 16，并确认调用当前 tiled GEMM；
5. 非对齐卷积仅行尾错误：检查输入 pitch 每行是否单独补零、输出是否 compact；
6. p0s2 输出错位：确认使用标准输出尺寸公式而非旧的 8×8 特殊分支；
7. 只看到函数返回但没有 PASS：不能验收，必须读取 UART 日志并逐元素比较。

## 11. 阅读入口

- 工具链架构：`doc/toolchain.md`；
- ACENN 开发入口：`kuiloong-NN/readme.md`；
- SAU 算子配置：`kuiloong-NN/sau_ins.md`；
- 自定义指令封装：`kuiloong-NN/acenn/common/xcvnn.hpp`；
- SAU 指令编码识别：`kuiloong-sim/src/Spirit/Instructions.hpp`；
- 仿真主循环：`kuiloong-sim/main_config.py`；
- 仿真参数：`kuiloong-sim/config/config.py`；
- MatMul 实现：`kuiloong-NN/acenn/matrix/gemm.hpp`；
- Conv2D 实现：`kuiloong-NN/acenn/matrix/conv2d.hpp`；
- 非对齐处理：`kuiloong-NN/acenn/matrix/padding.hpp`。

