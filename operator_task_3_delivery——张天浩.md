# 第三题：MatMul 与 Conv 算子实现和仿真验收

## 1. 任务范围与结论

本次任务对应计划图片中的第三项：编写一个矩阵乘算子和一个卷积算子，并覆盖指定的对齐、非对齐尺寸。

这里的“11 个算子”实际是两类算子的 11 个验收配置：

- MatMul：`16×16×16`、`32×64×32`、`64×256×256`。
- 3×3 Conv 对齐输入：`padding/stride = (0,1)、(0,2)、(1,1)、(1,2)`。
- 3×3 Conv 非对齐输入：逻辑宽度 `10`、物理 pitch `16`，同样覆盖上述四组 padding/stride。

截至本报告，11 个正式用例均已在 Python 行为级仿真器中运行，逐元素比较 `mismatch=0`，完成了第三题的功能验证闭环。

## 2. 对图片中两个补充要求的落实

### 2.1 记录运行结果并选择计算路径

每个正式用例均记录了 CPU、VEU、SAU、Total 周期、检查元素数量、tile/flow 数量和内存证据。MatMul 和 Conv 的主计算选择 SAU：

- MatMul 是点积密集型计算，直接映射到 16×16 PE 脉动阵列。
- Conv 先在软件侧执行 Im2Col，将每个卷积窗口变成矩阵 A 的一行，将卷积核变成矩阵 B 的列，再复用 SAU MatMul 数据通路。
- CPU 负责数据准备、任务配置和参考结果校验；正式 SAU 用例没有使用 VEU，因此 VEU 周期为 `0` 是预期现象。

这种路径避免把 CPU 当作最终计算单元，也避免用 VEU 承担不适合的二维点积工作。本文没有把 CPU/VEU/SAU 周期直接换算成真实芯片加速比，因为 CPU 周期包含了测试程序的参考计算和校验时间；若后续需要公平比较，应使用相同输入、独立的纯 CPU baseline，并排除校验阶段。

### 2.2 非对齐尺寸处理

非对齐用例严格区分：

```text
逻辑输入：C=16，H=16，W=10
物理存储：C=16，H=16，pitch=16
```

每个物理行的 `0..9` 是有效输入，`10..15` 填入非零 guard 数据。Im2Col 的边界判断只允许访问逻辑列 `0..9`；如果卷积窗口越过逻辑边界则填零，不能读取 guard。这样 `mismatch=0` 才能证明逻辑宽度和物理行跨度处理正确，而不是把紧凑的宽度 10 数据误当成 pitch=16。

## 3. 从代码到仿真的数据通路

```text
tests/<case>/main.cpp
        ↓ RISC-V GCC + linker script
firmware.elf / firmware.bin
        ↓ make_hex_pipeline.py
instruction.hex、globala.hex、globalb.hex、flash.hex
        ↓ run_pp.sh
Spirit_Emulator 解码 CPU 指令和 CSR 写入
        ↓
SAU 读取 SRAM 中的 A/B/bias，执行 16×16 tile
        ↓
输出写回 SRAM，C++ 测试程序逐元素比较并通过 UART 打印 PASS
```

Python 仿真器是行为级硬件模型，不是 RTL。主要位置为：

- `kuiloong-sim/main_config_pp.py`：加载固件并运行整机仿真。
- `kuiloong-sim/src/Spirit/Spirit_Emulator.py`：CPU/指令执行和外设访问。
- `kuiloong-sim/src/SAU/SAU.py`：SAU CSR、数据读取、脉动阵列计算和周期模型。
- `kuiloong-sim/src/VEU/VEU.py`：向量单元行为模型。
- `kuiloong-sim/src/SRAM/SRAM.py`、`src/FLASH/FLASH.py`、`src/DMA/DMA.py`：存储和搬运模型。
- `kuiloong-NN/sau_ins.md`：SAU 指令字段和数据准备说明。

SAU 配置的概念对应关系如下：`INS1` 描述工作模式、卷积核/stride、移位和裁剪；`INS2` 描述 A/B/D 的通道步长和 x 步长；`INS3` 提供 A/B 基地址；`INS4` 提供 bias/C 地址、work mode、flow mode、flow 次数和启动控制。实际位域以 `sau_ins.md`、`gemm.hpp` 和 `SAU.py` 为准。

## 4. 实现文件位置

### 4.1 正式验收用例

所有正式用例位于：

```text
kuiloong-NN/test/software/lkssfull/tests/
```

每个目录包含 `main.cpp` 和 `model_inference.lds`：

| 类别 | 用例目录 |
| --- | --- |
| MatMul 16×16×16 | `9_sau_matmul16_layout/` |
| MatMul 32×64×32 | `14_matmul_32x64x32/` |
| MatMul 64×256×256 | `15_matmul_64x256x256/` |
| 对齐 Conv p0s1 | `16_conv_aligned_p0s1/` |
| 对齐 Conv p0s2 | `17_conv_aligned_p0s2/` |
| 对齐 Conv p1s1 | `18_conv_aligned_p1s1/` |
| 对齐 Conv p1s2 | `19_conv_aligned_p1s2/` |
| 非对齐 Conv p0s1 | `20_conv_unaligned_p0s1/` |
| 非对齐 Conv p0s2 | `21_conv_unaligned_p0s2/` |
| 非对齐 Conv p1s1 | `22_conv_unaligned_p1s1/` |
| 非对齐 Conv p1s2 | `23_conv_unaligned_p1s2/` |

`8_sau_matmul16`、`10_sau_matmul_multitile`、`11_sau_matmul_multitile_multiflow`、`12_conv_im2col_aligned` 和 `13_conv_im2col_multichannel` 是开发过程中的探索/回归用例；正式表使用上表中的最终版本。

### 4.2 算子库和共享测试框架

- `kuiloong-NN/acenn/matrix/gemm.hpp`：`Gemm_i8`、`Gemm_i8_unpadded` 及分块 MatMul 实现。
- `kuiloong-NN/acenn/matrix/conv2d.hpp`：`Conv2d_im2col` 实现，负责二维卷积的 padding、Im2Col 和 GEMM 调度。
- `kuiloong-NN/acenn/wrapper/npu_wapper_if.cpp`：对外 C 接口以及新增的 `Kui_Gemm_i8_Tile` 单 tile SAU 接口。
- `kuiloong-NN/acenn/wrapper/conv_specialized.cpp`：卷积 wrapper 的专用入口。
- `kuiloong-NN/test/software/lkssfull/tests/conv_streamed_formal.hpp`：18~23 用例共用的流式 Im2Col 框架，包含 pitch、guard、padding、尾 tile、逐元素参考比较和静态缓冲统计。

## 5. 算法和数据布局

### 5.1 MatMul

SAU 的物理计算单元为 16×16。大矩阵按 M/N 方向切成 16×16 tile，K 方向每 16 个元素形成一个 flow：

- `32×64×32`：4 个输出 tile，4 个 flow。
- `64×256×256`：4 个 row tile、16 个 column tile，共 64 个输出 tile，16 个 flow。

测试使用有符号 int8 输入和 int16 bias，结果按 int8 饱和。`Gemm_i8_unpadded` 使用逻辑的 B 矩阵布局；流式用例通过 `Kui_Gemm_i8_Tile` 每次提交一个 A/B tile，避免把完整 `64×256` B 矩阵放入单个物理 SRAM bank。

### 5.2 Conv 的 Im2Col

对 3×3、16 输入通道的卷积：

```text
K = 16 × 3 × 3 = 144
M = 输出空间位置数（按 16 对齐后分 tile）
N = 输出通道数，本报告为 16
```

每个输出位置的 3×3×16 感受野展开为 A 的一行，卷积核按输入深度和输出通道排列为 B。流式框架一次准备最多 16 个空间位置，调用一次 SAU tile，再将结果写入对应输出位置。输出尺寸使用：

```text
OH = floor((H + 2*padding - kernel_H) / stride) + 1
OW = floor((W + 2*padding - kernel_W) / stride) + 1
```

## 6. 11 个正式用例结果

周期来自对应仿真终端输出；`VEU=0` 是这些 SAU 主路径用例的预期值。动态峰值来自 `ff_malloc/ff_free` 日志；流式用例使用源码计算的静态缓冲字节数。`17` 的动态值是根据其分配路径整理的估算值，原次运行没有产生可用的 malloc 记录。

| 用例 | 输出形状 | 检查数 | tile / flow | CPU | VEU | SAU | Total | 内存证据 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `9_sau_matmul16_layout` | 16×16 | 256 | 1 / 1 | 137386 | 0 | 55 | 137441 | 动态 768 B |
| `14_matmul_32x64x32` | 32×32 | 1024 | 4 / 4 | 371660 | 0 | 472 | 372132 | 动态 7456 B |
| `15_matmul_64x256x256` | 64×256 | 16384 | 64 / 16 | 3075414 | 0 | 23680 | 3099094 | 静态 22816 B |
| `16_conv_aligned_p0s1` | 16×14×14 | 3136 | 13 / 9 | 2633884 | 0 | 2899 | 2636783 | 动态 45728 B |
| `17_conv_aligned_p0s2` | 16×7×7 | 784 | 4 / 9 | 812034 | 0 | 892 | 812926 | 约 20096 B* |
| `18_conv_aligned_p1s1` | 16×16×16 | 4096 | 16 / 9 | 4112402 | 0 | 3568 | 4115970 | 静态 8992 B |
| `19_conv_aligned_p1s2` | 16×8×8 | 1024 | 4 / 9 | 1098054 | 0 | 892 | 1098946 | 静态 8992 B |
| `20_conv_unaligned_p0s1` | 16×14×8 | 1792 | 7 / 9 | 1828672 | 0 | 1561 | 1830233 | 静态 8992 B |
| `21_conv_unaligned_p0s2` | 16×7×4 | 448 | 2 / 9 | 566930 | 0 | 446 | 567376 | 静态 8992 B |
| `22_conv_unaligned_p1s1` | 16×16×10 | 2560 | 10 / 9 | 2647368 | 0 | 2230 | 2649598 | 静态 8992 B |
| `23_conv_unaligned_p1s2` | 16×8×5 | 640 | 3 / 9 | 755226 | 0 | 669 | 755895 | 静态 8992 B |

\* `17` 的数值用于记录分配路径，不把“没有 malloc 日志”误判成总内存为零。

所有对应日志均位于：

```text
kuiloong-sim/log/<case>/gcc_backend.log
kuiloong-sim/log/<case>/main.log
kuiloong-sim/log/<case>/seq_0.csv
```

每个 `gcc_backend.log` 均包含相应的 `PASS` 行和 `mismatch=0`。例如最后一项：

```text
CONV_UNALIGNED_P1S2 PASS: mismatch=0 checked=640 flows=9 spatial_tiles=3 buffer_bytes=8992 samples=[5,3,-3]
```

## 7. 仿真耗时问题及处理

一次 `17_conv_aligned_p0s2` 运行曾出现：

```text
real 42m50.142s
user 1m26.702s
sys  1m24.444s
```

这不是周期模型突然变慢，而是仿真器在 `spiritverbose=False` 时仍对每条 CPU 指令打开/关闭空的 `trace.log`。项目位于 Windows bind mount 时，频繁文件操作的墙钟开销非常大，而 `user/sys` CPU 时间仍只有几分钟。

现已在 `kuiloong-sim/main_config_pp.py` 中修复：关闭 trace 时完全不打开文件，开启 trace 时只打开一次并复用。修复后观测到：

- `18_conv_aligned_p1s1`：`19.175s`。
- `20_conv_unaligned_p0s1`：`14.284s`。
- `21_conv_unaligned_p0s2`：`10.600s`。
- `22_conv_unaligned_p1s1`：`17.236s`。
- `23_conv_unaligned_p1s2`：`9.261s`。

因此交付时应同时记录仿真器周期和墙钟时间，并说明墙钟时间受 Docker、Windows 挂载、日志开关和宿主机负载影响，不能替代 SAU 周期指标。

## 8. 复现方法

在已配置好的 Docker 容器中，每个用例独立构建、独立启动仿真进程：

```bash
cd /workspace/kuiloong-NN/test/software/lkssfull
bash my_testcase.sh lkssfull <case_name>

cd /workspace
bash scripts/sim/run_pp.sh case <case_name>

cat /workspace/kuiloong-sim/log/<case_name>/gcc_backend.log
```

例如：

```bash
bash my_testcase.sh lkssfull 23_conv_unaligned_p1s2
bash scripts/sim/run_pp.sh case 23_conv_unaligned_p1s2
```

采用“一案例一构建、一案例一仿真进程”是有意的验证设计，可以避免裸机 allocator、SAU 状态或 SRAM 内容在连续案例之间残留。它不影响单个用例的功能结论，但连续多算子调度仍是后续稳定性研究项。

## 9. 交付状态和限制

已完成：

- MatMul 三种指定尺寸，`3/3 PASS`。
- 对齐 Conv 四种配置，`4/4 PASS`。
- 非对齐 Conv 四种配置，`4/4 PASS`。
- 所有正式用例逐元素 `mismatch=0`。
- SAU 周期、CPU/VEU/Total 周期和内存证据已整理。
- Python 仿真架构、SAU 字段、Im2Col 数据通路和 pitch 处理已说明。

本报告没有声称以下内容已经完成：

- 真实芯片或 FPGA 上的最终性能。
- 排除参考计算后的 CPU/SAU 加速比。
- Direct-Conv 数据流优化。
- 多算子连续调度的状态隔离和多单元并行优化。
- 随机数据、极值溢出和所有数据布局的完整覆盖。

因此，本交付的准确结论是：在当前容器和 Python 行为级仿真器中，指定 MatMul/Conv 尺寸的 SAU 功能基线已经完成并可复现；下一阶段才是公平性能比较、连续调度和数据流优化。
