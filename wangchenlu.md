# GEMM 与 Conv2d 算子实现及验证报告

## 1. 任务目标

本次任务基于 Kuiloong NPU 工具链完成以下工作：

1. 实现并验证 GEMM 算子，覆盖 `16×16×16`、`32×64×32`、`64×256×256` 三种规模。
2. 实现并验证 3×3 Conv2d 算子，覆盖 `padding=0/1`、`stride=1/2` 四种组合。
3. Conv2d 同时支持对齐尺寸和非对齐尺寸。
4. 使用 Python 仿真器运行测试，记录 PASS/FAIL、结果不匹配数和 VEU/SAU/CPU 拍数。

## 2. 运行环境

- 主机系统：Windows
- 运行环境：Docker Desktop
- Docker 镜像：`npu_toolchain.tar`
- 容器名称：`npu_toolchain_work`
- 工具链目录：`/workdir/gitee_toolchain`
- 测试入口：`kuiloong-NN/test/software/lkssfull/tests/7_sau/main.cpp`
- Python 仿真器：`kuiloong-sim/main_config_pp.py`

## 3. 架构、指令配置与数据通路理解

### 3.1 Python 仿真架构

工程的 Python 仿真器以 CPU 为控制核心，并连接 VEU、SAU、DMA、FLASH 和 SRAM 等模块。固件中的指令由 CPU 仿真模型执行；遇到扩展单元配置及启动指令时，将任务下发给对应单元。各单元完成工作后更新状态，CPU 通过等待接口保证数据依赖正确。

主要数据通路可以概括为：

```text
FLASH/输入数据 → SRAM → CPU 配置地址与参数
                         ├→ VEU：搬运、补零、向量数据整理
                         └→ SAU：矩阵乘加或卷积乘加
                                  ↓
                              SRAM 输出
                                  ↓
                         CPU 参考结果比较
```

仿真结束后，工程分别输出 `VEU running time`、`SAU running time`、`CPU running time` 和总拍数。同时，测试代码使用 `rdcycle` 单独记录 CPU 参考计算区间和 SAU 算子调用区间，在 `gcc_backend.log` 中输出 `REF_CYCLES`、`SAU_CYCLES` 以及结果检查信息。

### 3.2 算子指令配置

GEMM 和 Conv2d 的 SAU 计算均通过多组配置寄存器完成，配置内容主要包括：

- 工作模式：矩阵乘或卷积；
- 输入、权重、偏置和输出地址；
- 输入/输出在 X、CH 等方向的分块尺寸；
- stride、3×3 卷积核和截位参数；
- 输入通道方向的流模式、累加次数和最后一块的尾部长度；
- 启动标志以及运算完成等待。

配置完成后启动 SAU。大尺寸 GEMM 由软件循环多次配置 tile；Conv2d 则按输出通道块、输出高度、输出宽度块和输入通道块组织数据流。

### 3.3 本次交付文件路径

| 内容 | 仓库内路径 |
|---|---|
| GEMM 核心实现 | `kuiloong-NN/acenn/matrix/gemm.hpp` |
| Conv2d 核心实现 | `kuiloong-NN/acenn/matrix/conv2d.hpp` |
| 对齐、Padding 和非对齐数据处理 | `kuiloong-NN/acenn/matrix/padding.hpp` |
| 统一测试入口、CPU 参考结果及 PASS/FAIL | `kuiloong-NN/test/software/app/operator_tasks/full_operator_suite.cpp` |
| 统一入口构建配置 | `kuiloong-NN/test/software/app/Makefile` |
| 本说明文档 | `wangchenlu.md` |

## 4. GEMM 实现方法

GEMM 计算形式为：

```text
C[M,N] = A[M,K] × B[K,N]
```

硬件基础计算单元一次处理 16 个元素，因此实现中将较大矩阵拆分成硬件支持的小块：

- M、N 方向按照 16 对齐分块；
- K 方向按照硬件流模式分段累加；
- 不足 16 的尾块先补零；
- 每个输出块计算结束后写回逻辑矩阵；
- 使用 CPU 参考计算逐元素比对 NPU 输出。

### GEMM 验证结果

| M | K | N | 结果 | 不匹配数 | SAU 拍数 |
|---:|---:|---:|---|---:|---:|
| 16 | 16 | 16 | PASS | 0 | 55 |
| 32 | 64 | 32 | PASS | 0 | 472 |
| 64 | 256 | 256 | PASS | 0 | 23680 |

其中 `64×256×256` 被拆分为 64 个计算 tile，日志显示 `GEMM tile count: 64 / 64`，最终 `mismatch count: 0 / 16384`。

## 5. Conv2d 实现方法

测试卷积参数如下：

- 输入通道数：16
- 输出通道数：16
- 卷积核：3×3
- 权重：全部设为 1
- 偏置：0
- 输入：全部设为 1

输出尺寸通常按照下式计算：

```text
out = (in + 2 × padding - kernel) / stride + 1
```

对于本架构的 `kernel=3、padding=0、stride=2` 模式，按照硬件规则使用向上取整输出尺寸，并将超出输入边界的位置视为 0。

实现流程：

1. 根据输出宽度计算硬件输出 pitch，并补齐到 16 的整数倍。
2. 根据卷积核、stride 和输出 pitch 计算安全的输入 pitch。
3. 将输入按高度分 tile，给每个 tile 补齐边界和 halo。
4. SAU 按输出通道块、输出行、输出宽度块和输入通道块依次计算。
5. 将带 pitch 的硬件输出压缩回连续的逻辑输出。
6. CPU 根据有效卷积核点数生成参考结果并逐元素比较。

## 6. 对齐尺寸验证

对齐测试输入为 `C×H×W = 16×16×16`。

| padding | stride | 输出尺寸 | 不匹配数 | 结果 | VEU 拍数 | SAU 拍数 | CPU 拍数 |
|---:|---:|---|---:|---|---:|---:|---:|
| 0 | 1 | 16×14×14 | 0 / 3136 | PASS | 1296 | 3472 | 219620 |
| 0 | 2 | 16×8×8 | 0 / 1024 | PASS | 1368 | 2560 | 330230 |
| 1 | 1 | 16×16×16 | 0 / 4096 | PASS | 2880 | 3968 | 266406 |
| 1 | 2 | 16×8×8 | 0 / 1024 | PASS | 2520 | 2560 | 195574 |

## 7. 非对齐尺寸验证

非对齐测试输入为 `C×H×W = 16×10×16`。高度 10 不是架构一次处理的 16 个元素的整数倍，用于验证分块、补零和边界处理。

| padding | stride | 输出尺寸 | 不匹配数 | 结果 | VEU 拍数 | SAU 拍数 | CPU 拍数 |
|---:|---:|---|---:|---|---:|---:|---:|
| 0 | 1 | 16×8×14 | 0 / 1792 | PASS | 1800 | 1984 | 250318 |
| 0 | 2 | 16×5×8 | 0 / 640 | PASS | 1692 | 1600 | 221608 |
| 1 | 1 | 16×10×16 | 0 / 2560 | PASS | 2736 | 2480 | 254094 |
| 1 | 2 | 16×5×8 | 0 / 640 | PASS | 2412 | 1600 | 224182 |

## 8. 执行单元选型与最优路径

本任务没有采用“所有步骤全部放在同一个单元上”的实现方式，而是根据工作负载特点选择 **CPU + VEU + SAU 混合路径**。最终路径如下：

```text
CPU 参数检查与分块调度
        ↓
VEU 批量搬运、补零和输入排布（不规则尾部由 CPU 修正）
        ↓
SAU 执行 GEMM/Conv2d 的乘加主体
        ↓
CPU 压缩边缘输出、生成参考结果并检查 PASS/FAIL
```

| 子任务 | 候选单元 | 最终选择 | 选择依据 |
|---|---|---|---|
| GEMM 乘加主体 | CPU、VEU、SAU | SAU | GEMM 是规则的矩阵乘加，SAU 能以 16 元素块并行计算并在 K 方向累加；CPU 标量循环和 VEU 逐元素运算都不能同样高效地完成二维归约。 |
| Conv2d 乘加主体 | CPU、VEU、SAU | SAU | 3×3 卷积本质上是多个通道和卷积核位置的乘加归约，与 SAU 的卷积工作模式直接匹配。 |
| 对齐数据的复制、补零 | CPU、VEU | VEU | 数据搬运和清零是连续、相同操作的向量任务，使用 VEU 可以一次处理一段数据。 |
| 非对齐尾部及边界修正 | CPU、VEU | CPU | 边界位置存在条件判断、短尾块和不规则索引，数据量小，使用 CPU 处理更直接，避免额外的向量配置开销。 |
| 参数计算、tile 调度 | CPU | CPU | 包含循环控制、地址计算和条件分支，属于控制密集任务。 |
| 参考结果及 PASS/FAIL | CPU | CPU | 该部分只用于验证正确性，不属于部署时的算子主计算路径。 |

因此，本实现选择的最优路径是：**CPU 负责控制，VEU 负责规则的数据准备，SAU 负责计算密集的乘加主体**。这也是工程当前统计中三个单元均出现拍数的原因。

## 9. 非对齐问题及修正

初次运行非对齐 `padding=0、stride=2` 时出现 80 个错误，错误全部位于每行最后一列：

```text
Conv2d mismatch count: 80 / 640
FAIL conv_case
```

定位后发现有两个边界问题：

1. 向量复制只覆盖实际输入宽度，硬件 pitch 右侧区域可能保留上一次内存中的数据。
2. stride=2 且输入高度非对齐时，内部 tile 最小高度可能为奇数，不符合硬件按 8 通道分组时的安全寻址要求。

修正方式：

- 每次生成 padded tile 时先将整行清零，再复制有效输入数据；
- stride=2 时将内部 tile 高度补齐为偶数；
- 新分配的 padded 输出和最终输出在使用前清零，避免未写满的边缘 lane 残留旧值。

修正后该用例结果变为：

```text
Conv2d mismatch count: 0 / 640
PASS conv_case
```

其余三种非对齐组合也全部通过。

## 10. 运行方法

完整算子套件统一入口为：

```text
kuiloong-NN/test/software/app/operator_tasks/full_operator_suite.cpp
```

在容器内进入 app 工程并构建：

```bash
cd /workdir/gitee_toolchain/kuiloong-NN/test/software/app
export PATH=/tools/ic/riscv32-glibc/bin:$PATH
make all -B
make mod4
```

将生成的固件复制到仿真器 firmware 目录后执行：

```bash
cd /workdir/gitee_toolchain
bash scripts/sim/run_pp.sh case 7_sau_KUILOONG_DEBUG_TEST_CONV_UNALIGNED_ALL
```

测试是否通过主要查看 `gcc_backend.log` 中以下两行：

```text
Conv2d mismatch count: 0 / 输出元素总数
PASS conv_case
```

统一验收日志还会输出：

```text
REF_CYCLES=<CPU 参考计算周期>
SAU_CYCLES=<SAU 调用路径周期>
OPERATOR_TASK_FINAL PASS
```

日志目录为：

```text
kuiloong-sim/log/<测试用例名称>/
```

## 11. 总结

本次实现完成了三种指定规模的 GEMM，以及 Conv2d 的四种 padding/stride 组合。Conv2d 已同时通过 `16×16×16` 对齐输入和 `16×10×16` 非对齐输入测试。所有已执行用例的不匹配数均为 0。

在执行路径方面，最终采用 CPU 控制、VEU 数据准备、SAU 乘加计算的混合路径。该路径让不同单元承担与其结构最匹配的工作，并通过 VEU/SAU/CPU 拍数分别记录实际运行开销，不再仅以 PASS 作为验证结论。
